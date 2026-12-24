"""多智能体后端：状态存储 + 大模型转发 + 交易所只读接口"""
import asyncio
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from contextlib import asynccontextmanager

import market as market_mod
import risk as risk_mod
import scheduler as sched_mod
import tools as tools_mod
from exchange_routes import BACKEND_TOKEN, require_token, router as exchange_router, start_background, stop_background

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = Path(os.getenv("STATE_FILE_PATH", str(BASE_DIR / "state.json")))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "60"))
# 逗号分隔；默认只允许你的 GitHub Pages。本地预览等来源请自行追加
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "https://xvx200000000.github.io").split(",") if o.strip()
]

log = logging.getLogger("backend")
state_lock = threading.Lock()

@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_background()  # 历史账单同步 + 实时行情刷新
    market_mod.start()  # 行情中心：实时最新价、K 线、盘口
    risk_mod.start()    # 风控：周期检查
    sched_mod.start(run_agent_for_scheduler)  # 调度器：按 K 线收盘自动跑一轮
    yield
    await sched_mod.stop()
    await risk_mod.stop()
    await market_mod.stop()
    await stop_background()


app = FastAPI(title="Multi-Agent Backend Relay", version="1.5.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Backend-Token"],
)


class StatePayload(BaseModel):
    state: Dict[str, Any]


class ChatRequest(BaseModel):
    provider: str = "openai_compat"
    baseUrl: str
    apiKey: str
    modelId: str
    userText: str
    systemPrompt: str = ""
    temperature: float = 0.7
    maxTokens: int = 350
    agentName: str = ""
    modeName: str = ""
    modeId: str = ""
    tools: List[str] = []


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "multi-agent-backend",
        "version": app.version,
        "authConfigured": bool(BACKEND_TOKEN),
        "stateFileExists": STATE_FILE.exists(),
    }


@app.get("/api/state", dependencies=[Depends(require_token)])
def get_state() -> Dict[str, Any]:
    with state_lock:
        if not STATE_FILE.exists():
            return {"ok": True, "state": None}
        try:
            raw = STATE_FILE.read_text(encoding="utf-8").strip()
            data = json.loads(raw) if raw else None
        except (OSError, ValueError) as exc:
            # 报错而不是返回空，避免前端用本地数据覆盖掉服务器数据
            log.error("读取状态文件失败: %s", exc)
            raise HTTPException(status_code=500, detail="状态文件读取失败")
    return {"ok": True, "state": data if isinstance(data, dict) else None}


@app.post("/api/state", dependencies=[Depends(require_token)])
def save_state(payload: StatePayload) -> Dict[str, Any]:
    with state_lock:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload.state, f, ensure_ascii=False, indent=2)
        tmp.replace(STATE_FILE)
    return {"ok": True, "saved": True}


def normalize_base_url(raw_url: str) -> str:
    cleaned = (raw_url or "").strip().rstrip("/")
    if cleaned.lower().endswith("/models"):
        cleaned = cleaned[:-7]
    return cleaned.rstrip("/")


async def post_json(client: httpx.AsyncClient, url: str, headers: Dict[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
    """请求上游模型；对限流、5xx、网络错误最多尝试 3 次"""
    for attempt in range(3):
        try:
            resp = await client.post(url, headers=headers, json=body)
        except httpx.RequestError as exc:
            log.warning("上游网络错误 attempt=%s type=%s", attempt + 1, type(exc).__name__)
            # 只有确定请求没发出去才重试，避免重复计费
            if attempt < 2 and isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            raise HTTPException(status_code=502, detail=f"上游网络错误: {type(exc).__name__}")
        if resp.status_code in (429, 502, 503, 504) and attempt < 2:
            await asyncio.sleep(1.5 * (attempt + 1))
            continue
        try:
            data = resp.json()
        except ValueError:
            raise HTTPException(status_code=502, detail=f"上游返回非 JSON 内容 (HTTP {resp.status_code})")
        if not isinstance(data, dict):
            raise HTTPException(status_code=502, detail="上游返回格式异常")
        if resp.status_code >= 400:
            err = data.get("error")
            msg = err.get("message") if isinstance(err, dict) else err
            # 上游的 401 不原样返回，避免和后端口令错误混淆
            code = 400 if resp.status_code in (401, 403) else resp.status_code
            raise HTTPException(status_code=code, detail=msg or f"HTTP {resp.status_code}")
        return data
    raise HTTPException(status_code=502, detail="上游暂时不可用")


async def call_model(client: httpx.AsyncClient, req: ChatRequest, provider: str, base_url: str, api_key: str,
                     model_id: str, system_text: str, messages: List[Dict[str, str]]) -> str:
    """向模型发一轮对话（messages 为 user / assistant 交替）"""
    if provider == "anthropic":
        if base_url.endswith("/messages"):
            url = base_url
        elif base_url.endswith("/v1"):
            url = f"{base_url}/messages"
        else:
            url = f"{base_url}/v1/messages"
        body: Dict[str, Any] = {"model": model_id, "max_tokens": req.maxTokens, "temperature": req.temperature, "messages": messages}
        if system_text:
            body["system"] = system_text
        data = await post_json(client, url, {"x-api-key": api_key, "anthropic-version": "2023-06-01"}, body)
        parts = [i.get("text", "") for i in (data.get("content") or []) if isinstance(i, dict)]
        return "\n".join(p for p in parts if p)

    if provider == "gemini":
        if "/" in model_id or ":" in model_id:
            raise HTTPException(status_code=400, detail="Gemini Model ID 无效")
        if not base_url.endswith(("/v1beta", "/v1")):
            base_url = f"{base_url}/v1beta"
        gen: Dict[str, Any] = {"temperature": req.temperature, "maxOutputTokens": req.maxTokens}
        if "2.5-flash" in model_id:
            gen["thinkingConfig"] = {"thinkingBudget": 0}
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages]
        body = {"contents": contents, "generationConfig": gen}
        if system_text:
            body["systemInstruction"] = {"parts": [{"text": system_text}]}
        # Key 放请求头，不拼在网址里，避免进日志
        data = await post_json(client, f"{base_url}/models/{model_id}:generateContent", {"x-goog-api-key": api_key}, body)
        cands = data.get("candidates") or [{}]
        parts = ((cands[0] or {}).get("content") or {}).get("parts") or []
        return "\n".join(p["text"] for p in parts if isinstance(p, dict) and p.get("text"))

    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://xvx200000000.github.io"
    msgs = ([{"role": "system", "content": system_text}] if system_text else []) + messages
    data = await post_json(client, url, headers,
                           {"model": model_id, "temperature": req.temperature, "max_tokens": req.maxTokens, "messages": msgs})
    choices = data.get("choices") or [{}]
    return ((choices[0] or {}).get("message") or {}).get("content") or ""


async def forward_chat(req: ChatRequest) -> Dict[str, Any]:
    api_key = req.apiKey.strip()
    # 保留 / 和 :，否则 OpenRouter 的 "厂商/模型:版本" 会被改坏
    model_id = re.sub(r"[^a-zA-Z0-9._:/@-]", "", req.modelId.strip().removeprefix("models/"))
    base_url = normalize_base_url(req.baseUrl)
    if not api_key:
        raise HTTPException(status_code=400, detail="缺少 API Key")
    if not model_id:
        raise HTTPException(status_code=400, detail="缺少 Model ID")
    if not base_url.startswith(("https://", "http://")):
        raise HTTPException(status_code=400, detail="Base URL 无效")

    provider = (req.provider or "openai_compat").strip().lower()
    system_text = req.systemPrompt.strip()

    # 只有 Agent 勾选了工具，且全局权限允许，才会启用
    tool_names = tools_mod.enabled_tool_names(req.tools)
    if tool_names:
        system_text = (system_text + "\n\n" + tools_mod.tool_instructions(tool_names)).strip()

    messages: List[Dict[str, str]] = [{"role": "user", "content": req.userText}]
    used = 0
    reply = ""
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for step in range(tools_mod.MAX_TOOL_STEPS + 1):
            reply = await call_model(client, req, provider, base_url, api_key, model_id, system_text, messages)
            call = tools_mod.parse_tool_call(reply) if tool_names and step < tools_mod.MAX_TOOL_STEPS else None
            if not call:
                break
            used += 1
            result = await tools_mod.run_tool(call, req.agentName, req.modeName, tool_names)
            tail = "请基于以上结果继续；资料足够就直接给出最终回答。"
            if step + 1 >= tools_mod.MAX_TOOL_STEPS:
                tail = "工具调用次数已用完，不要再调用工具，请直接给出最终回答。"
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"{result}\n\n{tail}"}]

    reply = tools_mod.strip_tool_blocks(reply) if tool_names else reply
    if not reply:
        raise HTTPException(status_code=502, detail="模型没有返回文本内容（可尝试调大 maxTokens）")
    verdict = None
    if req.modeId:
        try:
            verdict = await risk_mod.screen_reply(req.modeId, req.agentName, reply)
        except Exception:  # noqa
            log.exception("风控检查异常")
    return {"reply": reply, "toolCalls": used, "risk": verdict}


async def run_agent_for_scheduler(agent: Dict[str, Any], mode: Dict[str, Any], user_text: str, max_tokens: int) -> Dict[str, Any]:
    """调度器调用 Agent 的入口：用 Agent 自己保存的接口配置、提示词和工具，和网页聊天走同一套逻辑"""
    api = agent.get("apiConfig") or {}
    skills = agent.get("skills") or []
    skill_text = f"\nSkills：{'、'.join(str(x) for x in skills)}" if skills else ""
    try:
        temperature = float(api.get("temperature", 0.7))
    except (TypeError, ValueError):
        temperature = 0.7
    req = ChatRequest(
        provider=str(api.get("provider") or "openai_compat"), baseUrl=str(api.get("baseUrl") or ""), apiKey=str(api.get("apiKey") or ""),
        modelId=str(api.get("modelId") or ""), userText=user_text, systemPrompt=f"{agent.get('systemPrompt') or ''}{skill_text}".strip(),
        temperature=temperature, maxTokens=max_tokens, agentName=str(agent.get("nickname") or ""), modeName=str(mode.get("name") or ""),
        modeId="",  # 交易指令由调度器统一做风控检查，这里不重复检查
        tools=[t for t in (agent.get("tools") or []) if isinstance(t, str)],
    )
    return await forward_chat(req)


@app.post("/api/chat", dependencies=[Depends(require_token)])
async def chat(req: ChatRequest) -> Dict[str, Any]:
    result = await forward_chat(req)
    return {"ok": True, "reply": result["reply"], "toolCalls": result["toolCalls"], "risk": result["risk"]}


app.include_router(exchange_router)
app.include_router(tools_mod.router)
app.include_router(risk_mod.router)
app.include_router(market_mod.router)
app.include_router(sched_mod.router)
