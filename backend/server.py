"""多智能体后端：状态存储 + 大模型转发 + 交易所只读接口"""
import asyncio
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from contextlib import asynccontextmanager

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
    yield
    await stop_background()


app = FastAPI(title="Multi-Agent Backend Relay", version="1.2.0", lifespan=lifespan)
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


async def forward_chat(req: ChatRequest) -> str:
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

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        if provider == "anthropic":
            if base_url.endswith("/messages"):
                url = base_url
            elif base_url.endswith("/v1"):
                url = f"{base_url}/messages"
            else:
                url = f"{base_url}/v1/messages"
            body: Dict[str, Any] = {
                "model": model_id,
                "max_tokens": req.maxTokens,
                "temperature": req.temperature,
                "messages": [{"role": "user", "content": req.userText}],
            }
            if system_text:
                body["system"] = system_text
            data = await post_json(client, url, {"x-api-key": api_key, "anthropic-version": "2023-06-01"}, body)
            parts = [i.get("text", "") for i in (data.get("content") or []) if isinstance(i, dict)]
            reply = "\n".join(p for p in parts if p)

        elif provider == "gemini":
            if "/" in model_id or ":" in model_id:
                raise HTTPException(status_code=400, detail="Gemini Model ID 无效")
            if not base_url.endswith(("/v1beta", "/v1")):
                base_url = f"{base_url}/v1beta"
            gen: Dict[str, Any] = {"temperature": req.temperature, "maxOutputTokens": req.maxTokens}
            if "2.5-flash" in model_id:
                gen["thinkingConfig"] = {"thinkingBudget": 0}
            body = {"contents": [{"role": "user", "parts": [{"text": req.userText}]}], "generationConfig": gen}
            if system_text:
                body["systemInstruction"] = {"parts": [{"text": system_text}]}
            # Key 放请求头，不拼在网址里，避免进日志
            data = await post_json(
                client, f"{base_url}/models/{model_id}:generateContent", {"x-goog-api-key": api_key}, body
            )
            cands = data.get("candidates") or [{}]
            parts = ((cands[0] or {}).get("content") or {}).get("parts") or []
            reply = "\n".join(p["text"] for p in parts if isinstance(p, dict) and p.get("text"))

        else:
            url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}"}
            if provider == "openrouter":
                headers["HTTP-Referer"] = "https://xvx200000000.github.io"
            messages = [{"role": "system", "content": system_text}] if system_text else []
            messages.append({"role": "user", "content": req.userText})
            data = await post_json(
                client, url, headers,
                {"model": model_id, "temperature": req.temperature, "max_tokens": req.maxTokens, "messages": messages},
            )
            choices = data.get("choices") or [{}]
            reply = ((choices[0] or {}).get("message") or {}).get("content") or ""

    if not reply:
        raise HTTPException(status_code=502, detail="模型没有返回文本内容（可尝试调大 maxTokens）")
    return reply


@app.post("/api/chat", dependencies=[Depends(require_token)])
async def chat(req: ChatRequest) -> Dict[str, Any]:
    return {"ok": True, "reply": await forward_chat(req)}


app.include_router(exchange_router)
