root@X:~/agent-backend# cd /root/agent-backend && cat server.py
import re
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = Path(os.getenv("STATE_FILE_PATH", str(BASE_DIR / "state.json")))
BACKEND_TOKEN = os.getenv("BACKEND_TOKEN", "").strip()
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "60"))

state_lock = threading.Lock()

app = FastAPI(title="Multi-Agent Backend Relay", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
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


def verify_token(x_backend_token: Optional[str]) -> None:
    if BACKEND_TOKEN and (x_backend_token or "").strip() != BACKEND_TOKEN:
        raise HTTPException(status_code=401, detail="后端访问口令无效")


def read_state_from_disk() -> Optional[Dict[str, Any]]:
    if not STATE_FILE.exists():
        return None
    with state_lock:
        raw = STATE_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        data = json.loads(raw)
        return data if isinstance(data, dict) else None


def write_state_to_disk(data: Dict[str, Any]) -> None:
    with state_lock:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = STATE_FILE.with_suffix(".tmp")
        tmp_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_file.replace(STATE_FILE)


def normalize_base_url(raw_url: str) -> str:
    cleaned = (raw_url or "").strip().rstrip("/")
    if cleaned.lower().endswith("/models"):
        cleaned = cleaned[:-7]
    return cleaned.rstrip("/")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "multi-agent-backend",
        "stateFileExists": STATE_FILE.exists(),
    }


@app.get("/api/state")
def get_state(x_backend_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_token(x_backend_token)
    data = read_state_from_disk()
    return {"ok": True, "state": data}


@app.post("/api/state")
def save_state(
    payload: StatePayload,
    x_backend_token: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    verify_token(x_backend_token)
    write_state_to_disk(payload.state)
    return {"ok": True, "saved": True}


async def forward_chat(req: ChatRequest) -> str:
    api_key = (req.apiKey or "").strip()
    model_id = re.sub(r"[^a-zA-Z0-9._-]", "", (req.modelId or "").removeprefix("models/"))
    base_url = normalize_base_url(req.baseUrl)

    if not api_key:
        raise HTTPException(status_code=400, detail="缺少 API Key")
    if not model_id:
        raise HTTPException(status_code=400, detail="缺少 Model ID")
    if not base_url:
        raise HTTPException(status_code=400, detail="缺少 Base URL")

    provider = (req.provider or "openai_compat").strip().lower()
    system_text = (req.systemPrompt or "").strip()

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        if provider == "anthropic":
            url = base_url if base_url.endswith("/messages") else f"{base_url}/v1/messages"
            headers = {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            }
            body: Dict[str, Any] = {
                "model": model_id,
                "max_tokens": req.maxTokens,
                "temperature": req.temperature,
                "messages": [{"role": "user", "content": req.userText}],
            }
            if system_text:
                body["system"] = system_text

            resp = await client.post(url, headers=headers, json=body)
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400:
                msg = (data.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
                raise HTTPException(status_code=resp.status_code, detail=msg)

            parts = [
                item.get("text", "")
                for item in (data.get("content") or [])
                if isinstance(item, dict)
            ]
            return "\n".join([p for p in parts if p]) or json.dumps(data, ensure_ascii=False)

        if provider == "gemini":
            clean_base = base_url.rstrip("/")
            if not clean_base.endswith("/v1beta") and not clean_base.endswith("/v1"):
                clean_base = f"{clean_base}/v1beta"
            url = f"{clean_base}/models/{model_id}:generateContent?key={api_key}"
            body = {
                "contents": [{"role": "user", "parts": [{"text": req.userText}]}],
                "generationConfig": {
                    "temperature": req.temperature,
                    "maxOutputTokens": req.maxTokens,
                "thinkingConfig": {"thinkingBudget": 0},
                },
            }
            if system_text:
                body["systemInstruction"] = {"parts": [{"text": system_text}]}
            import asyncio
            last_exc = None
            for attempt in range(3):
                try:
                    resp = await client.post(url, headers={"Content-Type": "application/json"}, json=body)
                    data = resp.json() if resp.content else {}
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    if resp.status_code >= 400:
                        msg = (data.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
                        print(f"[GEMINI_ERR] status={resp.status_code} model={model_id} msg={msg}", flush=True)
                        raise HTTPException(status_code=resp.status_code, detail=msg)
                    break
                except httpx.RequestError as exc:
                    last_exc = exc
                    print(f"[GEMINI_NET_ERR] attempt={attempt+1} model={model_id} err={exc}", flush=True)
                    if attempt < 2:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    raise HTTPException(status_code=502, detail=f"Upstream network error: {exc}")
            candidates = data.get("candidates") or []
            parts = []
            if candidates and isinstance(candidates[0], dict):
                content = candidates[0].get("content") or {}
                for item in content.get("parts") or []:
                    if isinstance(item, dict) and item.get("text"):
                        parts.append(item["text"])
            return "\n".join(parts) if parts else str(data)

        url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        if provider == "openrouter":
            headers["HTTP-Referer"] = "https://xvx200000000.github.io"

        messages = []
        if system_text:
            messages.append({"role": "system", "content": system_text})
        messages.append({"role": "user", "content": req.userText})

        body = {
            "model": model_id,
            "temperature": req.temperature,
            "max_tokens": req.maxTokens,
            "messages": messages,
        }
        resp = await client.post(url, headers=headers, json=body)
        data = resp.json() if resp.content else {}
        if resp.status_code >= 400:
            msg = (data.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
            raise HTTPException(status_code=resp.status_code, detail=msg)

        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg_obj = choices[0].get("message") or {}
            if msg_obj.get("content"):
                return msg_obj["content"]
        return json.dumps(data, ensure_ascii=False)


@app.post("/api/chat")
async def chat(
    req: ChatRequest,
    x_backend_token: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    verify_token(x_backend_token)
    reply = await forward_chat(req)
    return {"ok": True, "reply": reply}

from exchange_routes import router as exchange_router
app.include_router(exchange_router)
root@X:~/agent-backend#