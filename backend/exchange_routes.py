"""交易所接口（只读：不含任何下单、撤单、划转功能）"""
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel

log = logging.getLogger("exchange")

OKX_BASE_URL = "https://www.okx.com"
BACKEND_TOKEN = os.getenv("BACKEND_TOKEN", "").strip()
SECRETS_FILE = Path(os.getenv("SECRETS_FILE_PATH", str(Path(__file__).resolve().parent / "exchange_secrets.json")))
# 统计按哪个时区切日，默认 UTC+8
TZ = timezone(timedelta(hours=float(os.getenv("STATS_TZ_OFFSET_HOURS", "8"))))
HISTORY_CACHE_SECONDS = 180
SECRET_KEYS = {"binance": ("apiKey", "apiSecret"), "okx": ("apiKey", "apiSecret", "passphrase")}


def require_token(x_backend_token: Optional[str] = Header(default=None)) -> None:
    # 没设置口令时直接拒绝，避免账户数据对公网开放
    if not BACKEND_TOKEN:
        raise HTTPException(status_code=503, detail="服务器未设置 BACKEND_TOKEN")
    if not hmac.compare_digest((x_backend_token or "").strip().encode(), BACKEND_TOKEN.encode()):
        raise HTTPException(status_code=401, detail="后端访问口令无效")


router = APIRouter(prefix="/api/exchange", tags=["exchange"], dependencies=[Depends(require_token)])


class ExchangeConfigReq(BaseModel):
    exchange: str
    config: Dict[str, Any]


class ExchangeOverviewReq(BaseModel):
    exchange: str = "okx"
    config: Optional[Dict[str, Any]] = None


# ---------------- 密钥存储 ----------------
def _load_store() -> Dict[str, Dict[str, Any]]:
    store = {ex: {**{k: "" for k in keys}, "status": "yellow"} for ex, keys in SECRET_KEYS.items()}
    if SECRETS_FILE.exists():
        try:
            data = json.loads(SECRETS_FILE.read_text(encoding="utf-8"))
            for ex in store:
                if isinstance(data.get(ex), dict):
                    store[ex].update(data[ex])
            os.chmod(SECRETS_FILE, 0o600)
        except (OSError, ValueError, AttributeError) as exc:
            log.error("读取密钥文件失败: %s", type(exc).__name__)
    return store


STORE = _load_store()


def _save_store() -> None:
    try:
        tmp = SECRETS_FILE.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(STORE, f, ensure_ascii=False, indent=2)
        tmp.replace(SECRETS_FILE)
    except OSError as exc:
        log.error("保存密钥文件失败: %s", exc)
        raise HTTPException(status_code=500, detail="密钥保存失败，请检查服务器目录权限")


def _resolve_okx_cfg(req_cfg: Optional[Dict[str, Any]]) -> Dict[str, str]:
    cfg = {k: str((req_cfg or {}).get(k) or STORE["okx"].get(k) or "").strip() for k in SECRET_KEYS["okx"]}
    if not all(cfg.values()):
        raise HTTPException(status_code=400, detail="OKX API Key / Secret / Passphrase 不完整")
    return cfg


# ---------------- OKX 请求 ----------------
async def _okx_get(client: httpx.AsyncClient, path: str, cfg: Dict[str, str]) -> List[Dict[str, Any]]:
    for attempt in range(4):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        sign = base64.b64encode(
            hmac.new(cfg["apiSecret"].encode(), f"{ts}GET{path}".encode(), hashlib.sha256).digest()
        ).decode()
        headers = {
            "OK-ACCESS-KEY": cfg["apiKey"],
            "OK-ACCESS-SIGN": sign,
            "OK-ACCESS-TIMESTAMP": ts,
            "OK-ACCESS-PASSPHRASE": cfg["passphrase"],
        }
        try:
            resp = await client.get(f"{OKX_BASE_URL}{path}", headers=headers, timeout=15.0)
            data = resp.json()
        except (httpx.RequestError, ValueError) as exc:
            if attempt < 2:
                await asyncio.sleep(1.0 * (attempt + 1))
                continue
            raise HTTPException(status_code=502, detail=f"无法访问 OKX: {type(exc).__name__}")
        if (resp.status_code == 429 or str(data.get("code")) == "50011") and attempt < 3:
            await asyncio.sleep(2.0 * (attempt + 1))  # 限流，等一会再试
            continue
        if resp.status_code != 200 or str(data.get("code")) != "0":
            raise HTTPException(status_code=400, detail=f"OKX 接口错误: {data.get('msg') or resp.status_code}")
        return data.get("data") or []
    raise HTTPException(status_code=429, detail="OKX 限流，请稍后再试")


async def _okx_pages(client, path: str, query: str, cfg, cursor: str, time_key: str,
                     since_ms: int, max_pages: int) -> Tuple[list, str, bool]:
    """向更早翻页，返回 (记录, 警告, 是否没拉全)"""
    rows: List[Dict[str, Any]] = []
    after = ""
    try:
        for _ in range(max_pages):
            url = f"{path}?limit=100{query}" + (f"&after={after}" if after else "")
            page = await _okx_get(client, url, cfg)
            rows.extend(page)
            if len(page) < 100 or _ms(page[-1].get(time_key)) < since_ms:
                return rows, "", False
            after = str(page[-1].get(cursor) or "")
            if not after:
                return rows, "", False
            await asyncio.sleep(0.4)
        return rows, "历史记录较多，只统计了最近部分", True
    except HTTPException as exc:
        log.warning("%s 拉取失败: %s", path, exc.detail)
        return rows, f"历史记录不完整: {exc.detail}", True


# 历史数据：后台加载 + 缓存。网页不用等，加载没完成时先返回持仓和余额
_history: Dict[str, Dict[str, Any]] = {}


async def _load_history(cfg) -> Dict[str, Any]:
    since = int((datetime.now(TZ) - timedelta(days=93)).timestamp() * 1000)
    async with httpx.AsyncClient() as client:
        (pos, w1, _), (bills, w2, truncated), (flows, w3, _) = await asyncio.gather(
            _okx_pages(client, "/api/v5/account/positions-history", "", cfg, "uTime", "uTime", since, 10),
            _okx_pages(client, "/api/v5/account/bills-archive", "&ccy=USDT", cfg, "billId", "ts", since, 20),
            _okx_pages(client, "/api/v5/account/bills-archive", "&ccy=USDT&type=1", cfg, "billId", "ts", since, 5),
        )
    covered_from = None
    if truncated and bills:
        covered_from = min(_ms(b.get("ts")) for b in bills)  # 更早的账单没拉到
    warnings = [w for w in (w1, w2, w3) if w]
    return {"positions": pos, "bills": bills + flows, "warnings": warnings, "coveredFrom": covered_from}


async def _okx_history(cfg, wait: float = 25.0) -> Optional[Dict[str, Any]]:
    key = hashlib.sha256("|".join(cfg.values()).encode()).hexdigest()
    entry = _history.setdefault(key, {"task": None, "result": None, "ts": 0.0})
    fresh = entry["result"] is not None and time.monotonic() - entry["ts"] < HISTORY_CACHE_SECONDS
    if not fresh and (entry["task"] is None or entry["task"].done()):
        async def run():
            try:
                entry["result"], entry["ts"] = await _load_history(cfg), time.monotonic()
            except Exception as exc:  # noqa
                log.error("历史数据加载失败: %s", exc)
                entry["error"] = str(exc)
        entry["task"] = asyncio.create_task(run())
    if entry["result"] is None and entry["task"] is not None:
        await asyncio.wait({entry["task"]}, timeout=wait)
    return entry["result"]


# ---------------- 统计 ----------------
def _num(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _ms(v: Any) -> int:
    return int(_num(v))


def _dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, TZ)


def _trade_records(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """已平仓记录（胜率、盈亏比、连盈连亏、排行用）"""
    records, seen = [], set()
    for row in history:
        pnl = _num(row.get("realizedPnl"))
        ts = _ms(row.get("uTime") or row.get("cTime"))
        key = (row.get("posId"), ts)  # posId 会被复用，需要连同时间去重
        if abs(pnl) < 1e-8 or ts <= 0 or key in seen:
            continue
        seen.add(key)
        side = str(row.get("direction") or row.get("posSide") or "").lower()
        lever = str(row.get("lever") or "")
        records.append({
            "symbol": str(row.get("instId") or ""),
            "side": ("做空" if "short" in side else "做多") + (f" {lever}x" if lever else ""),
            "pnl": round(pnl, 2),
            "roi": round(_num(row.get("pnlRatio")) * 100.0, 1),
            "time": _dt(ts).strftime("%m-%d %H:%M"),
            "ts": ts,
        })
    return sorted(records, key=lambda r: r["ts"])


def _daily_flows(bills: List[Dict[str, Any]]) -> Dict[date, List[float]]:
    """USDT 账单按天汇总为 [交易盈亏(含手续费、资金费), 净出入金]"""
    flows: Dict[date, List[float]] = {}
    seen = set()
    for b in bills:
        bill_id, ts = b.get("billId"), _ms(b.get("ts"))
        if bill_id in seen or ts <= 0 or str(b.get("ccy")).upper() != "USDT":
            continue
        seen.add(bill_id)
        change = _num(b.get("balChg"))
        day = flows.setdefault(_dt(ts).date(), [0.0, 0.0])
        if str(b.get("type")) == "1":  # 划转：资金进出，不算盈亏
            day[1] += change
        elif str(b.get("instType")) in ("SWAP", "FUTURES", "OPTION"):
            day[0] += change
    return flows


def _period_start(period: str, today: date) -> date:
    if period == "day":
        return today - timedelta(days=29)  # K线展示近 30 天
    if period == "week":
        return today - timedelta(days=today.weekday())
    if period == "month":
        return today.replace(day=1)
    return today.replace(month=(today.month - 1) // 3 * 3 + 1, day=1)


def _max_streak(records: List[Dict[str, Any]]) -> Dict[str, int]:
    best_w = best_l = w = l = 0
    for r in records:
        w, l = (w + 1, 0) if r["pnl"] > 0 else (0, l + 1)
        best_w, best_l = max(best_w, w), max(best_l, l)
    return {"maxWin": best_w, "maxLoss": best_l}


def build_stats(equity: float, upnl: float, history: list, bills: list, now: Optional[datetime] = None,
                covered_from_ms: Optional[int] = None) -> Dict[str, Any]:
    now = now or datetime.now(TZ)
    today = now.date()
    records = _trade_records(history)
    flows = _daily_flows(bills)

    # 从当前余额倒推每天的起始余额，再算当天收益率（剔除出入金影响）
    daily: Dict[date, Tuple[float, float, float]] = {}  # 日期 -> (盈亏, 出入金, 收益率)
    balance = equity - upnl
    covered_from = _dt(covered_from_ms).date() + timedelta(days=1) if covered_from_ms else None
    for i in range(100):
        d = today - timedelta(days=i)
        if covered_from and d < covered_from:  # 更早的账单没拉到，无法倒推
            daily[d] = (0.0, 0.0, 0.0)
            continue
        pnl, cf = flows.get(d, (0.0, 0.0))
        start = balance - pnl - cf
        balance = start
        if d == today:
            pnl += upnl
        base = start + max(cf, 0.0)
        rate = max(pnl / base, -1.0) if base > 1e-6 else 0.0
        daily[d] = (pnl, cf, rate)

    kline, win_rate, plr, streak = {}, {}, {}, {}
    for period in ("day", "week", "month", "quarter"):
        start_date = _period_start(period, today)
        # 胜率等：“日”只看当天
        stat_from = today if period == "day" else start_date
        scoped = [r for r in records if _dt(r["ts"]).date() >= stat_from]
        wins = [r["pnl"] for r in scoped if r["pnl"] > 0]
        losses = [-r["pnl"] for r in scoped if r["pnl"] < 0]
        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        win_rate[period] = {
            "rate": round(len(wins) / len(scoped) * 100, 1) if scoped else 0.0,
            "wins": len(wins),
            "total": len(scoped),
        }
        plr[period] = {
            "ratio": round(avg_win / avg_loss, 2) if avg_loss else 0.0,
            "avgWin": round(avg_win, 2),
            "avgLoss": round(avg_loss, 2),
        }
        streak[period] = _max_streak(scoped)

        d = min(start_date, today - timedelta(days=1))  # 至少 2 根
        nv, cum, cash, candles = 1.0, 0.0, 0.0, []
        while d <= today:
            pnl, cf, rate = daily[d]
            if d < start_date:  # 仅为凑根数，不计入本周期
                pnl = cf = rate = 0.0
            nv_o, cum_o = nv, cum
            nv, cum, cash = nv * (1 + rate), cum + pnl, cash + cf
            candle = {"label": d.strftime("%m-%d"), "cf": round(cf, 2)}
            for name, o, c, digits in (
                ("nv", nv_o, nv, 3),
                ("roi", (nv_o - 1) * 100, (nv - 1) * 100, 1),
                ("pnl", cum_o, cum, 2),
            ):
                o, c = round(o, digits), round(c, digits)
                candle[name] = {"o": o, "h": max(o, c), "l": min(o, c), "c": c}
            candles.append(candle)
            d += timedelta(days=1)
        kline[period] = {
            "latestNv": round(nv, 3),
            "totalRoi": round((nv - 1) * 100, 1),
            "pnlAmount": round(cum, 2),
            "netCashflow": round(cash, 2),
            "candles": candles,
        }

    calendar: Dict[str, Dict[str, Any]] = {}
    as_of = today.strftime("%Y/%m/%d")
    calendar[today.strftime("%Y-%m")] = {"asOfDate": as_of, "periodPnl": 0.0, "days": {}}
    for d, (pnl, _cf) in sorted(flows.items()):
        if abs(pnl) < 1e-8:
            continue
        month = calendar.setdefault(d.strftime("%Y-%m"), {"asOfDate": as_of, "periodPnl": 0.0, "days": {}})
        month["days"][d.day] = round(pnl, 2)
        month["periodPnl"] = round(month["periodPnl"] + pnl, 2)

    return {
        "kline": kline,
        "winRate": win_rate,
        "plr": plr,
        "streak": streak,
        "dailyCalendar": calendar,
        "topWins": sorted((r for r in records if r["pnl"] > 0), key=lambda r: -r["pnl"])[:10],
        "topLosses": sorted((r for r in records if r["pnl"] < 0), key=lambda r: r["pnl"])[:10],
        "fills": records,
    }


# ---------------- 路由 ----------------
@router.post("/config")
async def save_exchange_config(req: ExchangeConfigReq):
    ex = req.exchange.strip().lower()
    if ex not in STORE:
        raise HTTPException(status_code=400, detail="不支持的交易所")
    for k in SECRET_KEYS[ex]:
        if k in req.config:
            STORE[ex][k] = str(req.config[k] or "").strip()
    STORE[ex]["status"] = "yellow"
    _save_store()
    return {"ok": True, "exchange": ex}


@router.post("/test")
async def test_exchange_connection(req: ExchangeOverviewReq):
    if req.exchange.strip().lower() != "okx":
        raise HTTPException(status_code=400, detail="币安接口尚未实现，目前仅支持欧易")
    cfg = _resolve_okx_cfg(req.config)
    async with httpx.AsyncClient() as client:
        await _okx_get(client, "/api/v5/account/balance", cfg)
    STORE["okx"].update(cfg, status="green")  # 验证通过才保存
    _save_store()
    return {"ok": True, "exchange": "okx"}


@router.post("/okx/overview")
async def okx_overview(req: ExchangeOverviewReq):
    cfg = _resolve_okx_cfg(req.config)
    async with httpx.AsyncClient() as client:
        balances = await _okx_get(client, "/api/v5/account/balance", cfg)
        raw_positions = await _okx_get(client, "/api/v5/account/positions", cfg)
    hist = await _okx_history(cfg)
    warnings = list(hist["warnings"]) if hist else ["历史数据加载中，请稍后点刷新"]
    history = hist["positions"] if hist else []
    bills = hist["bills"] if hist else []

    acct = balances[0] if balances else {}
    equity = _num(acct.get("totalEq"))
    usdt = next((d for d in acct.get("details") or [] if str(d.get("ccy")).upper() == "USDT"), None)
    if usdt:
        avail = _num(usdt.get("availEq") or usdt.get("availBal"))
    else:
        avail = _num(acct.get("availEq"))

    items, total_upnl = [], 0.0
    for p in raw_positions:
        pos = _num(p.get("pos"))
        if abs(pos) < 1e-12:
            continue
        pos_side = str(p.get("posSide") or "").lower()
        side = pos_side if pos_side in ("long", "short") else ("short" if pos < 0 else "long")
        qty = abs(pos)
        entry, mark, liq = _num(p.get("avgPx")), _num(p.get("markPx")), _num(p.get("liqPx"))
        upnl = round(_num(p.get("upl")), 2)
        total_upnl += upnl
        items.append({
            "symbol": str(p.get("instId") or ""),
            "side": side,
            "lev": _num(p.get("lever"), 1.0),
            "qty": qty,
            "size": f"{qty:g} 张",
            "entry": str(p.get("avgPx")) if entry > 0 else "--",
            "mark": str(p.get("markPx")) if mark > 0 else "--",
            "upnl": upnl,
            "roi": round(_num(p.get("uplRatio")) * 100, 1),
            "liqDist": str(p.get("liqPx")) if liq > 0 else "--",
        })

    upnl_final = round(total_upnl, 2)
    return {
        "ok": True,
        "updatedAtText": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "warnings": warnings,
        "positions": {"equity": round(equity, 2), "availMargin": round(avail, 2), "upnl": upnl_final, "items": items},
        "stats": build_stats(equity, upnl_final, history, bills, covered_from_ms=hist["coveredFrom"] if hist else None),
    }
