"""行情中心：后端统一获取实时行情，所有 Agent、风控和页面共享同一份数据。

- 全部合约的最新价每 2 秒刷新一次（也是风控判断「行情是否中断」的依据）
- 被用到的品种（「活跃品种」）自动补齐 5m / 30m / 1H / 1D 的 K 线，并持续刷新；盘口、资金费率、持仓量也一并维护
- 指标（EMA / RSI / MACD / ATR / 布林带）由程序计算，Agent 不用也不应该自己算
- 数据来自欧易公开接口，不需要 API Key
"""
import asyncio
import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import APIRouter, Depends, HTTPException

from exchange_routes import OKX_BASE_URL, require_token

log = logging.getLogger("market")
BASE_URL = os.getenv("MARKET_BASE_URL", OKX_BASE_URL)
TZ = timezone(timedelta(hours=float(os.getenv("STATS_TZ_OFFSET_HOURS", "8"))))
BARS = ("5m", "30m", "1H", "1D")
BAR_SECONDS = {"5m": 300, "30m": 1800, "1H": 3600, "1D": 86400}
CANDLE_KEEP = 300
MAX_ACTIVE = 30
ACTIVE_TTL = 900          # 超过 15 分钟没有被用到的品种，停止刷新
STALE_WARN_SEC = 10       # 最新价超过这么多秒没更新，快照里会提醒 Agent


class MarketError(Exception):
    pass


def _f(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


# ---------------- 指标（纯 Python） ----------------
def ema(values: List[float], n: int) -> List[float]:
    if not values:
        return []
    k = 2.0 / (n + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1 - k))
    return out


def rsi(closes: List[float], n: int = 14) -> Optional[float]:
    if len(closes) <= n:
        return None
    gains = losses = 0.0
    for i in range(1, n + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0)
        losses += max(-d, 0)
    avg_g, avg_l = gains / n, losses / n
    for i in range(n + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        avg_g = (avg_g * (n - 1) + max(d, 0)) / n
        avg_l = (avg_l * (n - 1) + max(-d, 0)) / n
    if avg_l == 0:
        return 100.0
    return 100.0 - 100.0 / (1 + avg_g / avg_l)


def atr(highs: List[float], lows: List[float], closes: List[float], n: int = 14) -> Optional[float]:
    if len(closes) <= n:
        return None
    trs = [highs[0] - lows[0]] + [max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])) for i in range(1, len(closes))]
    a = sum(trs[1:n + 1]) / n
    for tr in trs[n + 1:]:
        a = (a * (n - 1) + tr) / n
    return a


def macd(closes: List[float]) -> Optional[Tuple[float, float, float]]:
    if len(closes) < 35:
        return None
    dif = [a - b for a, b in zip(ema(closes, 12), ema(closes, 26))]
    dea = ema(dif, 9)
    return dif[-1], dea[-1], dif[-1] - dea[-1]


def boll(closes: List[float], n: int = 20, k: float = 2.0) -> Optional[Tuple[float, float, float]]:
    if len(closes) < n:
        return None
    w = closes[-n:]
    mid = sum(w) / n
    sd = math.sqrt(sum((x - mid) ** 2 for x in w) / n)
    return mid + k * sd, mid, mid - k * sd


def indicators(candles: List[List[float]]) -> Dict[str, Optional[float]]:
    closes = [c[4] for c in candles]
    highs, lows = [c[2] for c in candles], [c[3] for c in candles]
    out: Dict[str, Any] = {"ema20": None, "ema50": None, "rsi14": rsi(closes), "atr14": atr(highs, lows, closes), "macd": macd(closes), "boll": boll(closes), "volRatio": None}
    if len(closes) >= 20:
        out["ema20"] = ema(closes, 20)[-1]
    if len(closes) >= 50:
        out["ema50"] = ema(closes, 50)[-1]
    vols = [c[5] for c in candles]
    if len(vols) >= 21:  # 最新一根（可能未收盘）对比前 20 根均量
        base = sum(vols[-21:-1]) / 20
        out["volRatio"] = vols[-1] / base if base > 0 else None
    return out


# ---------------- 数据结构 ----------------
def parse_candles(rows: List[List[str]]) -> List[List[float]]:
    """OKX 返回「新→旧」；转成「旧→新」[ts, o, h, l, c, vol, confirm]"""
    out = []
    for r in rows:
        try:
            out.append([int(r[0]), _f(r[1]), _f(r[2]), _f(r[3]), _f(r[4]), _f(r[5]), int(r[8]) if len(r) > 8 else 1])
        except (ValueError, IndexError, TypeError):
            continue
    return sorted(out, key=lambda x: x[0])


def merge_candles(old: List[List[float]], new: List[List[float]]) -> List[List[float]]:
    d = {c[0]: c for c in old}
    for c in new:
        d[c[0]] = c
    return [d[k] for k in sorted(d)][-CANDLE_KEEP:]


class Hub:
    def __init__(self) -> None:
        self.tickers: Dict[str, Dict[str, float]] = {}
        self.candles: Dict[Tuple[str, str], List[List[float]]] = {}
        self.books: Dict[str, Dict[str, Any]] = {}
        self.funding: Dict[str, Dict[str, Any]] = {}
        self.oi: Dict[str, float] = {}
        self.active: Dict[str, float] = {}
        self.ok_at = time.monotonic()      # 最近一次行情请求成功（风控据此判断行情是否中断）
        self.err = ""
        self._client: Optional[httpx.AsyncClient] = None
        self._tasks: List[asyncio.Task] = []
        self._refreshed: Dict[Tuple[str, str], float] = {}
        self._aux_at: Dict[str, float] = {}
        self._funding_at: Dict[str, float] = {}
        self._loading: Dict[str, asyncio.Lock] = {}

    # —— 请求 ——
    async def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> List[Any]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=6.0)
        try:
            r = await self._client.get(f"{BASE_URL}{path}", params=params)
            d = r.json()
        except (httpx.RequestError, ValueError) as exc:
            raise MarketError(f"行情请求失败：{type(exc).__name__}")
        if str(d.get("code")) != "0":
            raise MarketError(d.get("msg") or f"HTTP {r.status_code}")
        return d.get("data") or []

    # —— 全部合约最新价 ——
    async def refresh_tickers(self) -> None:
        rows = await self._get("/api/v5/market/tickers", {"instType": "SWAP"})
        new: Dict[str, Dict[str, float]] = {}
        for t in rows:
            inst = t.get("instId", "")
            if not inst.endswith("-USDT-SWAP"):
                continue
            last = _f(t.get("last"))
            if last <= 0:
                continue
            open24 = _f(t.get("open24h"))
            new[inst] = {"last": last, "bid": _f(t.get("bidPx")), "ask": _f(t.get("askPx")), "high24h": _f(t.get("high24h")),
                         "low24h": _f(t.get("low24h")), "open24h": open24, "chgPct": (last - open24) / open24 * 100 if open24 else 0.0,
                         "turnover": _f(t.get("volCcy24h")) * last, "ts": _f(t.get("ts"))}
        if not new:
            raise MarketError("行情返回为空")
        self.tickers = new
        self.ok_at = time.monotonic()
        self.err = ""

    # —— 活跃品种 ——
    def touch(self, inst: str) -> None:
        self.active[inst] = time.time()
        if len(self.active) > MAX_ACTIVE:
            for k in sorted(self.active, key=self.active.get)[: len(self.active) - MAX_ACTIVE]:
                self.active.pop(k, None)

    async def _load_bar(self, inst: str, bar: str, limit: int) -> None:
        rows = await self._get("/api/v5/market/candles", {"instId": inst, "bar": bar, "limit": limit})
        self.candles[(inst, bar)] = merge_candles(self.candles.get((inst, bar), []), parse_candles(rows))
        self._refreshed[(inst, bar)] = time.monotonic()

    async def _load_aux(self, inst: str, funding: bool = True) -> None:
        rows = await self._get("/api/v5/market/books", {"instId": inst, "sz": 10})
        if rows:
            b = rows[0]
            asks = [[_f(x[0]), _f(x[1])] for x in b.get("asks", [])]
            bids = [[_f(x[0]), _f(x[1])] for x in b.get("bids", [])]
            self.books[inst] = {"asks": asks, "bids": bids, "ts": time.time()}
        self._aux_at[inst] = time.monotonic()
        if funding and time.monotonic() - self._funding_at.get(inst, 0) > 60:
            fr = await self._get("/api/v5/public/funding-rate", {"instId": inst})
            if fr:
                self.funding[inst] = {"rate": _f(fr[0].get("fundingRate")), "next": _f(fr[0].get("nextFundingRate"), math.nan), "time": _f(fr[0].get("fundingTime"))}
            self._funding_at[inst] = time.monotonic()

    async def ensure(self, inst: str) -> None:
        """确保这个品种的 K 线、盘口等数据已经加载（第一次用到时会请求几次，约 1 秒）"""
        if inst not in self.tickers:
            raise MarketError(f"没有找到合约 {inst}（需要是欧易 USDT 永续，例如 BTC-USDT-SWAP）")
        self.touch(inst)
        lock = self._loading.setdefault(inst, asyncio.Lock())
        async with lock:
            todo = [b for b in BARS if (inst, b) not in self.candles]
            if todo:
                await asyncio.gather(*[self._load_bar(inst, b, CANDLE_KEEP) for b in todo])
            if inst not in self.books:
                await self._load_aux(inst)

    async def _refresh_active(self) -> None:
        now = time.time()
        for inst in [k for k, t in self.active.items() if now - t > ACTIVE_TTL]:
            self.active.pop(inst, None)
        for inst in list(self.active):
            if inst not in self.tickers or (inst, "5m") not in self.candles:
                continue
            try:
                for bar, every in (("5m", 5), ("30m", 20), ("1H", 30), ("1D", 60)):
                    if time.monotonic() - self._refreshed.get((inst, bar), 0) >= every:
                        await self._load_bar(inst, bar, 5)
                if time.monotonic() - self._aux_at.get(inst, 0) >= 5:
                    await self._load_aux(inst)
            except MarketError as exc:
                self.err = str(exc)
            await asyncio.sleep(0.05)  # 控制请求速度，避免触发欧易限流

    async def _ticker_loop(self) -> None:
        while True:
            try:
                await self.refresh_tickers()
            except MarketError as exc:
                self.err = str(exc)
            except Exception:  # noqa
                log.exception("最新价刷新异常")
            await asyncio.sleep(2)

    async def _active_loop(self) -> None:
        await asyncio.sleep(3)
        while True:
            try:
                await self._refresh_active()
                if time.monotonic() - self._aux_at.get("__oi__", 0) >= 30:
                    rows = await self._get("/api/v5/public/open-interest", {"instType": "SWAP"})
                    self.oi = {r["instId"]: _f(r.get("oi")) for r in rows if r.get("instId")}
                    self._aux_at["__oi__"] = time.monotonic()
            except MarketError as exc:
                self.err = str(exc)
            except Exception:  # noqa
                log.exception("活跃品种刷新异常")
            await asyncio.sleep(1)

    def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=6.0)
        self._tasks = [asyncio.create_task(self._ticker_loop()), asyncio.create_task(self._active_loop())]

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._client is not None:
            await self._client.aclose()
            self._client = None


hub = Hub()


def age() -> float:
    """最新价数据已经多少秒没有更新"""
    return time.monotonic() - hub.ok_at


def price(inst: str) -> Optional[float]:
    t = hub.tickers.get(inst)
    return t["last"] if t else None


# ---------------- 文本快照（给 Agent 看的） ----------------
def fmt_price(v: float) -> str:
    if v >= 1000:
        return f"{v:,.2f}".replace(",", "")
    if v >= 1:
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return f"{v:.8g}"


def fmt_big(v: float) -> str:
    for unit, base in (("亿", 1e8), ("万", 1e4)):
        if abs(v) >= base:
            return f"{v / base:.2f}{unit}"
    return f"{v:.0f}"


def _t(ms: int, bar: str) -> str:
    d = datetime.fromtimestamp(ms / 1000, TZ)
    return d.strftime("%m-%d") if bar == "1D" else d.strftime("%m-%d %H:%M")


DEFAULT_ROWS = {"5m": 12, "30m": 8, "1H": 8, "1D": 7}


def _symbol_text(inst: str, rows: Dict[str, int]) -> str:
    t = hub.tickers.get(inst)
    if not t:
        return f"{inst}：没有找到这个合约"
    lines = [f"■ {inst}  最新 {fmt_price(t['last'])}  买一 {fmt_price(t['bid'])}  卖一 {fmt_price(t['ask'])}  24h {t['chgPct']:+.2f}%（高 {fmt_price(t['high24h'])} 低 {fmt_price(t['low24h'])}）  24h成交额≈{fmt_big(t['turnover'])}U"]
    extra = []
    fr = hub.funding.get(inst)
    if fr:
        nxt = datetime.fromtimestamp(fr["time"] / 1000, TZ).strftime("%H:%M") if fr["time"] else "--"
        extra.append(f"资金费率 {fr['rate'] * 100:.4f}%（下次结算 {nxt}）")
    if inst in hub.oi:
        extra.append(f"持仓量 {fmt_big(hub.oi[inst])}张")
    bk = hub.books.get(inst)
    if bk and bk["bids"] and bk["asks"]:
        bid_sz, ask_sz = sum(x[1] for x in bk["bids"]), sum(x[1] for x in bk["asks"])
        tot = bid_sz + ask_sz
        extra.append("盘口前5档 买 " + " ".join(f"{fmt_price(p)}×{s:g}" for p, s in bk["bids"][:5]) + " | 卖 " + " ".join(f"{fmt_price(p)}×{s:g}" for p, s in bk["asks"][:5])
                     + (f"（前10档买卖量 {bid_sz / tot * 100:.0f}% : {ask_sz / tot * 100:.0f}%）" if tot else ""))
    if extra:
        lines.append("  " + "；".join(extra))
    for bar in BARS:
        cs = hub.candles.get((inst, bar))
        if not cs:
            lines.append(f"[{bar}] 暂无数据")
            continue
        ind = indicators(cs)
        parts = []
        if ind["ema20"] is not None:
            parts.append(f"EMA20={fmt_price(ind['ema20'])}")
        if ind["ema50"] is not None:
            parts.append(f"EMA50={fmt_price(ind['ema50'])}")
        if ind["rsi14"] is not None:
            parts.append(f"RSI14={ind['rsi14']:.1f}")
        if ind["macd"]:
            parts.append(f"MACD dif={ind['macd'][0]:.4g} dea={ind['macd'][1]:.4g} 柱={ind['macd'][2]:.4g}")
        if ind["atr14"] is not None:
            parts.append(f"ATR14={fmt_price(ind['atr14'])}")
        if ind["boll"]:
            parts.append(f"布林 上{fmt_price(ind['boll'][0])} 中{fmt_price(ind['boll'][1])} 下{fmt_price(ind['boll'][2])}")
        if ind["volRatio"] is not None:
            parts.append(f"量比={ind['volRatio']:.2f}")
        lines.append(f"[{bar}] 指标：" + "，".join(parts) if parts else f"[{bar}]")
        n = rows.get(bar, DEFAULT_ROWS[bar])
        body = [f"  {_t(c[0], bar)} 开{fmt_price(c[1])} 高{fmt_price(c[2])} 低{fmt_price(c[3])} 收{fmt_price(c[4])} 量{fmt_big(c[5])}{'*' if c[6] == 0 else ''}" for c in cs[-n:]]
        lines.extend(body)
    return "\n".join(lines)


async def snapshot(symbols: List[str], rows: Optional[Dict[str, int]] = None) -> str:
    """生成行情快照文字。第一次使用某品种会先加载它的 K 线。"""
    rows = rows or DEFAULT_ROWS
    syms = []
    for s in symbols:
        s = str(s).strip().upper()
        if s and s not in syms:
            syms.append(s)
    results = await asyncio.gather(*[hub.ensure(s) for s in syms], return_exceptions=True)
    problems = [f"{s}：{r}" for s, r in zip(syms, results) if isinstance(r, Exception)]
    now = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")
    head = [f"【行情快照】{now}（UTC+8），最新价 {age():.1f} 秒前更新；K线行末带 * 表示这根还没收盘"]
    if age() > STALE_WARN_SEC:
        head.append(f"⚠ 行情已经 {age():.0f} 秒没有更新，数据可能过期，不要据此开仓。")
    body = [_symbol_text(s, rows) for s, r in zip(syms, results) if not isinstance(r, Exception)]
    return "\n".join(head + body + [f"（取不到：{p}）" for p in problems])


def overview_text(top: int = 15) -> str:
    ts = sorted(hub.tickers.items(), key=lambda kv: kv[1]["turnover"], reverse=True)[:top]
    now = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"【市场概览】{now}（UTC+8），按 24h 成交额排名前 {len(ts)} 的 USDT 永续合约："]
    for inst, t in ts:
        fr = hub.funding.get(inst)
        lines.append(f"- {inst} 最新 {fmt_price(t['last'])}  24h {t['chgPct']:+.2f}%  成交额≈{fmt_big(t['turnover'])}U" + (f"  资金费率 {fr['rate'] * 100:.4f}%" if fr else ""))
    if not ts:
        lines.append("（行情暂未加载）")
    return "\n".join(lines)


# ---------------- 路由 ----------------
router = APIRouter(prefix="/api/market", tags=["market"], dependencies=[Depends(require_token)])


@router.get("/status")
def status():
    return {"ok": True, "ageSec": round(age(), 1), "symbols": len(hub.tickers), "active": sorted(hub.active), "error": hub.err}


@router.get("/overview")
def overview(top: int = 15):
    return {"ok": True, "text": overview_text(max(1, min(50, top)))}


@router.get("/snapshot")
async def snapshot_api(symbols: str):
    syms = [s for s in symbols.split(",") if s.strip()][:5]
    if not syms:
        raise HTTPException(status_code=400, detail="请提供 symbols，例如 BTC-USDT-SWAP")
    return {"ok": True, "text": await snapshot(syms)}


def start() -> None:
    hub.start()


async def stop() -> None:
    await hub.stop()
