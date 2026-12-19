"""交易所接口（只读：不含任何下单、撤单、划转功能）"""
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import sqlite3
import threading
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
DB_FILE = Path(os.getenv("DB_FILE_PATH", str(Path(__file__).resolve().parent / "history.db")))
OKX_KEYS = ("apiKey", "apiSecret", "passphrase")
BINANCE_KEYS = ("apiKey", "apiSecret")
SECRET_KEYS = {"binance": BINANCE_KEYS, "binance_demo": BINANCE_KEYS, "okx": OKX_KEYS, "okx_demo": OKX_KEYS, "okx_sub": OKX_KEYS}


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


def _resolve_okx_cfg(req_cfg: Optional[Dict[str, Any]], ex: str = "okx") -> Dict[str, str]:
    cfg = {k: str((req_cfg or {}).get(k) or STORE[ex].get(k) or "").strip() for k in OKX_KEYS}
    if not all(cfg.values()):
        raise HTTPException(status_code=400, detail="OKX API Key / Secret / Passphrase 不完整")
    return cfg


# ---------------- OKX 请求 ----------------
async def _okx_get(client: httpx.AsyncClient, path: str, cfg: Dict[str, str], demo: bool = False) -> List[Dict[str, Any]]:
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
        if demo:
            headers["x-simulated-trading"] = "1"  # 欧易模拟盘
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


async def _okx_post(client: httpx.AsyncClient, path: str, body: Dict[str, Any], cfg: Dict[str, str], demo: bool = False) -> List[Dict[str, Any]]:
    """签名的 POST 请求（仅风控平仓使用）。只在确定没发出去时重试，避免重复操作。"""
    payload = json.dumps(body, separators=(",", ":"))
    for attempt in range(3):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        sign = base64.b64encode(
            hmac.new(cfg["apiSecret"].encode(), f"{ts}POST{path}{payload}".encode(), hashlib.sha256).digest()
        ).decode()
        headers = {
            "OK-ACCESS-KEY": cfg["apiKey"],
            "OK-ACCESS-SIGN": sign,
            "OK-ACCESS-TIMESTAMP": ts,
            "OK-ACCESS-PASSPHRASE": cfg["passphrase"],
            "Content-Type": "application/json",
        }
        if demo:
            headers["x-simulated-trading"] = "1"
        try:
            resp = await client.post(f"{OKX_BASE_URL}{path}", headers=headers, content=payload, timeout=15.0)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if attempt < 2:
                await asyncio.sleep(1.0 * (attempt + 1))
                continue
            raise HTTPException(status_code=502, detail=f"无法访问 OKX: {type(exc).__name__}")
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail=f"请求结果未知: {type(exc).__name__}")
        try:
            data = resp.json()
        except ValueError:
            raise HTTPException(status_code=502, detail=f"OKX 返回异常 (HTTP {resp.status_code})")
        if resp.status_code == 429 and attempt < 2:
            await asyncio.sleep(1.5)
            continue
        if resp.status_code != 200 or str(data.get("code")) != "0":
            detail = data.get("msg") or ""
            for item in data.get("data") or []:
                if isinstance(item, dict) and item.get("sMsg"):
                    detail = item["sMsg"]
            raise HTTPException(status_code=400, detail=f"OKX 拒绝: {detail or resp.status_code}")
        return data.get("data") or []
    raise HTTPException(status_code=429, detail="OKX 限流")


# ---------------- 永久存储（SQLite，按账户分开保存）----------------
ACCOUNTS = ("okx", "okx_demo", "okx_sub")  # 实盘 / 模拟盘 / 子账户，各自独立的历史数据
_db_lock = threading.Lock()


def _open_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(bills)").fetchall()]
    if cols and "acct" not in cols:  # 旧版（单账户）数据库：升级并归入实盘 okx
        conn.executescript(
            """
            ALTER TABLE bills RENAME TO bills_old;
            ALTER TABLE positions RENAME TO positions_old;
            """
        )
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS bills(acct TEXT, bill_id TEXT, ts INTEGER, ccy TEXT, type TEXT, inst_type TEXT, bal_chg REAL, PRIMARY KEY(acct, bill_id));
        CREATE TABLE IF NOT EXISTS positions(acct TEXT, pk TEXT, u_time INTEGER, data TEXT, PRIMARY KEY(acct, pk));
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
        """
    )
    if cols and "acct" not in cols:
        conn.executescript(
            """
            INSERT OR IGNORE INTO bills SELECT 'okx', bill_id, ts, ccy, type, inst_type, bal_chg FROM bills_old;
            INSERT OR IGNORE INTO positions SELECT 'okx', pk, u_time, data FROM positions_old;
            DROP TABLE bills_old;
            DROP TABLE positions_old;
            UPDATE meta SET k = 'okx:' || k WHERE k NOT LIKE 'okx:%' AND k NOT LIKE 'okx_demo:%';
            """
        )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_bills_acct_ts ON bills(acct, ts)")
    conn.commit()
    try:
        os.chmod(DB_FILE, 0o600)
    except OSError:
        pass
    return conn


DB = _open_db()
_db_version: Dict[str, int] = {a: 0 for a in ACCOUNTS}
_load_cache: Dict[str, Any] = {}
_stats_cache: Dict[str, Any] = {}


def _meta_get(acct: str, k: str, default: str = "") -> str:
    with _db_lock:
        row = DB.execute("SELECT v FROM meta WHERE k=?", (f"{acct}:{k}",)).fetchone()
    return row[0] if row else default


def _meta_set(acct: str, k: str, v: str) -> None:
    with _db_lock:
        DB.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (f"{acct}:{k}", v))
        DB.commit()


def _bump_version(acct: str, added: int) -> None:
    if added:
        _db_version[acct] += 1


def _save_bills(acct: str, rows: List[Dict[str, Any]]) -> int:
    """返回新增条数（已存在的忽略）"""
    data = [
        (acct, str(r.get("billId")), _ms(r.get("ts")), str(r.get("ccy") or ""), str(r.get("type") or ""),
         str(r.get("instType") or ""), _num(r.get("balChg")))
        for r in rows if r.get("billId")
    ]
    with _db_lock:
        before = DB.total_changes
        DB.executemany("INSERT OR IGNORE INTO bills VALUES(?,?,?,?,?,?,?)", data)
        DB.commit()
        added = DB.total_changes - before
    _bump_version(acct, added)
    return added


def _save_positions(acct: str, rows: List[Dict[str, Any]]) -> int:
    data = [(acct, f"{r.get('posId')}:{r.get('uTime')}", _ms(r.get("uTime")), json.dumps(r, ensure_ascii=False)) for r in rows]
    with _db_lock:
        before = DB.total_changes
        DB.executemany("INSERT OR IGNORE INTO positions VALUES(?,?,?,?)", data)
        DB.commit()
        added = DB.total_changes - before
    _bump_version(acct, added)
    return added


def _load_all(acct: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[int]]:
    marker = (_db_version[acct], _meta_get(acct, "bills_done"))
    hit = _load_cache.get(acct)
    if hit and hit[0] == marker:
        return hit[1]
    value = _load_all_uncached(acct)
    _load_cache[acct] = (marker, value)
    return value


def _load_all_uncached(acct: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[int]]:
    with _db_lock:
        bill_rows = DB.execute("SELECT bill_id, ts, ccy, type, inst_type, bal_chg FROM bills WHERE acct=?", (acct,)).fetchall()
        pos_rows = DB.execute("SELECT data FROM positions WHERE acct=?", (acct,)).fetchall()
    bills = [{"billId": r[0], "ts": r[1], "ccy": r[2], "type": r[3], "instType": r[4], "balChg": r[5]} for r in bill_rows]
    positions = [json.loads(r[0]) for r in pos_rows]
    covered_from = None
    if _meta_get(acct, "bills_done") != "1" and bills:
        covered_from = min(b["ts"] for b in bills)  # 历史还没补完，更早的账单暂缺
    return positions, bills, covered_from


def _wipe_history(acct: str) -> None:
    with _db_lock:
        DB.execute("DELETE FROM bills WHERE acct=?", (acct,))
        DB.execute("DELETE FROM positions WHERE acct=?", (acct,))
        DB.execute("DELETE FROM meta WHERE k LIKE ?", (f"{acct}:%",))
        DB.commit()
    _bump_version(acct, 1)


# ---------------- 后台同步：新增数据永久保存 ----------------
_sync_state: Dict[str, Dict[str, Any]] = {a: {"error": "", "lastOk": 0.0} for a in ACCOUNTS}


async def _pull(client, cfg, acct: str, path: str, query: str, cursor_key: str, saver, max_pages: int,
                meta_cursor: str = "") -> bool:
    """从新到旧翻页保存。meta_cursor 不为空时可断点续传；返回是否已到尽头。"""
    demo = acct == "okx_demo"
    after = _meta_get(acct, meta_cursor) if meta_cursor else ""
    for _ in range(max_pages):
        page = await _okx_get(client, f"{path}?limit=100{query}" + (f"&after={after}" if after else ""), cfg, demo)
        new = saver(acct, page)
        if len(page) < 100:
            return True
        after = str(page[-1].get(cursor_key) or "")
        if not after:
            return True
        if meta_cursor:
            _meta_set(acct, meta_cursor, after)
        elif new == 0:  # 增量模式：这一页都已存过，后面更旧的也都有了
            return True
        await asyncio.sleep(0.4)
    return False


async def _check_account(client, cfg, acct: str) -> None:
    """换了欧易账户就清空该账户的旧历史，避免数据混在一起"""
    data = await _okx_get(client, "/api/v5/account/config", cfg, acct == "okx_demo")
    uid = str((data[0] if data else {}).get("uid") or "")
    if not uid:
        return
    old = _meta_get(acct, "uid")
    if old and old != uid:
        log.warning("检测到 %s 更换了账户，已清空旧历史数据", acct)
        _wipe_history(acct)
    _meta_set(acct, "uid", uid)


async def _sync_once(client, cfg, acct: str) -> None:
    # 1) 增量：最近 7 天账单 + 最新平仓记录
    await _pull(client, cfg, acct, "/api/v5/account/bills", "&ccy=USDT", "billId", _save_bills, 10)
    await _pull(client, cfg, acct, "/api/v5/account/positions-history", "", "uTime", _save_positions, 5)
    # 2) 补历史（可断点续传，每轮补一部分，限流时下一轮接着补）
    if _meta_get(acct, "transfers_done") != "1":
        if await _pull(client, cfg, acct, "/api/v5/account/bills-archive", "&ccy=USDT&type=1", "billId", _save_bills, 10):
            _meta_set(acct, "transfers_done", "1")
    if _meta_get(acct, "bills_done") != "1":
        if await _pull(client, cfg, acct, "/api/v5/account/bills-archive", "&ccy=USDT", "billId", _save_bills, 8, "bills_cursor"):
            _meta_set(acct, "bills_done", "1")
    if _meta_get(acct, "positions_done") != "1":
        if await _pull(client, cfg, acct, "/api/v5/account/positions-history", "", "uTime", _save_positions, 3, "positions_cursor"):
            _meta_set(acct, "positions_done", "1")


def _configured(acct: str) -> Optional[Dict[str, str]]:
    cfg = {k: str(STORE[acct].get(k) or "").strip() for k in OKX_KEYS}
    return cfg if all(cfg.values()) else None


async def _sync_loop() -> None:
    while True:
        for acct in ACCOUNTS:
            cfg = _configured(acct)
            if not cfg:
                continue
            try:
                async with httpx.AsyncClient() as client:
                    await _check_account(client, cfg, acct)
                    await _sync_once(client, cfg, acct)
                _sync_state[acct].update(error="", lastOk=time.time())
            except HTTPException as exc:
                _sync_state[acct]["error"] = str(exc.detail)
                log.warning("%s 历史同步失败: %s", acct, exc.detail)
            except Exception as exc:  # noqa
                _sync_state[acct]["error"] = type(exc).__name__
                log.exception("%s 历史同步异常", acct)
        await asyncio.sleep(30)


# ---------------- 实时行情：有人在看时每 2 秒刷新余额和持仓 ----------------
_live: Dict[str, Dict[str, Any]] = {a: {"ts": 0.0, "acct": None, "positions": None} for a in ACCOUNTS}
_last_view: Dict[str, float] = {a: 0.0 for a in ACCOUNTS}


async def _fetch_live(client, cfg, acct: str) -> None:
    demo = acct == "okx_demo"
    balance, positions = await asyncio.gather(
        _okx_get(client, "/api/v5/account/balance", cfg, demo),
        _okx_get(client, "/api/v5/account/positions", cfg, demo),
    )
    _live[acct].update(ts=time.monotonic(), acct=balance, positions=positions)


async def _live_loop(acct: str) -> None:
    while True:
        cfg = _configured(acct)
        if cfg:
            try:
                async with httpx.AsyncClient() as client:
                    while _configured(acct) == cfg:
                        await _fetch_live(client, cfg, acct)
                        await asyncio.sleep(2 if time.monotonic() - _last_view[acct] < 90 else 4)
            except Exception as exc:  # noqa
                log.warning("%s 实时数据刷新失败: %s", acct, getattr(exc, "detail", type(exc).__name__))
        await asyncio.sleep(3)


_tasks: List[asyncio.Task] = []


def start_background() -> None:
    _tasks.append(asyncio.create_task(_sync_loop()))
    for acct in ACCOUNTS:
        _tasks.append(asyncio.create_task(_live_loop(acct)))


async def stop_background() -> None:
    for t in _tasks:
        t.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()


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
    ex = req.exchange.strip().lower()
    if ex not in ("okx", "okx_demo", "okx_sub"):
        raise HTTPException(status_code=400, detail="币安接口尚未实现，目前仅支持欧易")
    cfg = _resolve_okx_cfg(req.config, ex)
    async with httpx.AsyncClient() as client:
        await _okx_get(client, "/api/v5/account/balance", cfg, demo=(ex == "okx_demo"))
    STORE[ex].update(cfg, status="green")  # 验证通过才保存
    _save_store()
    return {"ok": True, "exchange": ex}


@router.post("/{acct}/overview")
async def account_overview(acct: str, req: ExchangeOverviewReq):
    if acct not in ACCOUNTS:
        raise HTTPException(status_code=400, detail="币安的数据接口尚未实现，目前支持欧易（实盘、模拟、子账户）")
    _last_view[acct] = time.monotonic()
    cfg = _resolve_okx_cfg(req.config, acct)
    live = _live[acct]
    if not (live["acct"] is not None and time.monotonic() - live["ts"] < 6 and cfg == _configured(acct)):
        async with httpx.AsyncClient() as client:
            await _fetch_live(client, cfg, acct)
    balances, raw_positions = live["acct"], live["positions"]
    history, bills, covered_from = await asyncio.to_thread(_load_all, acct)

    warnings = []
    if _sync_state[acct]["error"]:
        warnings.append(f"历史同步异常: {_sync_state[acct]['error']}")
    if covered_from:
        warnings.append("历史账单仍在后台补全中，统计会逐步变准")
    if not bills and not history:
        warnings.append("历史数据同步中，请稍候")

    acct_info = balances[0] if balances else {}
    equity = _num(acct_info.get("totalEq"))
    usdt = next((d for d in acct_info.get("details") or [] if str(d.get("ccy")).upper() == "USDT"), None)
    avail = _num(usdt.get("availEq") or usdt.get("availBal")) if usdt else _num(acct_info.get("availEq"))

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
    stats_key = (_db_version[acct], round(equity, 2), upnl_final, datetime.now(TZ).strftime("%Y%m%d%H"), covered_from)
    cached = _stats_cache.get(acct)
    if cached and cached[0] == stats_key:
        stats = cached[1]
    else:
        stats = await asyncio.to_thread(build_stats, equity, upnl_final, history, bills, None, covered_from)
        _stats_cache[acct] = (stats_key, stats)
    return {
        "ok": True,
        "updatedAtText": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "warnings": warnings,
        "positions": {"equity": round(equity, 2), "availMargin": round(avail, 2), "upnl": upnl_final, "items": items},
        "stats": stats,
    }
