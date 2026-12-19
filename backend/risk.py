"""风控模块：程序性硬规则。由后端强制执行，Agent 和提示词都无法绕过，页面也不能修改阈值。

1 单笔最大杠杆   2 单笔最大仓位   3 最大连亏次数
4 本金亏损达到阈值 → 立即市价平仓并停止
5 行情数据中断 → 停止运行并提示「行情连接已中断」
6 Agent 输出异常 → 熔断：暂停新交易并通知异常内容

触发后状态变为「已停止 / 已暂停」，并写入通知；必须在页面手动「恢复运行」。
"""
import asyncio
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

import exchange_routes as ex
from exchange_routes import require_token

log = logging.getLogger("risk")
BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = Path(os.getenv("RISK_CONFIG_PATH", str(BASE_DIR / "risk_config.json")))
DB_FILE = Path(os.getenv("RISK_DB_PATH", str(BASE_DIR / "risk.db")))
STATE_FILE = Path(os.getenv("STATE_FILE_PATH", str(BASE_DIR / "state.json")))

DEFAULTS: Dict[str, Any] = {
    "maxLeverage": 20,            # 规则1：单笔最大杠杆
    "maxPositionFrac": 1 / 3,     # 规则2：单笔保证金 ≤ 当前权益 × 此比例
    "maxConsecLosses": 4,         # 规则3：连续亏损平仓达到此次数即停止
    "maxLossPct": 10,             # 规则4：权益较「本金基准」亏损达到此百分比，立即市价平仓并停止
    "autoClose": True,            # 规则4 触发时是否自动市价平仓
    "marketTimeoutSec": 20,       # 规则5：行情超过这么多秒没有更新 → 行情连接中断
    "accountTimeoutSec": 30,      # 账户数据超过这么多秒没有更新 → 账户数据连接中断
    "heartbeatInstruments": ["BTC-USDT-SWAP"],
    "violationAction": "halt",    # 规则1/2 被违反：halt=停止运行；reject=只拒绝这一单
}
RULE_NAMES = {
    "leverage": "单笔最大杠杆", "position": "单笔最大仓位", "streak": "最大连亏次数",
    "loss": "本金亏损止损", "market": "行情连接中断", "account": "账户数据中断", "agent": "Agent 输出异常", "system": "系统",
}
STATE_TEXT = {"off": "未开启", "blocked": "等待中", "running": "运行中", "paused": "新交易已暂停", "halted": "已停止"}


def load_config() -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                if k not in cfg:
                    continue
                d = cfg[k]
                if isinstance(d, bool):
                    if isinstance(v, bool):
                        cfg[k] = v
                elif isinstance(d, (int, float)):
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
                        cfg[k] = v
                elif isinstance(d, list):
                    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                        cfg[k] = v
                elif isinstance(d, str) and isinstance(v, str):
                    cfg[k] = v
    except FileNotFoundError:
        try:
            CONFIG_FILE.write_text(json.dumps(DEFAULTS, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
    except (OSError, ValueError):
        pass
    if cfg["violationAction"] not in ("halt", "reject"):
        cfg["violationAction"] = "halt"
    return cfg


# ---------------- 存储 ----------------
_lock = threading.Lock()
_db = sqlite3.connect(DB_FILE, check_same_thread=False)
_db.executescript(
    """
    CREATE TABLE IF NOT EXISTS risk_state(mode_id TEXT PRIMARY KEY, state TEXT, rule TEXT, reason TEXT, since REAL, armed_at REAL, base_equity REAL, updated REAL);
    CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, level TEXT, mode_id TEXT, mode_name TEXT, rule TEXT, title TEXT, message TEXT, read INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS proposals(id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, mode_id TEXT, agent TEXT, decision TEXT, proposal TEXT, reason TEXT);
    """
)
_db.commit()
try:
    os.chmod(DB_FILE, 0o600)
except OSError:
    pass

_STATE_COLS = ("state", "rule", "reason", "since", "armed_at", "base_equity")


def get_state(mode_id: str) -> Dict[str, Any]:
    with _lock:
        row = _db.execute("SELECT state, rule, reason, since, armed_at, base_equity FROM risk_state WHERE mode_id=?", (mode_id,)).fetchone()
    if not row:
        return {"state": "off", "rule": "", "reason": "", "since": 0.0, "armed_at": 0.0, "base_equity": 0.0}
    return dict(zip(_STATE_COLS, row))


def set_state(mode_id: str, **fields: Any) -> None:
    cur = get_state(mode_id)
    cur.update(fields)
    if "state" in fields and fields["state"] != get_state(mode_id)["state"]:
        cur["since"] = time.time()
    with _lock:
        _db.execute(
            "INSERT OR REPLACE INTO risk_state VALUES(?,?,?,?,?,?,?,?)",
            (mode_id, cur["state"], cur["rule"], cur["reason"], cur["since"], cur["armed_at"], cur["base_equity"], time.time()),
        )
        _db.commit()


def notify(level: str, mode: Dict[str, Any], rule: str, title: str, message: str) -> None:
    log.warning("风控通知[%s] %s %s：%s", level, mode.get("name"), title, message[:200])
    with _lock:
        _db.execute(
            "INSERT INTO notifications(ts, level, mode_id, mode_name, rule, title, message) VALUES(?,?,?,?,?,?,?)",
            (int(time.time()), level, str(mode.get("id", "")), str(mode.get("name", "")), rule, title[:100], message[:1500]),
        )
        _db.execute("DELETE FROM notifications WHERE id <= (SELECT MAX(id) FROM notifications) - 1000")
        _db.commit()


def record_proposal(mode_id: str, agent: str, decision: str, proposal: Any, reason: str) -> None:
    with _lock:
        _db.execute(
            "INSERT INTO proposals(ts, mode_id, agent, decision, proposal, reason) VALUES(?,?,?,?,?,?)",
            (int(time.time()), mode_id, agent[:60], decision, json.dumps(proposal, ensure_ascii=False)[:1500], reason[:300]),
        )
        _db.execute("DELETE FROM proposals WHERE id <= (SELECT MAX(id) FROM proposals) - 2000")
        _db.commit()


def load_modes() -> List[Dict[str, Any]]:
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return [m for m in (state.get("modes") or []) if isinstance(m, dict) and m.get("id")]
    except (OSError, ValueError, AttributeError):
        return []


# ---------------- 数据读取 ----------------
def _equity(acct: str) -> Optional[float]:
    data = ex._live[acct]["acct"]
    if not data:
        return None
    try:
        return float(data[0].get("totalEq"))
    except (TypeError, ValueError, IndexError):
        return None


def _live_age(acct: str) -> float:
    ts = ex._live[acct]["ts"]
    return time.monotonic() - ts if ts else float("inf")


def _cashflow_since(acct: str, since: float) -> float:
    """armed 之后的净划转（出入金），用来排除出金被误判为亏损"""
    with ex._db_lock:
        row = ex.DB.execute(
            "SELECT COALESCE(SUM(bal_chg), 0) FROM bills WHERE acct=? AND type='1' AND ccy='USDT' AND ts>=?",
            (acct, int(since * 1000)),
        ).fetchone()
    return float(row[0] or 0.0)


def _streak(acct: str, since: float) -> int:
    positions, _, _ = ex._load_all(acct)
    recs = [r for r in ex._trade_records(positions) if r["ts"] >= since * 1000]
    n = 0
    for r in reversed(recs):
        if r["pnl"] < 0:
            n += 1
        else:
            break
    return n


def _loss_pct(acct: str, st: Dict[str, Any]) -> Optional[float]:
    eq = _equity(acct)
    base = st.get("base_equity") or 0.0
    if eq is None or base <= 0:
        return None
    adj = eq - _cashflow_since(acct, st["armed_at"])
    return (base - adj) / base * 100.0


_market: Dict[str, Any] = {"ok_at": time.monotonic(), "err": ""}


async def _market_loop() -> None:
    """行情心跳：持续请求欧易公开行情，长时间失败 = 行情连接中断"""
    while True:
        cfg = load_config()
        ok = False
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                for inst in cfg["heartbeatInstruments"]:
                    try:
                        r = await client.get(f"{ex.OKX_BASE_URL}/api/v5/market/ticker", params={"instId": inst})
                        d = r.json()
                        item = (d.get("data") or [None])[0]
                        if str(d.get("code")) == "0" and item and abs(time.time() * 1000 - float(item["ts"])) < 60_000:
                            ok = True
                            break
                    except (httpx.RequestError, ValueError, KeyError, TypeError):
                        continue
        except Exception:  # noqa
            log.exception("行情心跳异常")
        if ok:
            _market["ok_at"], _market["err"] = time.monotonic(), ""
        else:
            _market["err"] = "最近一次行情请求失败"
        await asyncio.sleep(3)


# ---------------- 触发动作 ----------------
async def close_all(acct: str) -> str:
    """市价平掉该账户的全部持仓（并撤销这些品种的挂单），返回说明文字"""
    cfg = ex._configured(acct)
    if not cfg:
        return "【平仓失败】没有这个账户的 API，请立即手动平仓！"
    demo = acct == "okx_demo"
    try:
        async with httpx.AsyncClient() as client:
            positions = [p for p in await ex._okx_get(client, "/api/v5/account/positions", cfg, demo) if abs(ex._num(p.get("pos"))) > 0]
            if not positions:
                return "当前没有持仓。"
            errors, ok = [], 0
            for p in positions:
                body = {"instId": p.get("instId"), "mgnMode": p.get("mgnMode") or "cross", "posSide": p.get("posSide") or "net", "autoCxl": True}
                try:
                    await ex._okx_post(client, "/api/v5/trade/close-position", body, cfg, demo)
                    ok += 1
                except HTTPException as exc:
                    errors.append(f"{p.get('instId')}: {exc.detail}")
            await asyncio.sleep(2)
            left = [p.get("instId") for p in await ex._okx_get(client, "/api/v5/account/positions", cfg, demo) if abs(ex._num(p.get("pos"))) > 0]
    except HTTPException as exc:
        return f"【平仓失败】{exc.detail}，请立即手动平仓！"
    except Exception as exc:  # noqa
        log.exception("平仓异常")
        return f"【平仓失败】{type(exc).__name__}，请立即手动平仓！"
    if errors or left:
        return f"【平仓未完成】已提交 {ok} 个，失败：{'；'.join(errors) or '无'}；仍有持仓：{', '.join(left) or '无'}。请立即手动处理！"
    return f"已市价平仓 {ok} 个持仓。"


async def halt(mode: Dict[str, Any], rule: str, title: str, message: str, close: bool = False, state: str = "halted") -> None:
    cfg = load_config()
    extra = ""
    if close and cfg["autoClose"] and mode.get("accountId") in ex.ACCOUNTS:
        extra = " " + await close_all(mode["accountId"])
    full = f"{message}{extra}"
    set_state(mode["id"], state=state, rule=rule, reason=f"{title}：{full}"[:600])
    notify("critical" if state == "halted" else "warn", mode, rule, title, full)


# ---------------- 周期检查 ----------------
async def _eval_mode(m: Dict[str, Any], cfg: Dict[str, Any], market_age: float) -> None:
    mid, st = m["id"], get_state(m["id"])
    state = st["state"]
    if state in ("halted", "paused"):
        return  # 必须手动恢复
    if not m.get("enabled"):
        if state in ("running", "blocked"):
            set_state(mid, state="off", rule="", reason="")
        return
    acct = m.get("accountId") or ""
    if acct not in ex.ACCOUNTS:
        if state != "blocked":
            set_state(mid, state="blocked", reason="已开启，但没有选择可监控的交易账户（目前支持欧易实盘 / 模拟 / 子账户）")
            notify("warn", m, "system", "无法启动风控", "这个模式已开启，但没有选择可监控的交易账户，所以不会有任何交易。")
        return
    age = _live_age(acct)

    if state in ("off", "blocked"):  # 开启 → 建立「本金基准」
        wait = None
        if ex._live[acct]["acct"] is None or age > cfg["accountTimeoutSec"]:
            wait = "等待账户数据"
        elif market_age > cfg["marketTimeoutSec"]:
            wait = "等待行情连接"
        if wait:
            if st["reason"] != wait:
                set_state(mid, state="blocked", reason=wait)
            return
        eq = _equity(acct) or 0.0
        set_state(mid, state="running", rule="", reason="", armed_at=time.time(), base_equity=eq)
        notify("info", m, "system", "风控已启动", f"本金基准 {eq:.2f}（开启时的账户权益）。亏损达到 {cfg['maxLossPct']}% 将立即市价平仓并停止。")
        return

    # —— running ——
    if market_age > cfg["marketTimeoutSec"]:
        await halt(m, "market", "行情连接已中断", f"超过 {int(market_age)} 秒没有收到行情，已停止交易系统运行。已有持仓不会被自动处理，请检查。")
        return
    if age > cfg["accountTimeoutSec"]:
        await halt(m, "account", "账户数据连接已中断", f"超过 {int(age) if age != float('inf') else '多'} 秒没有收到账户数据，已停止交易系统运行。已有持仓不会被自动处理，请检查。")
        return
    loss = _loss_pct(acct, st)
    if loss is not None and loss >= cfg["maxLossPct"]:
        # 先刷新一次账单，避免把刚发生的出金当成亏损
        try:
            async with httpx.AsyncClient() as client:
                await ex._pull(client, ex._configured(acct), acct, "/api/v5/account/bills", "&ccy=USDT", "billId", ex._save_bills, 2)
        except Exception:  # noqa
            pass
        loss = _loss_pct(acct, st)
        if loss is not None and loss >= cfg["maxLossPct"]:
            await halt(m, "loss", "本金亏损达到止损线", f"权益较本金基准亏损 {loss:.1f}%（阈值 {cfg['maxLossPct']}%），已触发市价止损并停止交易系统运行。", close=True)
            return
    streak = _streak(acct, st["armed_at"])
    if streak >= cfg["maxConsecLosses"]:
        await halt(m, "streak", "连续亏损达到上限", f"已连续亏损 {streak} 次（上限 {cfg['maxConsecLosses']} 次），已停止交易系统运行。")


async def _tick_loop() -> None:
    await asyncio.sleep(5)
    while True:
        try:
            cfg = load_config()
            market_age = time.monotonic() - _market["ok_at"]
            for m in load_modes():
                try:
                    await _eval_mode(m, cfg, market_age)
                except Exception:  # noqa
                    log.exception("风控检查异常 mode=%s", m.get("id"))
        except Exception:  # noqa
            log.exception("风控循环异常")
        await asyncio.sleep(3)


_tasks: List[asyncio.Task] = []


def start() -> None:
    _tasks.extend([asyncio.create_task(_market_loop()), asyncio.create_task(_tick_loop())])


async def stop() -> None:
    for t in _tasks:
        t.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()


# ---------------- 交易指令检查（规则 1、2、5） ----------------
_TRADE_RE = re.compile(r"<trade>(.*?)</trade>", re.S)
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,15}-[A-Z0-9]{2,10}(-SWAP)?$")


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def parse_proposal(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """返回 (指令, 异常说明)。没有 <trade> 块 → (None, None)。"""
    blocks = _TRADE_RE.findall(text or "")
    if not blocks:
        return None, None
    if len(blocks) > 1:
        return None, "一次输出了多个交易指令"
    try:
        p = json.loads(blocks[0])
    except ValueError:
        return None, "交易指令不是合法的 JSON"
    if not isinstance(p, dict):
        return None, "交易指令必须是一个 JSON 对象"
    action = p.get("action")
    if action not in ("open", "close", "hold"):
        return None, "action 必须是 open / close / hold"
    if action == "hold":
        return {"action": "hold"}, None
    symbol = str(p.get("symbol", "")).upper()
    if not _SYMBOL_RE.match(symbol):
        return None, f"symbol 格式不正确：{str(p.get('symbol'))[:40]}"
    if action == "close":
        return {"action": "close", "symbol": symbol}, None
    if p.get("side") not in ("long", "short"):
        return None, "side 必须是 long / short"
    lev = _num(p.get("leverage"))
    if lev is None or lev <= 0:
        return None, "leverage 必须是大于 0 的数字"
    pct, usdt = p.get("margin_pct"), p.get("margin_usdt")
    if (pct is None) == (usdt is None):
        return None, "margin_pct 和 margin_usdt 必须二选一"
    out: Dict[str, Any] = {"action": "open", "symbol": symbol, "side": p["side"], "leverage": lev}
    if pct is not None:
        v = _num(pct)
        if v is None or not 0 < v <= 1:
            return None, "margin_pct 必须是 0~1 之间的小数"
        out["margin_pct"] = v
    else:
        v = _num(usdt)
        if v is None or v <= 0:
            return None, "margin_usdt 必须是大于 0 的数字"
        out["margin_usdt"] = v
    if p.get("stop_loss") is not None:
        sl = _num(p.get("stop_loss"))
        if sl is None or sl <= 0:
            return None, "stop_loss 必须是大于 0 的数字"
        out["stop_loss"] = sl
    return out, None


def _describe(p: Dict[str, Any]) -> str:
    if p["action"] != "open":
        return {"hold": "观望", "close": f"平仓 {p.get('symbol', '')}"}[p["action"]]
    size = f"保证金 {p['margin_pct'] * 100:.0f}%" if "margin_pct" in p else f"保证金 {p['margin_usdt']:g} U"
    return f"{p['symbol']} {'做多' if p['side'] == 'long' else '做空'} {p['leverage']:g}x，{size}"


async def screen_reply(mode_id: str, agent: str, text: str) -> Optional[Dict[str, Any]]:
    """检查 Agent 回复里的 <trade> 指令。返回 None 表示这条回复不含交易指令。"""
    proposal, anomaly = parse_proposal(text)
    if proposal is None and anomaly is None:
        return None
    mode = next((m for m in load_modes() if m["id"] == mode_id), None)
    if not mode:
        return {"status": "rejected", "summary": "找不到对应的交易模式，指令未执行"}
    st, cfg = get_state(mode_id), load_config()
    state = st["state"]

    if anomaly:
        snippet = (text or "").strip()[:500]
        if mode.get("enabled") and state == "running":
            await halt(mode, "agent", "Agent 输出异常，已暂停新交易", f"{agent}：{anomaly}\n异常内容：{snippet}", state="paused")
        record_proposal(mode_id, agent, "anomaly", {"raw": snippet}, anomaly)
        return {"status": "anomaly", "summary": f"输出异常（{anomaly}）" + ("，已暂停新交易" if state == "running" and mode.get("enabled") else "")}

    assert proposal is not None
    if not mode.get("enabled"):
        record_proposal(mode_id, agent, "rejected", proposal, "模式未开启")
        return {"status": "rejected", "summary": f"模式未开启，指令未执行：{_describe(proposal)}"}
    if state == "halted" or state in ("off", "blocked"):
        record_proposal(mode_id, agent, "rejected", proposal, STATE_TEXT.get(state, state))
        return {"status": "rejected", "summary": f"系统{STATE_TEXT.get(state, state)}，指令未执行：{_describe(proposal)}"}
    if state == "paused" and proposal["action"] == "open":
        record_proposal(mode_id, agent, "rejected", proposal, "新交易已暂停")
        return {"status": "rejected", "summary": "新交易已暂停，开仓指令未执行"}

    if proposal["action"] == "open":
        problem = None
        if proposal["leverage"] > cfg["maxLeverage"]:
            problem = ("leverage", "单笔最大杠杆", f"{agent} 请求杠杆 {proposal['leverage']:g}x，超过上限 {cfg['maxLeverage']}x")
        else:
            eq = _equity(mode.get("accountId") or "")
            if eq is None or eq <= 0:
                record_proposal(mode_id, agent, "rejected", proposal, "无法获取权益")
                return {"status": "rejected", "summary": "暂时无法获取账户权益，开仓指令未执行"}
            margin = proposal["margin_pct"] * eq if "margin_pct" in proposal else proposal["margin_usdt"]
            if margin > eq * cfg["maxPositionFrac"] + 1e-9:
                problem = ("position", "单笔最大仓位", f"{agent} 请求保证金 {margin:.2f}，超过权益 {eq:.2f} 的 {cfg['maxPositionFrac'] * 100:.0f}%")
        if problem:
            rule, title, msg = problem
            record_proposal(mode_id, agent, "violation", proposal, msg)
            if cfg["violationAction"] == "halt":
                await halt(mode, rule, f"违反风控：{title}", f"{msg}，已停止交易系统运行。")
                return {"status": "halted", "summary": f"违反风控（{title}），指令已拦截，系统已停止运行"}
            notify("warn", mode, rule, f"拦截：{title}", msg)
            return {"status": "rejected", "summary": f"违反风控（{title}），指令已拦截"}

    record_proposal(mode_id, agent, "approved", proposal, "")
    return {"status": "approved", "proposal": proposal, "summary": f"风控通过：{_describe(proposal)}（当前版本尚未接入自动下单，不会真实成交）"}


# ---------------- 路由 ----------------
router = APIRouter(prefix="/api/risk", tags=["risk"], dependencies=[Depends(require_token)])


class ResumeReq(BaseModel):
    modeId: str


class CheckReq(BaseModel):
    modeId: str
    agentName: str = "测试"
    text: str


@router.get("/status")
def status():
    cfg = load_config()
    modes = []
    for m in load_modes():
        st = get_state(m["id"])
        acct = m.get("accountId") or ""
        item = {"id": m["id"], "name": m.get("name", ""), "enabled": bool(m.get("enabled")), "accountId": acct,
                "state": st["state"], "stateText": STATE_TEXT.get(st["state"], st["state"]), "rule": st["rule"],
                "ruleText": RULE_NAMES.get(st["rule"], ""), "reason": st["reason"], "since": st["since"]}
        if st["state"] == "running" and acct in ex.ACCOUNTS:
            lp = _loss_pct(acct, st)
            item.update(baseEquity=round(st["base_equity"], 2), equity=_equity(acct), lossPct=None if lp is None else round(lp, 2), streak=_streak(acct, st["armed_at"]))
        modes.append(item)
    with _lock:
        unread = _db.execute("SELECT COUNT(*) FROM notifications WHERE read=0 AND level!='info'").fetchone()[0]
    market_age = time.monotonic() - _market["ok_at"]
    return {
        "ok": True,
        "config": {k: cfg[k] for k in ("maxLeverage", "maxPositionFrac", "maxConsecLosses", "maxLossPct", "marketTimeoutSec", "accountTimeoutSec", "autoClose", "violationAction")},
        "feeds": {"market": {"ok": market_age <= cfg["marketTimeoutSec"], "ageSec": round(market_age, 1)},
                  "accounts": {a: {"ok": _live_age(a) <= cfg["accountTimeoutSec"], "ageSec": None if _live_age(a) == float("inf") else round(_live_age(a), 1)} for a in ex.ACCOUNTS if ex._configured(a)}},
        "modes": modes,
        "unread": unread,
        "executionReady": False,
    }


@router.get("/notifications")
def notifications(limit: int = 100):
    with _lock:
        rows = _db.execute("SELECT id, ts, level, mode_id, mode_name, rule, title, message, read FROM notifications ORDER BY id DESC LIMIT ?", (max(1, min(500, limit)),)).fetchall()
    keys = ("id", "ts", "level", "modeId", "modeName", "rule", "title", "message", "read")
    out = [dict(zip(keys, r)) for r in rows]
    for o in out:
        o["ruleText"] = RULE_NAMES.get(o["rule"], "")
    return {"ok": True, "notifications": out}


@router.post("/notifications/read")
def mark_read():
    with _lock:
        _db.execute("UPDATE notifications SET read=1 WHERE read=0")
        _db.commit()
    return {"ok": True}


@router.post("/notifications/clear")
def clear_notifications():
    with _lock:
        _db.execute("DELETE FROM notifications")
        _db.commit()
    return {"ok": True}


@router.post("/resume")
def resume(req: ResumeReq):
    mode = next((m for m in load_modes() if m["id"] == req.modeId), None)
    if not mode:
        raise HTTPException(status_code=404, detail="找不到这个交易模式")
    set_state(req.modeId, state="off", rule="", reason="", armed_at=0.0, base_equity=0.0)  # 下一轮检查会重新建立本金基准
    notify("info", mode, "system", "已手动恢复运行", "风控状态已重置，本金基准将按恢复时的权益重新计算，连亏次数重新统计。")
    return {"ok": True}


@router.post("/check")
async def check(req: CheckReq):
    """检查一段 Agent 文本里的 <trade> 指令（供测试和今后的下单模块调用）"""
    result = await screen_reply(req.modeId, req.agentName, req.text)
    return {"ok": True, "risk": result}
