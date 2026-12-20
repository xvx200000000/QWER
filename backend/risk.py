"""风控模块：程序性硬规则。由后端强制执行，Agent 和提示词都无法绕过，页面也不能修改阈值。

【交易风控】监控每一笔开仓请求和已有持仓，不会暂停系统：
  1 单次开仓最大杠杆 20      超过 → 拒绝开仓
  2 单次开仓最大仓位 1/3     超过 → 拒绝开仓（保证金 ≤ 当前权益 × 1/3）
  3 交易最大连亏次数 4       达到 → 拒绝开仓（页面手动「重置连亏」后恢复）
  4 持仓亏损达到本金 10%     → 立即市价平仓（默认只平触发的那个仓位）
【系统级熔断】暂停新交易（已有持仓仍由规则 4 监控），并在通知设置里提示：
  1 行情数据中断             → 暂停新交易，提示「行情连接已中断」；恢复后自动解除
  2 Agent 输出异常           → 暂停新交易，提示输出异常的内容；需手动恢复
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
    "maxLeverage": 20,            # 规则1：单次开仓最大杠杆
    "maxPositionFrac": 1 / 3,     # 规则2：单次开仓保证金 ≤ 当前权益 × 此比例
    "maxConsecLosses": 4,         # 规则3：连续亏损平仓达到此次数 → 禁止开仓
    "maxLossPct": 10,             # 规则4：单个持仓的浮亏达到「本金」的此百分比 → 立即市价平仓
    "closeScope": "position",     # 规则4 平仓范围：position=只平触发的仓位；all=平掉账户全部仓位
    "autoClose": True,            # 规则4 是否自动市价平仓
    "marketTimeoutSec": 20,       # 熔断1：行情超过这么多秒没有更新 → 行情连接中断
    "accountTimeoutSec": 30,      # 账户数据超过这么多秒没有更新 → 同样暂停新交易
    "marketAutoResume": True,     # 行情恢复后自动解除熔断
    "marketResumeStableSec": 30,  # 行情连续正常这么多秒才解除
    "heartbeatInstruments": ["BTC-USDT-SWAP"],
}
RULE_NAMES = {
    "leverage": "单次开仓最大杠杆", "position": "单次开仓最大仓位", "streak": "交易最大连亏次数",
    "loss": "持仓亏损止损", "market": "熔断：行情数据中断", "account": "熔断：账户数据中断",
    "agent": "熔断：Agent 输出异常", "system": "系统",
}
STATE_TEXT = {"off": "未开启", "blocked": "等待中", "running": "运行中", "paused": "新交易已暂停", "halted": "新交易已暂停"}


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
    if cfg["closeScope"] not in ("position", "all"):
        cfg["closeScope"] = "position"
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
    prev = get_state(mode_id)
    cur = dict(prev, **fields)
    if "state" in fields and fields["state"] != prev["state"]:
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


def _open_positions(acct: str) -> List[Dict[str, Any]]:
    return [p for p in (ex._live[acct]["positions"] or []) if abs(ex._num(p.get("pos"))) > 0]


def _principal(acct: str) -> Optional[float]:
    """本金 = 账户权益 − 全部浮动盈亏（即已实现的账户余额）。出入金会自然反映在里面，不需要额外对账。"""
    eq = _equity(acct)
    if eq is None:
        return None
    p = eq - sum(ex._num(x.get("upl")) for x in _open_positions(acct))
    return p if p > 0 else None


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


# ---------------- 平仓与熔断动作 ----------------
async def close_positions(acct: str, targets: Optional[List[Dict[str, Any]]] = None) -> str:
    """市价全部平掉指定仓位（targets 为空 = 该账户全部持仓），并撤销这些品种的挂单，返回说明文字"""
    cfg = ex._configured(acct)
    if not cfg:
        return "【平仓失败】没有这个账户的 API，请立即手动平仓！"
    demo = acct == "okx_demo"
    try:
        async with httpx.AsyncClient() as client:
            if targets is None:
                targets = [p for p in await ex._okx_get(client, "/api/v5/account/positions", cfg, demo) if abs(ex._num(p.get("pos"))) > 0]
            if not targets:
                return "当前没有持仓。"
            errors, ok = [], 0
            for p in targets:
                body = {"instId": p.get("instId"), "mgnMode": p.get("mgnMode") or "cross", "posSide": p.get("posSide") or "net", "autoCxl": True}
                try:
                    await ex._okx_post(client, "/api/v5/trade/close-position", body, cfg, demo)
                    ok += 1
                except HTTPException as exc:
                    errors.append(f"{p.get('instId')}: {exc.detail}")
            await asyncio.sleep(2)
            ids = {p.get("instId") for p in targets}
            left = [p.get("instId") for p in await ex._okx_get(client, "/api/v5/account/positions", cfg, demo)
                    if abs(ex._num(p.get("pos"))) > 0 and p.get("instId") in ids]
    except HTTPException as exc:
        return f"【平仓失败】{exc.detail}，请立即手动平仓！"
    except Exception as exc:  # noqa
        log.exception("平仓异常")
        return f"【平仓失败】{type(exc).__name__}，请立即手动平仓！"
    if errors or left:
        return f"【平仓未完成】已提交 {ok} 个，失败：{'；'.join(errors) or '无'}；仍有持仓：{', '.join(left) or '无'}。请立即手动处理！"
    return f"已市价平仓 {ok} 个持仓。"


async def pause(mode: Dict[str, Any], rule: str, title: str, message: str) -> None:
    """系统级熔断：暂停新交易（已有持仓仍由规则 4 监控）"""
    set_state(mode["id"], state="paused", rule=rule, reason=f"{title}：{message}"[:600])
    notify("critical" if rule in ("market", "account") else "warn", mode, rule, title, message)


# ---------------- 周期检查 ----------------
_close_try: Dict[str, float] = {}
_close_notified: Dict[str, float] = {}
_streak_flag: Dict[str, bool] = {}
_ok_since: Dict[str, float] = {}


async def _monitor_positions(m: Dict[str, Any], acct: str, cfg: Dict[str, Any]) -> None:
    """规则4：持仓浮亏达到本金的 maxLossPct → 立即市价平仓"""
    positions = _open_positions(acct)
    principal = _principal(acct)
    if not positions or principal is None or not cfg["autoClose"]:
        return
    victims = [p for p in positions if -ex._num(p.get("upl")) / principal * 100.0 >= cfg["maxLossPct"]]
    if not victims:
        return
    if time.time() - _close_try.get(acct, 0) < 20:  # 平仓失败时不要疯狂重试
        return
    _close_try[acct] = time.time()
    targets = positions if cfg["closeScope"] == "all" else victims
    desc = "、".join(f"{p.get('instId')} 浮亏 {-ex._num(p.get('upl')):.2f}（{-ex._num(p.get('upl')) / principal * 100:.1f}%）" for p in victims)
    result = await close_positions(acct, targets)
    failed = "失败" in result or "未完成" in result
    if not failed or time.time() - _close_notified.get(acct, 0) > 120:
        _close_notified[acct] = time.time()
        notify("critical" if failed else "warn", m, "loss", "持仓亏损达到止损线，已触发市价平仓",
               f"本金（账户余额）{principal:.2f}，{desc}，达到 {cfg['maxLossPct']}% 止损线。{result}")


async def _eval_mode(m: Dict[str, Any], cfg: Dict[str, Any], market_age: float, seen: set) -> None:
    mid, st = m["id"], get_state(m["id"])
    state = st["state"]
    acct = m.get("accountId") or ""
    age = _live_age(acct) if acct in ex.ACCOUNTS else float("inf")
    data_ok = market_age <= cfg["marketTimeoutSec"] and age <= cfg["accountTimeoutSec"]

    # 规则4：只要账户里有持仓就监控（与开关无关；同一账户每轮只处理一次）
    if acct in ex.ACCOUNTS and acct not in seen and age <= cfg["accountTimeoutSec"]:
        seen.add(acct)
        await _monitor_positions(m, acct, cfg)

    if state in ("paused", "halted"):
        # 行情/账户数据熔断：数据连续正常一段时间后自动解除；Agent 输出异常熔断必须手动恢复
        if st["rule"] in ("market", "account") and cfg["marketAutoResume"]:
            if data_ok:
                _ok_since.setdefault(mid, time.monotonic())
                if time.monotonic() - _ok_since[mid] >= cfg["marketResumeStableSec"]:
                    _ok_since.pop(mid, None)
                    set_state(mid, state="running", rule="", reason="")
                    notify("info", m, st["rule"], "连接已恢复，已自动恢复新交易", "行情和账户数据已连续正常，熔断解除。")
            else:
                _ok_since.pop(mid, None)
        return
    if not m.get("enabled"):
        if state in ("running", "blocked"):
            set_state(mid, state="off", rule="", reason="")
        return
    if acct not in ex.ACCOUNTS:
        if state != "blocked":
            set_state(mid, state="blocked", reason="已开启，但没有选择可监控的交易账户（目前支持欧易实盘 / 模拟 / 子账户）")
            notify("warn", m, "system", "无法启动风控", "这个模式已开启，但没有选择可监控的交易账户，所以不会有任何交易。")
        return

    if state in ("off", "blocked"):  # 开启 → 开始统计连亏
        wait = None
        if ex._live[acct]["acct"] is None or age > cfg["accountTimeoutSec"]:
            wait = "等待账户数据"
        elif market_age > cfg["marketTimeoutSec"]:
            wait = "等待行情连接"
        if wait:
            if st["reason"] != wait:
                set_state(mid, state="blocked", reason=wait)
            return
        set_state(mid, state="running", rule="", reason="", armed_at=time.time())
        notify("info", m, "system", "风控已启动",
               f"开仓限制：杠杆 ≤ {cfg['maxLeverage']}x，单次保证金 ≤ 权益的 {cfg['maxPositionFrac'] * 100:.0f}%，连亏 {cfg['maxConsecLosses']} 次禁止开仓；"
               f"持仓浮亏达本金 {cfg['maxLossPct']}% 将立即市价平仓。")
        return

    # —— running：系统级熔断 ——
    if market_age > cfg["marketTimeoutSec"]:
        await pause(m, "market", "行情连接已中断", f"超过 {int(market_age)} 秒没有收到行情，已暂停新交易。已有持仓仍由风控监控。")
        return
    if age > cfg["accountTimeoutSec"]:
        await pause(m, "account", "账户数据连接已中断",
                    f"超过 {int(age) if age != float('inf') else '多'} 秒没有收到账户数据，已暂停新交易；持仓亏损监控也暂时无法进行，请检查。")
        return
    # 规则3：连亏达到上限只是禁止开仓，不暂停系统；首次达到时通知一次
    blocked = _streak(acct, st["armed_at"]) >= cfg["maxConsecLosses"]
    if blocked and not _streak_flag.get(mid):
        notify("warn", m, "streak", "连亏达到上限，已禁止开仓",
               f"已连续亏损 {cfg['maxConsecLosses']} 次。在页面点「重置连亏」之前，所有开仓指令都会被拒绝；平仓和持仓监控不受影响。")
    _streak_flag[mid] = blocked


async def _tick_loop() -> None:
    await asyncio.sleep(5)
    while True:
        try:
            cfg = load_config()
            market_age = time.monotonic() - _market["ok_at"]
            seen: set = set()
            for m in load_modes():
                try:
                    await _eval_mode(m, cfg, market_age, seen)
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


# ---------------- 交易指令检查 ----------------
_TRADE_RE = re.compile(r"<trade>(.*?)</trade>", re.S)
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,15}-[A-Z0-9]{2,10}(-SWAP)?$")


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def parse_proposal(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """返回 (指令, 异常说明)。没有 <trade> 块 → (None, None)。

    action：open 开仓 / close 平仓（可选 close_pct 0~1 部分平仓）/ modify 修改止损止盈（移动止盈止损）/ hold 观望
    """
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
    if action not in ("open", "close", "modify", "hold"):
        return None, "action 必须是 open / close / modify / hold"
    if action == "hold":
        return {"action": "hold"}, None
    symbol = str(p.get("symbol", "")).upper()
    if not _SYMBOL_RE.match(symbol):
        return None, f"symbol 格式不正确：{str(p.get('symbol'))[:40]}"
    if action == "close":
        out: Dict[str, Any] = {"action": "close", "symbol": symbol}
        if p.get("close_pct") is not None:
            v = _num(p.get("close_pct"))
            if v is None or not 0 < v <= 1:
                return None, "close_pct 必须是 0~1 之间的小数"
            out["close_pct"] = v
        return out, None
    if action == "modify":
        out = {"action": "modify", "symbol": symbol}
        for k in ("stop_loss", "take_profit"):
            if p.get(k) is not None:
                v = _num(p.get(k))
                if v is None or v <= 0:
                    return None, f"{k} 必须是大于 0 的数字"
                out[k] = v
        if len(out) == 2:
            return None, "modify 至少要给出 stop_loss 或 take_profit"
        return out, None
    if p.get("side") not in ("long", "short"):
        return None, "side 必须是 long / short"
    lev = _num(p.get("leverage"))
    if lev is None or lev <= 0:
        return None, "leverage 必须是大于 0 的数字"
    pct, usdt = p.get("margin_pct"), p.get("margin_usdt")
    if (pct is None) == (usdt is None):
        return None, "margin_pct 和 margin_usdt 必须二选一"
    out = {"action": "open", "symbol": symbol, "side": p["side"], "leverage": lev}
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
    for k in ("stop_loss", "take_profit"):
        if p.get(k) is not None:
            v = _num(p.get(k))
            if v is None or v <= 0:
                return None, f"{k} 必须是大于 0 的数字"
            out[k] = v
    return out, None


def _describe(p: Dict[str, Any]) -> str:
    a = p["action"]
    if a == "hold":
        return "观望"
    if a == "close":
        return f"平仓 {p['symbol']}" + (f" {p['close_pct'] * 100:.0f}%" if "close_pct" in p else "")
    if a == "modify":
        return f"调整 {p['symbol']} 的止损/止盈"
    size = f"保证金 {p['margin_pct'] * 100:.0f}%" if "margin_pct" in p else f"保证金 {p['margin_usdt']:g} U"
    return f"{p['symbol']} {'做多' if p['side'] == 'long' else '做空'} {p['leverage']:g}x，{size}"


def _reject(mode: Dict[str, Any], agent: str, proposal: Dict[str, Any], rule: str, reason: str) -> Dict[str, Any]:
    record_proposal(mode["id"], agent, "rejected", proposal, reason)
    notify("info", mode, rule, f"拒绝开仓：{RULE_NAMES.get(rule, rule)}", f"{agent}：{reason}\n指令：{_describe(proposal)}")
    return {"status": "rejected", "rule": rule, "summary": f"拒绝开仓（{RULE_NAMES.get(rule, rule)}）：{reason}"}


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
    active = bool(mode.get("enabled")) and state in ("running", "paused", "halted")

    # 熔断2：Agent 输出异常 → 暂停新交易，通知里带异常内容
    if anomaly:
        snippet = (text or "").strip()[:500]
        if active and state == "running":
            await pause(mode, "agent", "Agent 输出异常，已暂停新交易", f"{agent}：{anomaly}\n异常内容：{snippet}")
        elif active:
            notify("warn", mode, "agent", "Agent 输出异常", f"{agent}：{anomaly}\n异常内容：{snippet}")
        record_proposal(mode_id, agent, "anomaly", {"raw": snippet}, anomaly)
        return {"status": "anomaly", "summary": f"输出异常（{anomaly}）" + ("，已暂停新交易" if active and state == "running" else "")}

    assert proposal is not None
    if not mode.get("enabled") or state in ("off", "blocked"):
        record_proposal(mode_id, agent, "rejected", proposal, "模式未开启")
        return {"status": "rejected", "summary": f"模式未开启，指令未执行：{_describe(proposal)}"}
    if proposal["action"] != "open":  # 平仓、改止损、观望不受开仓限制
        record_proposal(mode_id, agent, "approved", proposal, "")
        return {"status": "approved", "proposal": proposal, "summary": f"风控通过：{_describe(proposal)}（当前版本尚未接入自动下单，不会真实成交）"}
    if state in ("paused", "halted"):
        record_proposal(mode_id, agent, "rejected", proposal, "新交易已暂停")
        return {"status": "rejected", "summary": "新交易已暂停（熔断中），开仓指令未执行"}

    # 规则1：杠杆
    if proposal["leverage"] > cfg["maxLeverage"]:
        return _reject(mode, agent, proposal, "leverage", f"请求杠杆 {proposal['leverage']:g}x，超过上限 {cfg['maxLeverage']}x")
    # 规则2：仓位
    acct = mode.get("accountId") or ""
    eq = _equity(acct) if acct in ex.ACCOUNTS else None
    if eq is None or eq <= 0:
        record_proposal(mode_id, agent, "rejected", proposal, "无法获取权益")
        return {"status": "rejected", "summary": "暂时无法获取账户权益，开仓指令未执行"}
    margin = proposal["margin_pct"] * eq if "margin_pct" in proposal else proposal["margin_usdt"]
    if margin > eq * cfg["maxPositionFrac"] + 1e-9:
        return _reject(mode, agent, proposal, "position", f"请求保证金 {margin:.2f}，超过权益 {eq:.2f} 的 {cfg['maxPositionFrac'] * 100:.0f}%")
    # 规则3：连亏
    streak = _streak(acct, st["armed_at"])
    if streak >= cfg["maxConsecLosses"]:
        return _reject(mode, agent, proposal, "streak", f"已连续亏损 {streak} 次（上限 {cfg['maxConsecLosses']}），请先在页面「重置连亏」")

    record_proposal(mode_id, agent, "approved", proposal, "")
    return {"status": "approved", "proposal": proposal, "summary": f"风控通过：{_describe(proposal)}（当前版本尚未接入自动下单，不会真实成交）"}


# ---------------- 路由 ----------------
router = APIRouter(prefix="/api/risk", tags=["risk"], dependencies=[Depends(require_token)])


class ModeReq(BaseModel):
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
        if st["state"] in ("running", "paused", "halted") and acct in ex.ACCOUNTS:
            principal = _principal(acct)
            worst = None
            if principal:
                worst = max((-ex._num(p.get("upl")) / principal * 100.0 for p in _open_positions(acct)), default=0.0)
            streak = _streak(acct, st["armed_at"])
            item.update(principal=None if principal is None else round(principal, 2), worstLossPct=None if worst is None else round(max(worst, 0.0), 2),
                        streak=streak, openBlocked=streak >= cfg["maxConsecLosses"], positions=len(_open_positions(acct)))
        modes.append(item)
    with _lock:
        unread = _db.execute("SELECT COUNT(*) FROM notifications WHERE read=0 AND level!='info'").fetchone()[0]
    market_age = time.monotonic() - _market["ok_at"]
    return {
        "ok": True,
        "config": {k: cfg[k] for k in ("maxLeverage", "maxPositionFrac", "maxConsecLosses", "maxLossPct", "closeScope", "marketTimeoutSec", "accountTimeoutSec", "autoClose", "marketAutoResume")},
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


def _find_mode(mode_id: str) -> Dict[str, Any]:
    mode = next((m for m in load_modes() if m["id"] == mode_id), None)
    if not mode:
        raise HTTPException(status_code=404, detail="找不到这个交易模式")
    return mode


@router.post("/resume")
def resume(req: ModeReq):
    """解除熔断（Agent 输出异常熔断需要手动恢复）；连亏统计一并重新开始"""
    mode = _find_mode(req.modeId)
    set_state(req.modeId, state="off", rule="", reason="", armed_at=0.0)
    _streak_flag.pop(req.modeId, None)
    notify("info", mode, "system", "已手动恢复运行", "熔断已解除，连亏次数重新统计。")
    return {"ok": True}


@router.post("/reset-streak")
def reset_streak(req: ModeReq):
    """重置连亏计数（解除「连亏禁止开仓」）"""
    mode = _find_mode(req.modeId)
    set_state(req.modeId, armed_at=time.time())
    _streak_flag.pop(req.modeId, None)
    notify("info", mode, "streak", "已重置连亏计数", "连亏次数重新统计，开仓限制已解除。")
    return {"ok": True}


@router.post("/check")
async def check(req: CheckReq):
    """检查一段 Agent 文本里的 <trade> 指令（供测试和今后的下单模块调用）"""
    result = await screen_reply(req.modeId, req.agentName, req.text)
    return {"ok": True, "risk": result}
