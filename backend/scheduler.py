"""调度器：按流程自动让各个 Agent 工作，并把每一轮完整记录成决策日志。

一轮流程（每根 5 分钟 K 线收盘时，或价格提醒 / 手动触发）：
  救世主 派发研究品种 → 极境、风暴之眼 并行研究 → 梦道 综合决策 → 风控检查 → 记录
本阶段【不下单】：梦道的指令只做风控检查并记录，真正的下单执行器在下一阶段接入。
调度器不替任何 Agent 做判断；策略、品种、仓位、杠杆都由各自的提示词决定。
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

import exchange_routes as ex
import market as mk
import risk
from exchange_routes import require_token

log = logging.getLogger("scheduler")
BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = Path(os.getenv("SCHEDULER_CONFIG_PATH", str(BASE_DIR / "scheduler_config.json")))
DB_FILE = Path(os.getenv("SCHEDULER_DB_PATH", str(BASE_DIR / "scheduler.db")))
STATE_FILE = Path(os.getenv("STATE_FILE_PATH", str(BASE_DIR / "state.json")))
TZ = timezone(timedelta(hours=float(os.getenv("STATS_TZ_OFFSET_HOURS", "8"))))

DEFAULTS: Dict[str, Any] = {
    "roundSeconds": 300,          # 每隔多少秒跑一轮（对齐到整点，300 = 每根 5 分钟 K 线收盘时）
    "roundDelaySec": 4,           # K 线收盘后等几秒再开始，让交易所把收盘数据发出来
    "maxSymbols": 5,              # 救世主每轮最多派发几个品种
    "maxTokens": 1500,            # 每个 Agent 每次最多输出多少 token
    "stepTimeoutSec": 120,        # 每个 Agent 最多等多久
    "alertWake": True,            # 价格触及梦道设定的提醒位 / 剧烈波动时，提前叫醒梦道
    "wakeMovePct": 1.5,           # 5 分钟内价格波动超过这个百分比，叫醒梦道
    "alertMinGapSec": 60,         # 两次提前叫醒之间至少间隔
    "maxWakesPerHour": 6,
    "keepRounds": 300,
    "roles": {"director": "救世主", "executor": "梦道", "researchers": ["极境", "风暴之眼"], "reviewer": "终极闪光"},
}


def load_config() -> Dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULTS))
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                if k == "roles" and isinstance(v, dict):
                    for rk, rv in v.items():
                        if rk in cfg["roles"] and (isinstance(rv, str) or (isinstance(rv, list) and all(isinstance(x, str) for x in rv))):
                            cfg["roles"][rk] = rv
                elif k in cfg and k != "roles":
                    d = cfg[k]
                    if isinstance(d, bool):
                        if isinstance(v, bool):
                            cfg[k] = v
                    elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
                        cfg[k] = v
    except FileNotFoundError:
        try:
            CONFIG_FILE.write_text(json.dumps(DEFAULTS, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
    except (OSError, ValueError):
        pass
    return cfg


# ---------------- 决策日志（SQLite） ----------------
_lock = threading.Lock()
_db = sqlite3.connect(DB_FILE, check_same_thread=False)
_db.executescript(
    """
    CREATE TABLE IF NOT EXISTS rounds(id INTEGER PRIMARY KEY AUTOINCREMENT, mode_id TEXT, mode_name TEXT, kind TEXT, trigger TEXT,
        started REAL, ended REAL, status TEXT, summary TEXT);
    CREATE TABLE IF NOT EXISTS steps(id INTEGER PRIMARY KEY AUTOINCREMENT, round_id INTEGER, seq INTEGER, step TEXT, agent TEXT,
        input TEXT, output TEXT, ms INTEGER, error TEXT);
    CREATE INDEX IF NOT EXISTS idx_steps_round ON steps(round_id);
    CREATE TABLE IF NOT EXISTS sched_state(mode_id TEXT PRIMARY KEY, data TEXT);
    """
)
_db.commit()
try:
    os.chmod(DB_FILE, 0o600)
except OSError:
    pass
CLIP = 12000


def new_round(mode: Dict[str, Any], kind: str, trigger: str) -> int:
    with _lock:
        cur = _db.execute("INSERT INTO rounds(mode_id, mode_name, kind, trigger, started, status, summary) VALUES(?,?,?,?,?,?,?)",
                          (mode["id"], mode.get("name", ""), kind, trigger, time.time(), "running", ""))
        _db.commit()
        return cur.lastrowid


def add_step(round_id: int, seq: int, step: str, agent: str, inp: str, out: str, ms: int, error: str = "") -> None:
    with _lock:
        _db.execute("INSERT INTO steps(round_id, seq, step, agent, input, output, ms, error) VALUES(?,?,?,?,?,?,?,?)",
                    (round_id, seq, step, agent, inp[:CLIP], out[:CLIP], ms, error[:500]))
        _db.commit()


def finish_round(round_id: int, status: str, summary: str, keep: int = 300) -> None:
    with _lock:
        _db.execute("UPDATE rounds SET ended=?, status=?, summary=? WHERE id=?", (time.time(), status, summary[:600], round_id))
        _db.execute("DELETE FROM steps WHERE round_id <= (SELECT MAX(id) FROM rounds) - ?", (int(keep),))
        _db.execute("DELETE FROM rounds WHERE id <= (SELECT MAX(id) FROM rounds) - ?", (int(keep),))
        _db.commit()


def get_rounds(mode_id: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    sql = "SELECT id, mode_id, mode_name, kind, trigger, started, ended, status, summary FROM rounds"
    args: List[Any] = []
    if mode_id:
        sql += " WHERE mode_id=?"
        args.append(mode_id)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(max(1, min(200, limit)))
    with _lock:
        rows = _db.execute(sql, args).fetchall()
    keys = ("id", "modeId", "modeName", "kind", "trigger", "started", "ended", "status", "summary")
    return [dict(zip(keys, r)) for r in rows]


def get_round(round_id: int) -> Optional[Dict[str, Any]]:
    rs = [r for r in get_rounds(limit=200) if r["id"] == round_id]
    with _lock:
        row = _db.execute("SELECT id, mode_id, mode_name, kind, trigger, started, ended, status, summary FROM rounds WHERE id=?", (round_id,)).fetchone()
        steps = _db.execute("SELECT seq, step, agent, input, output, ms, error FROM steps WHERE round_id=? ORDER BY seq", (round_id,)).fetchall()
    if not row:
        return None
    r = dict(zip(("id", "modeId", "modeName", "kind", "trigger", "started", "ended", "status", "summary"), row))
    r["steps"] = [dict(zip(("seq", "step", "agent", "input", "output", "ms", "error"), s)) for s in steps]
    return r


def _load_rt(mode_id: str) -> Dict[str, Any]:
    with _lock:
        row = _db.execute("SELECT data FROM sched_state WHERE mode_id=?", (mode_id,)).fetchone()
    try:
        d = json.loads(row[0]) if row else {}
    except ValueError:
        d = {}
    d.setdefault("watchlist", [])
    d.setdefault("research", {})
    d.setdefault("alerts", [])
    return d


def _save_rt(mode_id: str, d: Dict[str, Any]) -> None:
    with _lock:
        _db.execute("INSERT OR REPLACE INTO sched_state VALUES(?,?)", (mode_id, json.dumps(d, ensure_ascii=False)[:20000]))
        _db.commit()


# ---------------- 读取模式与 Agent ----------------
def _state() -> Dict[str, Any]:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def find_agent(agents: List[Dict[str, Any]], mode_id: str, nickname: str) -> Optional[Dict[str, Any]]:
    want = nickname.strip()
    return next((a for a in agents if a.get("modeId") == mode_id and str(a.get("nickname", "")).strip() == want), None)


def resolve_roles(mode: Dict[str, Any], agents: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    roles = cfg["roles"]
    return {
        "director": find_agent(agents, mode["id"], roles["director"]),
        "executor": find_agent(agents, mode["id"], roles["executor"]),
        "researchers": [a for a in (find_agent(agents, mode["id"], n) for n in roles["researchers"]) if a],
    }


def _is_on(agent: Optional[Dict[str, Any]]) -> bool:
    return bool(agent) and agent.get("modelStatus") == "green"


def eligible(mode: Dict[str, Any]) -> Tuple[bool, str]:
    if not mode.get("enabled"):
        return False, "模式开关未开启"
    if (mode.get("accountId") or "") not in ex.ACCOUNTS:
        return False, "没有选择可监控的交易账户"
    st = risk.get_state(mode["id"])["state"]
    if st != "running":
        return False, f"风控状态：{risk.STATE_TEXT.get(st, st)}"
    return True, ""


# ---------------- 文本构造 ----------------
def account_text(mode: Dict[str, Any]) -> str:
    acct = mode.get("accountId") or ""
    cfg = risk.load_config()
    lines = ["【账户情况】"]
    eq = risk._equity(acct) if acct in ex.ACCOUNTS else None
    if eq is None:
        return "【账户情况】暂时取不到账户数据"
    live = ex._live[acct]
    usdt = next((d for d in (live["acct"][0].get("details") or []) if str(d.get("ccy")).upper() == "USDT"), None)
    avail = ex._num(usdt.get("availEq") or usdt.get("availBal")) if usdt else ex._num(live["acct"][0].get("availEq"))
    pos = risk._open_positions(acct)
    principal = risk._principal(acct)
    lines.append(f"账户权益 {eq:.2f} U，可用 {avail:.2f} U，本金（余额）{principal:.2f} U" if principal else f"账户权益 {eq:.2f} U，可用 {avail:.2f} U")
    if pos:
        lines.append("当前持仓：")
        for p in pos:
            side = {"long": "多", "short": "空"}.get(p.get("posSide"), "空" if ex._num(p.get("pos")) < 0 else "多")
            lines.append(f"- {p.get('instId')} {side} {abs(ex._num(p.get('pos'))):g}张 {p.get('lever', '?')}x 开仓价 {p.get('avgPx')} 标记价 {p.get('markPx')} 浮盈亏 {ex._num(p.get('upl')):+.2f}U 强平价 {p.get('liqPx') or '无'}")
    else:
        lines.append("当前持仓：无")
    st = risk.get_state(mode["id"])
    streak = risk._streak(acct, st["armed_at"]) if st["armed_at"] else 0
    lines.append(f"风控状态：{risk.STATE_TEXT.get(st['state'], st['state'])}；连亏 {streak}/{cfg['maxConsecLosses']} 次" + ("（已禁止开仓）" if streak >= cfg["maxConsecLosses"] else ""))
    lines.append(f"风控硬限制：单次开仓杠杆 ≤ {cfg['maxLeverage']}x，保证金 ≤ 权益的 {cfg['maxPositionFrac'] * 100:.0f}%；持仓浮亏达到本金 {cfg['maxLossPct']}% 会被系统立即市价平仓。")
    return "\n".join(lines)


def _now_text() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


_TAGS = {
    "watchlist": re.compile(r"<watchlist>(.*?)</watchlist>", re.S),
    "research": re.compile(r"<research>(.*?)</research>", re.S),
    "alert": re.compile(r"<alert>(.*?)</alert>", re.S),
}


def parse_watchlist(text: str, valid: Dict[str, Any], limit: int) -> List[str]:
    m = _TAGS["watchlist"].search(text or "")
    if not m:
        return []
    try:
        arr = json.loads(m.group(1))
    except ValueError:
        return []
    if not isinstance(arr, list):
        return []
    out: List[str] = []
    for s in arr:
        s = str(s).strip().upper()
        if s in valid and s not in out:
            out.append(s)
    return out[:limit]


def parse_alerts(text: str, valid: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for blk in _TAGS["alert"].findall(text or ""):
        try:
            a = json.loads(blk)
        except ValueError:
            continue
        sym = str(a.get("symbol", "")).strip().upper() if isinstance(a, dict) else ""
        if sym not in valid:
            continue
        item: Dict[str, Any] = {"symbol": sym, "created": time.time()}
        for k in ("above", "below"):
            v = a.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
                item[k] = float(v)
        if len(item) > 2:
            out.append(item)
    return out[:10]


def summarize(text: str, n: int = 160) -> str:
    t = re.sub(r"<[^>]+>.*?</[^>]+>", "", text or "", flags=re.S)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:n]


# ---------------- 一轮 ----------------
RunAgent = Callable[[Dict[str, Any], Dict[str, Any], str, int], Awaitable[Dict[str, Any]]]
_run_agent: Optional[RunAgent] = None
_running: set = set()
_last_notice: Dict[str, float] = {}
_wake_times: Dict[str, List[float]] = {}
_status: Dict[str, Dict[str, Any]] = {}
_price_hist: Dict[str, List[Tuple[float, float]]] = {}
_last_wake_sym: Dict[str, float] = {}


async def _call(round_id: int, seq: int, step: str, agent: Dict[str, Any], mode: Dict[str, Any], text: str, cfg: Dict[str, Any]) -> Tuple[str, str]:
    """调用一个 Agent 并记录；返回 (回复, 错误)"""
    t0 = time.monotonic()
    try:
        res = await asyncio.wait_for(_run_agent(agent, mode, text, int(cfg["maxTokens"])), timeout=cfg["stepTimeoutSec"])
        reply = res.get("reply", "")
        add_step(round_id, seq, step, agent.get("nickname", ""), text, reply + (f"\n\n[调用了 {res['toolCalls']} 次工具]" if res.get("toolCalls") else ""), int((time.monotonic() - t0) * 1000))
        return reply, ""
    except asyncio.TimeoutError:
        err = f"超过 {cfg['stepTimeoutSec']} 秒没有返回"
    except HTTPException as exc:
        err = str(exc.detail)
    except Exception as exc:  # noqa
        log.exception("调用 Agent 失败")
        err = type(exc).__name__
    add_step(round_id, seq, step, agent.get("nickname", ""), text, "", int((time.monotonic() - t0) * 1000), err)
    return "", err


async def run_round(mode: Dict[str, Any], kind: str, trigger: str, round_id: Optional[int] = None) -> None:
    """kind：full（完整一轮）/ executor（只让梦道决策，用于价格提醒）"""
    mid = mode["id"]
    if mid in _running:
        if round_id:
            finish_round(round_id, "skipped", "上一轮还没有结束，本轮跳过")
        return
    _running.add(mid)
    cfg = load_config()
    round_id = round_id or new_round(mode, kind, trigger)
    seq = 0
    try:
        agents = _state().get("agents") or []
        roles = resolve_roles(mode, agents, cfg)
        rt = _load_rt(mid)
        executor, director, researchers = roles["executor"], roles["director"], [a for a in roles["researchers"] if _is_on(a)]
        if not _is_on(executor):
            finish_round(round_id, "skipped", f"「{cfg['roles']['executor']}」没有开启，本轮没有运行", cfg["keepRounds"])
            return
        if mk.age() > 30 or not mk.hub.tickers:
            finish_round(round_id, "skipped", "行情数据过期，本轮没有运行", cfg["keepRounds"])
            return
        acct_text = account_text(mode)
        notes: List[str] = []

        # 1 救世主：派发品种
        watchlist = list(rt["watchlist"])
        director_note = ""
        if kind == "full":
            if not _is_on(director):
                if not watchlist:
                    finish_round(round_id, "skipped", f"「{cfg['roles']['director']}」没有开启，也没有上一轮的品种，本轮没有运行", cfg["keepRounds"])
                    return
                notes.append(f"{cfg['roles']['director']}未开启，沿用上一轮品种")
            else:
                seq += 1
                text = (f"【本轮任务：派发研究品种】\n触发：{trigger}\n现在时间：{_now_text()}（UTC+8）\n\n{mk.overview_text(20)}\n\n{acct_text}\n\n"
                        f"请从上面的市场里，按你提示词中的白名单和策略，挑出本轮需要研究的品种（最多 {cfg['maxSymbols']} 个，必须是欧易 USDT 永续合约，例如 BTC-USDT-SWAP）。\n"
                        "回复里必须包含一行：<watchlist>[\"BTC-USDT-SWAP\",\"ETH-USDT-SWAP\"]</watchlist>，其余可以简短说明理由。")
                reply, err = await _call(round_id, seq, "派发品种", director, mode, text, cfg)
                picked = parse_watchlist(reply, mk.hub.tickers, int(cfg["maxSymbols"]))
                if picked:
                    watchlist, director_note = picked, summarize(reply, 600)
                elif watchlist:
                    notes.append("救世主没有给出有效品种，沿用上一轮：" + (err or "格式不对"))
                else:
                    finish_round(round_id, "error", "救世主没有给出有效的品种列表：" + (err or "回复里没有合法的 <watchlist>"), cfg["keepRounds"])
                    return
        elif not watchlist:
            finish_round(round_id, "skipped", "还没有可用的品种（需要先完整跑过一轮）", cfg["keepRounds"])
            return
        rt["watchlist"] = watchlist

        # 2 研究员并行研究
        research = dict(rt["research"])
        if kind == "full":
            snap = await mk.snapshot(watchlist)
            if researchers:
                text = (f"【本轮任务：研究品种并给出结论】\n触发：{trigger}\n救世主派发的品种：{', '.join(watchlist)}\n"
                        f"救世主的说明：{director_note or '（无）'}\n\n{snap}\n\n{acct_text}\n\n"
                        "请按你提示词里的策略逐个分析这些品种（多周期结合）。分析之后必须包含一行：\n"
                        "<research>[{\"symbol\":\"BTC-USDT-SWAP\",\"bias\":\"long或short或neutral\",\"confidence\":0到100,\"entry\":价格,\"stop\":价格,\"target\":价格,\"reason\":\"一句话理由\"}]</research>\n"
                        "你的结论会发给负责交易的同事。")
                base = seq
                results = await asyncio.gather(*[_call(round_id, base + i + 1, "研究", a, mode, text, cfg) for i, a in enumerate(researchers)])
                seq = base + len(researchers)
                research = {}
                for a, (reply, err) in zip(researchers, results):
                    if reply:
                        research[a.get("nickname", "")] = reply[:3500]
                    else:
                        notes.append(f"{a.get('nickname')}没有给出结论：{err}")
            else:
                notes.append("没有开启的研究员，梦道只能依据自己的分析")
        rt["research"] = research

        # 3 梦道：决策
        held = [p.get("instId") for p in risk._open_positions(mode.get("accountId") or "")]
        syms = list(dict.fromkeys(watchlist + [s for s in held if s]))
        snap2 = await mk.snapshot(syms)
        colleagues = "\n\n".join(f"—— {n} 的结论 ——\n{t}" for n, t in research.items()) or "（本轮没有研究员的结论）"
        text = (f"【本轮任务：交易决策】\n触发：{trigger}\n现在时间：{_now_text()}（UTC+8）\n"
                f"救世主派发的品种：{', '.join(watchlist)}\n\n{snap2}\n\n{acct_text}\n\n{colleagues}\n\n"
                "请按你提示词里的交易策略，决定本轮的操作：开仓、平仓、移动止盈止损、或观望。\n"
                "需要操作时只输出一行 <trade>{...}</trade>（格式见提示词）；不操作输出 <trade>{\"action\":\"hold\"}</trade>。\n"
                "如果希望价格触及某个位置时被再次叫醒，另外输出 <alert>{\"symbol\":\"BTC-USDT-SWAP\",\"above\":价格,\"below\":价格}</alert>（可多条，above/below 可只写一个）。")
        seq += 1
        reply, err = await _call(round_id, seq, "交易决策", executor, mode, text, cfg)
        if not reply:
            note = f"{executor.get('nickname')}没有返回决策：{err}"
            if time.time() - _last_notice.get(mid, 0) > 1800:
                _last_notice[mid] = time.time()
                risk.notify("warn", mode, "system", "调度：交易决策失败", note)
            finish_round(round_id, "error", note, cfg["keepRounds"])
            _save_rt(mid, rt)
            return
        verdict = await risk.screen_reply(mid, executor.get("nickname", ""), reply)
        alerts = parse_alerts(reply, mk.hub.tickers)
        if alerts:
            keep = [a for a in rt["alerts"] if a["symbol"] not in {x["symbol"] for x in alerts} and time.time() - a["created"] < 86400]
            rt["alerts"] = (keep + alerts)[:10]
        _save_rt(mid, rt)
        if verdict:
            summary = f"{executor.get('nickname')}：{verdict['summary']}"
        else:
            summary = f"{executor.get('nickname')}：{summarize(reply) or '（无文字说明）'}（没有输出交易指令）"
        if alerts:
            summary += f"；设置了 {len(alerts)} 个价格提醒"
        if notes:
            summary += "；" + "；".join(notes)
        status = "anomaly" if verdict and verdict["status"] == "anomaly" else "ok"
        add_step(round_id, seq + 1, "风控检查", "风控", reply[:600], json.dumps(verdict, ensure_ascii=False) if verdict else "回复里没有 <trade> 指令", 0)
        finish_round(round_id, status, summary, cfg["keepRounds"])
    except Exception as exc:  # noqa
        log.exception("调度异常")
        finish_round(round_id, "error", f"调度内部错误：{type(exc).__name__}", cfg["keepRounds"])
    finally:
        _running.discard(mid)


# ---------------- 定时与唤醒 ----------------
_last_bar = 0


def next_run_at(cfg: Dict[str, Any]) -> float:
    step = cfg["roundSeconds"]
    return (int(time.time() // step) + 1) * step + cfg["roundDelaySec"]


async def _check_wakes(mode: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    mid = mode["id"]
    if not cfg["alertWake"] or mid in _running:
        return
    rt = _load_rt(mid)
    reason = ""
    now = time.time()
    for a in list(rt["alerts"]):
        if now - a["created"] > 86400:
            rt["alerts"].remove(a)
            continue
        p = mk.price(a["symbol"])
        if p is None:
            continue
        if ("above" in a and p >= a["above"]) or ("below" in a and p <= a["below"]):
            reason = f"价格提醒：{a['symbol']} 现价 {mk.fmt_price(p)} 触及 {'上' if 'above' in a and p >= a['above'] else '下'}沿 {mk.fmt_price(a.get('above') if 'above' in a and p >= a['above'] else a.get('below'))}"
            rt["alerts"].remove(a)
            break
    if not reason:
        for sym in rt["watchlist"]:
            p = mk.price(sym)
            if p is None:
                continue
            hist = _price_hist.setdefault(sym, [])
            if not hist or now - hist[-1][0] >= 5:
                hist.append((now, p))
            del hist[: max(0, len(hist) - 80)]
            old = next((x for x in hist if now - x[0] <= 300), None)
            if old and old[1] > 0 and abs(p - old[1]) / old[1] * 100 >= cfg["wakeMovePct"] and now - _last_wake_sym.get(sym, 0) > 600:
                _last_wake_sym[sym] = now
                reason = f"波动：{sym} 5 分钟内由 {mk.fmt_price(old[1])} 到 {mk.fmt_price(p)}（{(p - old[1]) / old[1] * 100:+.2f}%）"
                break
    if not reason:
        _save_rt(mid, rt) if rt["alerts"] != _load_rt(mid)["alerts"] else None
        return
    times = [t for t in _wake_times.get(mid, []) if now - t < 3600]
    if (times and now - times[-1] < cfg["alertMinGapSec"]) or len(times) >= cfg["maxWakesPerHour"]:
        return
    times.append(now)
    _wake_times[mid] = times
    _save_rt(mid, rt)
    asyncio.create_task(run_round(mode, "executor", reason))


async def _tick() -> None:
    global _last_bar
    cfg = load_config()
    now = time.time()
    bar = int(now // cfg["roundSeconds"]) * cfg["roundSeconds"]
    due = bar > _last_bar and now - bar >= cfg["roundDelaySec"]
    if due:
        _last_bar = bar
    modes = [m for m in (_state().get("modes") or []) if isinstance(m, dict) and m.get("id")]
    for m in modes:
        ok, why = eligible(m)
        _status[m["id"]] = {"eligible": ok, "reason": why}
        if not ok:
            continue
        if due:
            asyncio.create_task(run_round(m, "full", f"{cfg['roundSeconds'] // 60} 分钟 K 线收盘"))
        else:
            await _check_wakes(m, cfg)


async def _loop() -> None:
    global _last_bar
    await asyncio.sleep(8)
    cfg = load_config()
    _last_bar = int(time.time() // cfg["roundSeconds"]) * cfg["roundSeconds"]  # 刚启动时不立即跑，等下一个整点
    while True:
        try:
            await _tick()
        except Exception:  # noqa
            log.exception("调度循环异常")
        await asyncio.sleep(1)


_task: Optional[asyncio.Task] = None


def start(run_agent: RunAgent) -> None:
    global _run_agent, _task
    _run_agent = run_agent
    _task = asyncio.create_task(_loop())


async def stop() -> None:
    if _task:
        _task.cancel()
        await asyncio.gather(_task, return_exceptions=True)


# ---------------- 路由 ----------------
router = APIRouter(prefix="/api/scheduler", tags=["scheduler"], dependencies=[Depends(require_token)])


class RunReq(BaseModel):
    modeId: str
    kind: str = "full"


@router.get("/status")
def status():
    cfg = load_config()
    st = _state()
    modes = []
    agents = st.get("agents") or []
    for m in st.get("modes") or []:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        ok, why = eligible(m)
        roles = resolve_roles(m, agents, cfg)
        rt = _load_rt(m["id"])
        last = get_rounds(m["id"], 1)
        modes.append({"id": m["id"], "name": m.get("name", ""), "eligible": ok, "reason": why, "running": m["id"] in _running,
                      "watchlist": rt["watchlist"], "alerts": rt["alerts"],
                      "roles": {"director": bool(roles["director"]) and _is_on(roles["director"]), "executor": bool(roles["executor"]) and _is_on(roles["executor"]),
                                "researchers": [{"name": a.get("nickname"), "on": _is_on(a)} for a in roles["researchers"]]},
                      "last": last[0] if last else None})
    return {"ok": True, "config": {k: cfg[k] for k in ("roundSeconds", "maxSymbols", "alertWake", "wakeMovePct", "roles")},
            "nextRunAt": next_run_at(cfg), "marketAgeSec": round(mk.age(), 1), "modes": modes}


@router.get("/rounds")
def rounds(modeId: str = "", limit: int = 30):
    return {"ok": True, "rounds": get_rounds(modeId, limit)}


@router.get("/rounds/{round_id}")
def round_detail(round_id: int):
    r = get_round(round_id)
    if not r:
        raise HTTPException(status_code=404, detail="找不到这一轮")
    return {"ok": True, "round": r}


@router.post("/run")
async def run_now(req: RunReq):
    mode = next((m for m in (_state().get("modes") or []) if isinstance(m, dict) and m.get("id") == req.modeId), None)
    if not mode:
        raise HTTPException(status_code=404, detail="找不到这个交易模式")
    if _run_agent is None:
        raise HTTPException(status_code=503, detail="调度器尚未启动")
    if req.modeId in _running:
        raise HTTPException(status_code=409, detail="这个模式正在运行一轮，请稍后再试")
    if req.kind not in ("full", "executor"):
        raise HTTPException(status_code=400, detail="kind 只能是 full 或 executor")
    if (mode.get("accountId") or "") not in ex.ACCOUNTS:
        raise HTTPException(status_code=400, detail="这个模式还没有选择可用的交易账户（交易账户按钮）")
    rid = new_round(mode, req.kind, "手动触发")
    asyncio.create_task(run_round(mode, req.kind, "手动触发", rid))
    return {"ok": True, "roundId": rid}
