import base64
import hashlib
import hmac
import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/exchange", tags=["exchange"])

OKX_BASE_URL = "https://www.okx.com"
BACKEND_TOKEN = os.getenv("BACKEND_TOKEN", "").strip()
SECRETS_FILE = "/root/agent-backend/exchange_secrets.json"

DEFAULT_STORE: Dict[str, Dict[str, Any]] = {
    "binance": {"apiKey": "", "apiSecret": "", "status": "yellow"},
    "okx": {"apiKey": "", "apiSecret": "", "passphrase": "", "status": "yellow"},
}


def _load_store() -> Dict[str, Dict[str, Any]]:
    store = {
        "binance": dict(DEFAULT_STORE["binance"]),
        "okx": dict(DEFAULT_STORE["okx"]),
    }
    try:
        if os.path.exists(SECRETS_FILE):
            with open(SECRETS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    for k in ("binance", "okx"):
                        if isinstance(data.get(k), dict):
                            store[k].update(data[k])
    except Exception:
        pass
    return store


def _save_store(store: Dict[str, Dict[str, Any]]) -> None:
    try:
        with open(SECRETS_FILE, "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


EXCHANGE_CONFIG_STORE: Dict[str, Dict[str, Any]] = _load_store()


class ExchangeConfigReq(BaseModel):
    exchange: str
    config: Dict[str, Any]


class ExchangeOverviewReq(BaseModel):
    exchange: str = "okx"
    config: Optional[Dict[str, Any]] = None


def verify_token(x_backend_token: Optional[str]) -> None:
    if BACKEND_TOKEN and (x_backend_token or "").strip() != BACKEND_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid backend token")


def _okx_sign(timestamp: str, method: str, request_path: str, body_str: str, secret: str) -> str:
    prehash = f"{timestamp}{method.upper()}{request_path}{body_str}"
    digest = hmac.new(secret.encode("utf-8"), prehash.encode("utf-8"), hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def _okx_iso_timestamp() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _resolve_okx_cfg(req_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    stored = EXCHANGE_CONFIG_STORE.get("okx") or {}
    merged = {
        "apiKey": str((req_cfg or {}).get("apiKey") or stored.get("apiKey") or "").strip(),
        "apiSecret": str((req_cfg or {}).get("apiSecret") or stored.get("apiSecret") or "").strip(),
        "passphrase": str((req_cfg or {}).get("passphrase") or stored.get("passphrase") or "").strip(),
        "status": str((req_cfg or {}).get("status") or stored.get("status") or "yellow"),
    }
    if merged["apiKey"] and merged["apiSecret"] and merged["passphrase"]:
        EXCHANGE_CONFIG_STORE["okx"].update({
            "apiKey": merged["apiKey"],
            "apiSecret": merged["apiSecret"],
            "passphrase": merged["passphrase"],
        })
        _save_store(EXCHANGE_CONFIG_STORE)
    return merged


async def _okx_get(client: httpx.AsyncClient, path: str, cfg: Dict[str, Any]) -> Any:
    api_key = str(cfg.get("apiKey") or "").strip()
    api_secret = str(cfg.get("apiSecret") or "").strip()
    passphrase = str(cfg.get("passphrase") or "").strip()
    if not api_key or not api_secret or not passphrase:
        raise HTTPException(status_code=400, detail="OKX API Key / Secret / Passphrase 不完整")

    ts = _okx_iso_timestamp()
    sign = _okx_sign(ts, "GET", path, "", api_secret)
    headers = {
        "OK-ACCESS-KEY": api_key,
        "OK-ACCESS-SIGN": sign,
        "OK-ACCESS-TIMESTAMP": ts,
        "OK-ACCESS-PASSPHRASE": passphrase,
        "Content-Type": "application/json",
    }
    resp = await client.get(f"{OKX_BASE_URL}{path}", headers=headers, timeout=15.0)
    data = resp.json()
    if resp.status_code != 200 or str(data.get("code", "0")) != "0":
        raise HTTPException(status_code=400, detail=f"OKX 接口错误: {data.get('msg') or resp.text}")
    return data.get("data") or []


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def _window_start_ms(period: str, now_dt: datetime) -> int:
    if period == "day":
        start_dt = now_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    elif period == "week":
        start_dt = (now_dt - timedelta(days=now_dt.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    elif period == "month":
        start_dt = now_dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    else:
        q_month = ((now_dt.month - 1) // 3) * 3 + 1
        start_dt = now_dt.replace(month=q_month, day=1, hour=0, minute=0, second=0, microsecond=0)
    return int(start_dt.timestamp() * 1000)


def _bucket_label(dt: datetime, period: str) -> str:
    if period == "day":
        return dt.strftime("%m-%d")
    if period == "week":
        return dt.strftime("%m-%d %H:%M")
    if period == "month":
        return dt.strftime("%m-%d")
    return dt.strftime("%m-%d")


def _extract_records(positions_history: List[Dict[str, Any]], bills: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen_ids = set()

    for row in positions_history or []:
        pnl = _safe_float(row.get("realizedPnl"), 0.0)
        if abs(pnl) < 1e-8:
            continue
        ts_ms = int(_safe_float(row.get("uTime") or row.get("cTime"), 0.0))
        pos_id = str(row.get("posId") or f"pos_{ts_ms}_{pnl}")
        if pos_id in seen_ids:
            continue
        seen_ids.add(pos_id)

        dt = datetime.fromtimestamp(ts_ms / 1000.0) if ts_ms > 0 else datetime.now()
        inst_id = str(row.get("instId") or "")
        side_raw = str(row.get("direction") or row.get("posSide") or "").lower()
        side_cn = "做空" if "short" in side_raw else "做多"
        lev = str(row.get("lever") or "")
        lev_str = f" {lev}x" if lev else ""

        avg_px = _safe_float(row.get("openAvgPx"), 0.0)
        close_px = _safe_float(row.get("closeAvgPx"), 0.0)
        roi_pct = 0.0
        if avg_px > 0 and close_px > 0:
            raw_move = ((close_px - avg_px) / avg_px) * 100.0
            if "short" in side_raw:
                raw_move = -raw_move
            lev_num = _safe_float(lev, 1.0)
            roi_pct = round(raw_move * (lev_num if lev_num > 0 else 1.0), 1)

        records.append({
            "symbol": inst_id,
            "side": f"{side_cn}{lev_str}",
            "pnl": round(pnl, 2),
            "roi": roi_pct,
            "time": dt.strftime("%m-%d %H:%M"),
            "ts": ts_ms,
        })

    # 仅在 positions_history 无记录时补充账单明细中的交易/结算盈亏，避免与历史仓位重复叠加
    if not records:
        allowed_bill_types = {"1", "2", "3", "4", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "20", "21"}
    # 补充账单明细中具有明显盈亏变动的交易/结算记录，过滤微不足道的碎账单
    allowed_bill_types = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "20", "21"}
    for b in bills or []:
        b_type = str(b.get("type") or "").strip()
        if b_type and b_type not in allowed_bill_types:
            continue
        pnl = _safe_float(b.get("pnl"), 0.0)
        if abs(pnl) < 0.01:
            continue
        bill_id = str(b.get("billId") or "")
        if bill_id and bill_id in seen_ids:
            continue
        if bill_id:
            seen_ids.add(bill_id)
        ts_ms = int(_safe_float(b.get("ts"), 0.0))
        dt = datetime.fromtimestamp(ts_ms / 1000.0) if ts_ms > 0 else datetime.now()
        records.append({
            "symbol": str(b.get("instId") or b.get("ccy") or "OKX"),
            "side": "账单结算",
            "pnl": round(pnl, 2),
            "roi": 0.0,
            "time": dt.strftime("%m-%d %H:%M"),
            "ts": ts_ms,
        })

    records.sort(key=lambda x: x["ts"])
    return records


def _build_stats_from_okx_history(
    equity: float,
    upnl: float,
    positions_history: List[Dict[str, Any]],
    bills: List[Dict[str, Any]],
) -> Dict[str, Any]:
    now = datetime.now()
    now_ms = int(now.timestamp() * 1000)
    cur_ym = now.strftime("%Y-%m")
    today_slash = now.strftime("%Y/%m/%d")

    records = _extract_records(positions_history, bills)
    daily_map: Dict[str, Dict[str, Any]] = {
        cur_ym: {"asOfDate": today_slash, "periodPnl": 0.0, "days": {}}
    }

    for r in records:
        ts_ms = int(r["ts"] or now_ms)
        dt = datetime.fromtimestamp(ts_ms / 1000.0)
        ym = dt.strftime("%Y-%m")
        day_num = dt.day
        pnl = float(r["pnl"])
        if ym not in daily_map:
            daily_map[ym] = {"asOfDate": today_slash, "periodPnl": 0.0, "days": {}}
        daily_map[ym]["days"][day_num] = round(_safe_float(daily_map[ym]["days"].get(day_num), 0.0) + pnl, 2)
        daily_map[ym]["periodPnl"] = round(_safe_float(daily_map[ym]["periodPnl"], 0.0) + pnl, 2)

    total_all_pnl = sum(float(r["pnl"]) for r in records)
    base_capital = max(equity - total_all_pnl - upnl, 0.0)

    kline_out: Dict[str, Any] = {}
    wr_out: Dict[str, Any] = {}
    plr_out: Dict[str, Any] = {}

    for period in ("day", "week", "month", "quarter"):
        start_ms = _window_start_ms(period, now)
        scoped = [r for r in records if int(r["ts"] or 0) >= start_ms]
        prior = [r for r in records if int(r["ts"] or 0) < start_ms]

        wins = [r for r in scoped if float(r["pnl"]) > 0]
        losses = [r for r in scoped if float(r["pnl"]) < 0]
        total_cnt = len(scoped)
        win_rate_pct = round((len(wins) / total_cnt) * 100.0, 1) if total_cnt > 0 else 0.0
        avg_win = round(sum(float(r["pnl"]) for r in wins) / len(wins), 2) if wins else 0.0
        avg_loss_abs = round(abs(sum(float(r["pnl"]) for r in losses)) / len(losses), 2) if losses else 0.0
        plr_ratio = round(avg_win / avg_loss_abs, 2) if avg_loss_abs > 0 else 0.0

        wr_out[period] = {"rate": win_rate_pct, "wins": len(wins), "total": total_cnt}
        plr_out[period] = {"ratio": plr_ratio, "avgWin": avg_win, "avgLoss": avg_loss_abs}

        if period == "day":
            day_pnl_map: Dict[str, float] = {}
            for r in records:
                r_ts = int(r.get("ts") or 0)
                if r_ts <= 0:
                    continue
                r_lbl = datetime.fromtimestamp(r_ts / 1000.0).strftime("%m-%d")
                day_pnl_map[r_lbl] = round(day_pnl_map.get(r_lbl, 0.0) + float(r.get("pnl") or 0.0), 2)

            start_day_dt = (now - timedelta(days=29)).replace(hour=0, minute=0, second=0, microsecond=0)
            steps: List[Dict[str, Any]] = []
            for idx_d in range(30):
                d_lbl = (start_day_dt + timedelta(days=idx_d)).strftime("%m-%d")
                steps.append({"label": d_lbl, "delta": day_pnl_map.get(d_lbl, 0.0)})

            prior_pnl = round(
                sum(
                    float(r.get("pnl") or 0.0)
                    for r in records
                    if int(r.get("ts") or 0) > 0
                    and datetime.fromtimestamp(int(r.get("ts") or 0) / 1000.0) < start_day_dt
                ),
                2,
            )
            scoped_pnl = round(sum(float(st["delta"]) for st in steps), 2)
        else:
            prior_pnl = sum(float(r["pnl"]) for r in prior)
            scoped_pnl = round(sum(float(r["pnl"]) for r in scoped), 2)

            buckets_order: List[str] = []
            bucket_vals: Dict[str, float] = {}
            for r in scoped:
                dt = datetime.fromtimestamp(int(r["ts"]) / 1000.0) if int(r["ts"]) > 0 else now
                lbl = _bucket_label(dt, period)
                if lbl not in bucket_vals:
                    bucket_vals[lbl] = 0.0
                    buckets_order.append(lbl)
                bucket_vals[lbl] = round(bucket_vals[lbl] + float(r["pnl"]), 2)

            steps: List[Dict[str, Any]] = []
            if len(buckets_order) >= 2:
                for lbl in buckets_order:
                    steps.append({"label": lbl, "delta": bucket_vals[lbl]})
            elif len(scoped) >= 2:
                for r in scoped:
                    dt = datetime.fromtimestamp(int(r["ts"]) / 1000.0) if int(r["ts"]) > 0 else now
                    lbl = dt.strftime("%H:%M:%S") if period == "day" else dt.strftime("%m-%d %H:%M")
                    steps.append({"label": lbl, "delta": float(r["pnl"])})
            elif len(buckets_order) == 1:
                lbl = buckets_order[0]
                prev_dt = datetime.fromtimestamp(max(0, (int(scoped[0]["ts"]) // 1000) - 86400)) if scoped and int(scoped[0].get("ts") or 0) > 0 else (now - timedelta(days=1))
                steps.append({"label": _bucket_label(prev_dt, period), "delta": 0.0})
                steps.append({"label": lbl, "delta": bucket_vals[lbl]})
            else:
                for d_offset in (-1, 0):
                    d_dt = now + timedelta(days=d_offset)
                    steps.append({"label": _bucket_label(d_dt, period), "delta": 0.0})

        candles: List[Dict[str, Any]] = []
        cum_pnl = prior_pnl
        for idx, st in enumerate(steps):
            open_p = round(cum_pnl, 2)
            is_last = idx == len(steps) - 1
            close_p = round(cum_pnl + float(st["delta"]) + (upnl if is_last else 0.0), 2)
            high_p = round(max(open_p, close_p), 2)
            low_p = round(min(open_p, close_p), 2)

            def _nv(p_val: float) -> float:
                if base_capital > 1e-6:
                    return round((base_capital + p_val) / base_capital, 3)
                return 1.0 if equity > 0 else 0.0

            def _roi(p_val: float) -> float:
                if base_capital > 1e-6:
                    return round((p_val / base_capital) * 100.0, 1)
                return 0.0

            nv_o, nv_c = _nv(open_p), _nv(close_p)
            roi_o, roi_c = _roi(open_p), _roi(close_p)

            candles.append({
                "label": st["label"],
                "nv": {"o": nv_o, "h": max(nv_o, nv_c), "l": min(nv_o, nv_c), "c": nv_c},
                "roi": {"o": roi_o, "h": max(roi_o, roi_c), "l": min(roi_o, roi_c), "c": roi_c},
                "pnl": {"o": open_p, "h": high_p, "l": low_p, "c": close_p},
                "cf": 0.0,
            })
            cum_pnl = round(cum_pnl + float(st["delta"]), 2)

        last_c = candles[-1]
        kline_out[period] = {
            "latestNv": last_c["nv"]["c"],
            "totalRoi": last_c["roi"]["c"],
            "pnlAmount": round(scoped_pnl + upnl, 2),
            "netCashflow": 0.0,
            "candles": candles,
        }

    all_wins = [r for r in records if float(r["pnl"]) > 0]
    all_losses = [r for r in records if float(r["pnl"]) < 0]
    top_wins = sorted(all_wins, key=lambda x: x["pnl"], reverse=True)[:10]
    top_losses = sorted(all_losses, key=lambda x: x["pnl"])[:10]

    return {
        "kline": kline_out,
        "winRate": wr_out,
        "plr": plr_out,
        "dailyCalendar": daily_map,
        "topWins": top_wins,
        "topLosses": top_losses,
        "fills": records,
    }


@router.post("/config")
async def save_exchange_config(req: ExchangeConfigReq, x_backend_token: Optional[str] = Header(default=None)):
    verify_token(x_backend_token)
    ex = req.exchange.strip().lower()
    if ex not in EXCHANGE_CONFIG_STORE:
        raise HTTPException(status_code=400, detail="Unsupported exchange")
    EXCHANGE_CONFIG_STORE[ex].update(req.config or {})
    _save_store(EXCHANGE_CONFIG_STORE)
    return {"ok": True, "exchange": ex}


@router.post("/test")
async def test_exchange_connection(req: ExchangeOverviewReq, x_backend_token: Optional[str] = Header(default=None)):
    verify_token(x_backend_token)
    ex = (req.exchange or "okx").strip().lower()
    if ex != "okx":
        raise HTTPException(status_code=400, detail="当前仅实现 OKX 实时接口，请先配置欧易")
    cfg = _resolve_okx_cfg(req.config)

    async with httpx.AsyncClient() as client:
        await _okx_get(client, "/api/v5/account/balance", cfg)
    EXCHANGE_CONFIG_STORE["okx"]["status"] = "green"
    _save_store(EXCHANGE_CONFIG_STORE)
    return {"ok": True, "exchange": "okx"}


@router.post("/okx/overview")
async def okx_overview(req: ExchangeOverviewReq, x_backend_token: Optional[str] = Header(default=None)):
    verify_token(x_backend_token)
    cfg = _resolve_okx_cfg(req.config)

    async with httpx.AsyncClient() as client:
        bal_list = await _okx_get(client, "/api/v5/account/balance", cfg)
        pos_list = await _okx_get(client, "/api/v5/account/positions", cfg)
        try:
            hist_list = await _okx_get(client, "/api/v5/account/positions-history?limit=100", cfg)
        except Exception:
            hist_list = []
        try:
            bills_list = await _okx_get(client, "/api/v5/account/bills?limit=100", cfg)
        except Exception:
            bills_list = []

    acct = bal_list[0] if bal_list else {}
    equity = _safe_float(acct.get("totalEq"), 0.0)
    avail_margin = 0.0
    for detail in acct.get("details") or []:
        if str(detail.get("ccy") or "").upper() == "USDT":
            avail_margin = _safe_float(detail.get("availEq") or detail.get("availBal"), 0.0)
            break
    if avail_margin == 0.0:
        avail_margin = _safe_float(acct.get("availEq"), 0.0)

    items: List[Dict[str, Any]] = []
    total_upnl = 0.0
    for p in pos_list:
        raw_pos = _safe_float(p.get("pos"), 0.0)
        if abs(raw_pos) < 1e-12:
            continue
        pos_side = str(p.get("posSide") or "").lower()
        if pos_side == "short":
            side = "short"
        elif pos_side == "long":
            side = "long"
        else:
            side = "short" if raw_pos < 0 else "long"

        qty = abs(raw_pos)
        lev = _safe_float(p.get("lever"), 1.0)
        entry = _safe_float(p.get("avgPx"), 0.0)
        mark = _safe_float(p.get("markPx"), 0.0)
        upnl = round(_safe_float(p.get("upl"), 0.0), 2)
        roi = round(_safe_float(p.get("uplRatio"), 0.0) * 100.0, 1)
        liq_px = _safe_float(p.get("liqPx"), 0.0)
        liq_dist = f"{liq_px:.2f}" if liq_px > 0 else "--"

        total_upnl += upnl
        items.append({
            "symbol": str(p.get("instId") or ""),
            "side": side,
            "lev": lev,
            "qty": qty,
            "size": f"{qty:g} 张",
            "entry": f"{entry:g}" if entry > 0 else "--",
            "mark": f"{mark:g}" if mark > 0 else "--",
            "upnl": upnl,
            "roi": roi,
            "liqDist": liq_dist,
        })

    upnl_final = round(total_upnl, 2) if items else round(_safe_float(acct.get("upl"), 0.0), 2)
    stats = _build_stats_from_okx_history(equity, upnl_final, hist_list, bills_list)

    return {
        "ok": True,
        "updatedAtText": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "positions": {
            "equity": round(equity, 2),
            "availMargin": round(avail_margin, 2),
            "upnl": upnl_final,
            "items": items,
        },
        "stats": stats,
    }