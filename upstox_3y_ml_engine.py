import gzip
import io
import json
import os
import re
import time
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ==========================================
# UPSTOX 3Y SMALLCAP ENGINE CONFIG (₹3 CRORE)
# ==========================================
STARTING_CAPITAL = 30_000_000.0
TEST_START_DATE = "2023-12-11"
WARMUP_DAYS_BEFORE_START = 430

MAX_HOLDINGS = 20
SINGLE_STOCK_CAP = 0.06
TRAIL_STOP_DROP = 0.25
BREADTH_ENTRY_FLOOR = 0.40

# Delivery friction + slippage (per leg)
ENTRY_FRICTION = 0.0010 + 0.00015 + 0.00005 + 0.0015
EXIT_FRICTION = 0.0010 + 0.00005 + 0.0015

UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
USE_SANDBOX = os.getenv("UPSTOX_SANDBOX", "true").lower() == "true"
PLACE_SANDBOX_ORDERS = os.getenv("PLACE_SANDBOX_ORDERS", "false").lower() == "true"

UPSTOX_HIST_V3_BASE = "https://api.upstox.com/v3/historical-candle"
UPSTOX_ORDER_V3_URL = "https://api-hft.upstox.com/v3/order/place"
NSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"

EXPLICIT_UNIVERSE_CSV = os.getenv("UNIVERSE_CSV_FILE", "").strip()
QUARTER_DIR = os.path.join("data", "universes")
UPLOADED_UNIVERSE_CSV = os.path.join("data", "active_universe.csv")
LEGACY_UNIVERSE_CSV = "ind_niftysmallcap250list.csv"

ML_LEDGER_FILE = "upstox_ml_ledger.json"
BASELINE_LEDGER_FILE = "upstox_baseline_ledger.json"
REPORT_DIR = "upstox_reports"
os.makedirs(REPORT_DIR, exist_ok=True)


def _clean_code(val: object) -> str:
    return str(val).strip().strip('"').strip("'").upper()


def _extract_isin_from_key(inst_key: str) -> str:
    if "|" not in inst_key:
        return ""
    tail = _clean_code(inst_key.split("|")[-1])
    return tail if re.match(r"^IN[A-Z0-9]{10}$", tail) else ""


def _parse_year_quarter(filename: str) -> tuple[int, int] | None:
    m1 = re.search(r"(20\d{2})[-_]?Q([1-4])", filename, re.IGNORECASE)
    if m1:
        return (int(m1.group(1)), int(m1.group(2)))
    m2 = re.search(r"Q([1-4])[-_]?(20\d{2})", filename, re.IGNORECASE)
    if m2:
        return (int(m2.group(2)), int(m2.group(1)))
    return None


def _quarter_sort_key(filename: str) -> tuple[int, int, str]:
    yq = _parse_year_quarter(filename)
    if yq:
        return (yq[0], yq[1], filename)
    return (0, 0, filename)


def load_universe_from_csv(csv_path: str) -> dict[str, list[str]]:
    df = pd.read_csv(csv_path, dtype=str)
    col_map = {c.strip().lower(): c for c in df.columns}
    sym_col = (
        col_map.get("symbol")
        or col_map.get("tradingsymbol")
        or col_map.get("trading_symbol")
        or col_map.get("ticker")
    )
    isin_col = (
        col_map.get("isin")
        or col_map.get("isin code")
        or col_map.get("isin_code")
        or col_map.get("isin_number")
    )

    symbols = []
    isins = []
    if sym_col:
        symbols = [s for s in (_clean_code(v) for v in df[sym_col].dropna()) if s and s != "NAN"]
        symbols = list(dict.fromkeys(symbols))
    if isin_col:
        isins = [i for i in (_clean_code(v) for v in df[isin_col].dropna()) if i and i != "NAN"]
        isins = list(dict.fromkeys(isins))

    if not symbols and not isins:
        raise ValueError(f"No Symbol or ISIN column found in '{csv_path}'. Columns: {list(df.columns)}")

    print(f"[Universe] Loaded '{csv_path}' | Symbols={len(symbols)} | ISINs={len(isins)}")
    return {"symbols": symbols, "isins": isins}


def download_nse_eq_master() -> pd.DataFrame:
    print("[Instruments] Downloading Upstox NSE instrument master...")
    resp = requests.get(NSE_INSTRUMENTS_URL, timeout=30)
    resp.raise_for_status()
    with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
        idf = pd.read_csv(gz, dtype=str, low_memory=False)

    cols_lower = {c.strip().lower(): c for c in idf.columns}
    seg_col = cols_lower.get("segment")
    exch_col = cols_lower.get("exchange")
    itype_col = cols_lower.get("instrument_type")
    symbol_col = cols_lower.get("tradingsymbol") or cols_lower.get("trading_symbol")
    key_col = cols_lower.get("instrument_key") or cols_lower.get("instrument_token")
    isin_master_col = (
        cols_lower.get("isin")
        or cols_lower.get("isin_code")
        or cols_lower.get("isin_number")
    )

    if not symbol_col or not key_col:
        raise KeyError(f"Missing symbol/key columns in NSE instruments CSV. Available: {list(idf.columns)}")

    eq_df = idf.copy()
    mask = pd.Series(True, index=eq_df.index)
    if seg_col:
        mask = mask & eq_df[seg_col].map(_clean_code).isin(["NSE_EQ", "NSE"])
    elif exch_col:
        mask = mask & eq_df[exch_col].map(_clean_code).isin(["NSE_EQ", "NSE"])
    if itype_col:
        mask = mask & eq_df[itype_col].map(_clean_code).isin(["EQ", "EQUITY"])

    eq_df = eq_df[mask].copy()
    eq_df["_sym_clean"] = eq_df[symbol_col].map(_clean_code)
    eq_df["_key_clean"] = eq_df[key_col].map(_clean_code)
    if isin_master_col:
        eq_df["_isin_clean"] = eq_df[isin_master_col].map(_clean_code)
    else:
        eq_df["_isin_clean"] = eq_df["_key_clean"].map(_extract_isin_from_key)
    return eq_df


def map_universe_with_master(eq_df: pd.DataFrame, universe: dict[str, list[str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    target_syms = set(universe.get("symbols", []))
    target_isins = set(universe.get("isins", []))

    if target_syms:
        sym_sub = eq_df[eq_df["_sym_clean"].isin(target_syms)].drop_duplicates(subset=["_sym_clean"])
        for _, r in sym_sub.iterrows():
            if r["_sym_clean"] and r["_key_clean"]:
                mapping[r["_sym_clean"]] = r["_key_clean"]

    if target_isins:
        isin_sub = eq_df[eq_df["_isin_clean"].isin(target_isins)].drop_duplicates(subset=["_isin_clean"])
        for _, r in isin_sub.iterrows():
            sym_name = r["_sym_clean"] or r["_isin_clean"]
            if sym_name and r["_key_clean"] and sym_name not in mapping:
                mapping[sym_name] = r["_key_clean"]

    return mapping


def load_quarterly_universes(eq_df: pd.DataFrame) -> tuple[dict[tuple[int, int], set[str]], dict[str, str]]:
    quarterly_syms: dict[tuple[int, int], set[str]] = {}
    combined_tokens: dict[str, str] = {}

    if os.path.isdir(QUARTER_DIR):
        q_files = [
            os.path.join(QUARTER_DIR, f)
            for f in os.listdir(QUARTER_DIR)
            if f.lower().endswith(".csv") and os.path.isfile(os.path.join(QUARTER_DIR, f))
        ]
        q_files.sort(key=lambda p: _quarter_sort_key(os.path.basename(p)))

        for path in q_files:
            yq = _parse_year_quarter(os.path.basename(path))
            if not yq:
                continue
            uni = load_universe_from_csv(path)
            tmap = map_universe_with_master(eq_df, uni)
            quarterly_syms[yq] = set(tmap.keys())
            combined_tokens.update(tmap)

    if not quarterly_syms:
        fallback_csv = None
        if EXPLICIT_UNIVERSE_CSV and os.path.exists(EXPLICIT_UNIVERSE_CSV):
            fallback_csv = EXPLICIT_UNIVERSE_CSV
        elif os.path.exists(UPLOADED_UNIVERSE_CSV):
            fallback_csv = UPLOADED_UNIVERSE_CSV
        elif os.path.exists(LEGACY_UNIVERSE_CSV):
            fallback_csv = LEGACY_UNIVERSE_CSV

        if fallback_csv:
            fb_uni = load_universe_from_csv(fallback_csv)
            fb_map = map_universe_with_master(eq_df, fb_uni)
            combined_tokens.update(fb_map)
            quarterly_syms[(0, 0)] = set(fb_map.keys())

    if not combined_tokens:
        raise RuntimeError("No symbols mapped from any CSV file.")

    print(f"[Instruments] Mapped {len(combined_tokens)} unique symbols.")
    return quarterly_syms, combined_tokens


def get_allowed_syms_for_date(
    dt: pd.Timestamp,
    quarterly_syms: dict[tuple[int, int], set[str]],
) -> set[str] | None:
    if not quarterly_syms:
        return None
    if list(quarterly_syms.keys()) == [(0, 0)]:
        return quarterly_syms[(0, 0)]

    target = (int(dt.year), int(dt.quarter))
    eligible = [k for k in sorted(quarterly_syms.keys()) if k <= target]
    if eligible:
        return quarterly_syms[eligible[-1]]
    return quarterly_syms[sorted(quarterly_syms.keys())[0]]


def fetch_upstox_3y_candles(token_map: dict[str, str], access_token: str) -> dict[str, pd.DataFrame]:
    if not access_token:
        raise RuntimeError(
            "UPSTOX_ACCESS_TOKEN is missing. Provide it via workflow_dispatch input or GitHub Secrets."
        )

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }
    to_date = pd.Timestamp.utcnow().tz_localize(None).strftime("%Y-%m-%d")
    start_ts = pd.to_datetime(TEST_START_DATE) - timedelta(days=WARMUP_DAYS_BEFORE_START)
    from_date = start_ts.strftime("%Y-%m-%d")

    candles_by_sym: dict[str, pd.DataFrame] = {}
    sample_error = None
    short_history_count = 0

    for sym, inst_key in token_map.items():
        encoded_key = requests.utils.quote(inst_key, safe="")
        url = f"{UPSTOX_HIST_V3_BASE}/{encoded_key}/days/1/{to_date}/{from_date}"
        try:
            r = requests.get(url, headers=headers, timeout=20)
            if r.status_code != 200:
                if sample_error is None:
                    sample_error = f"{sym} ({inst_key}) -> HTTP {r.status_code}: {r.text[:200]}"
                continue
            raw_candles = r.json().get("data", {}).get("candles", [])
            if len(raw_candles) < 260:
                short_history_count += 1
                continue

            rows = []
            for c in raw_candles:
                if len(c) >= 6:
                    rows.append({
                        "Date": pd.to_datetime(c[0]).tz_localize(None).normalize(),
                        "Open": float(c[1]),
                        "High": float(c[2]),
                        "Low": float(c[3]),
                        "Close": float(c[4]),
                        "Volume": float(c[5]),
                    })
            df = pd.DataFrame(rows).dropna(subset=["Close", "Volume"])
            if len(df) < 260:
                short_history_count += 1
                continue
            df = df.drop_duplicates(subset=["Date"]).sort_values("Date").set_index("Date")
            candles_by_sym[sym] = df
        except Exception as exc:
            if sample_error is None:
                sample_error = f"{sym} ({inst_key}) -> {exc}"
            continue

    print(
        f"[Upstox 3Y V3 Data] Ready={len(candles_by_sym)} | ShortHistory(<260)={short_history_count} | "
        f"Range={from_date}..{to_date} (Test start: {TEST_START_DATE})"
    )
    if sample_error and not candles_by_sym:
        print(f"[Upstox V3 Sample Error] {sample_error}")
    return candles_by_sym


def send_upstox_order_v3(
    access_token: str,
    instrument_token: str,
    side: str,
    qty: int,
    dry_run: bool = True,
    tag: str = "smallcap_multibagger_3y",
) -> dict:
    payload = {
        "quantity": int(qty),
        "product": "D",
        "validity": "DAY",
        "price": 0,
        "tag": tag,
        "instrument_token": instrument_token,
        "order_type": "MARKET",
        "transaction_type": side,
        "disclosed_quantity": 0,
        "trigger_price": 0,
        "is_amo": False,
        "slice": True,
    }
    if dry_run or not access_token:
        return {"mode": "DRY_RUN", "payload": payload}

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if USE_SANDBOX:
        headers["X-Sandbox"] = "true"

    resp = requests.post(UPSTOX_ORDER_V3_URL, json=payload, headers=headers, timeout=15)
    return {"mode": "SANDBOX_LIVE" if USE_SANDBOX else "LIVE", "status": resp.status_code, "response": resp.json()}


def build_features(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    enriched = {}
    for sym, df in bars.items():
        d = df.copy()
        d["daily_ret"] = d["Close"].pct_change()
        d["dma_50"] = d["Close"].rolling(50).mean()
        d["dma_100"] = d["Close"].rolling(100).mean()
        d["dma_200"] = d["Close"].rolling(200).mean()

        mom_12m_1m = (d["Close"].shift(21) / d["Close"].shift(252)) - 1.0
        vol_60d = d["daily_ret"].rolling(60).std() * np.sqrt(252)
        d["adj_mom"] = mom_12m_1m / vol_60d.replace(0, np.nan)

        d["trend_score"] = (d["Close"] > d["dma_50"]).astype(float).rolling(126).mean()

        up_vol = np.where(d["Close"] > d["Close"].shift(1), d["Volume"], 0.0)
        dn_vol = np.where(d["Close"] < d["Close"].shift(1), d["Volume"], 0.0)
        vol_ratio = (
            pd.Series(up_vol, index=d.index).rolling(60).mean()
            / pd.Series(dn_vol, index=d.index).rolling(60).mean().replace(0, np.nan)
        )
        high_52w = d["High"].rolling(252).max()
        d["flow_score"] = vol_ratio.clip(0, 5) * (d["Close"] / high_52w.replace(0, np.nan))

        d["adtv_20d"] = (d["Close"] * d["Volume"]).rolling(20).mean()
        d["circuit_lock"] = (d["High"] == d["Low"]) | (d["Volume"] == 0)
        d["vol_20d"] = d["daily_ret"].rolling(20).std() * np.sqrt(252)
        enriched[sym] = d
    return enriched


def build_breadth_table(
    enriched: dict[str, pd.DataFrame],
    all_trading_days: list[pd.Timestamp],
) -> pd.DataFrame:
    if not all_trading_days:
        raise RuntimeError(
            "No trading days available from candle data. Check instrument mapping and UPSTOX_ACCESS_TOKEN."
        )

    rows = []
    for dt in all_trading_days:
        above_200 = 0
        elig_200 = 0
        for df in enriched.values():
            if dt not in df.index:
                continue
            row = df.loc[dt]
            if pd.notna(row["dma_200"]):
                elig_200 += 1
                if row["Close"] > row["dma_200"]:
                    above_200 += 1

        breadth_200 = (above_200 / elig_200) if elig_200 > 0 else 0.0
        rows.append({
            "Date": dt,
            "breadth_200": breadth_200,
            "quarter": int(dt.quarter),
            "month": int(dt.month),
        })

    return pd.DataFrame(rows).sort_values("Date").set_index("Date")


def run_simulation(
    enriched: dict[str, pd.DataFrame],
    token_map: dict[str, str],
    breadth_df: pd.DataFrame,
    quarterly_syms: dict[tuple[int, int], set[str]] | None = None,
    dispatch_orders: bool = False,
) -> dict:
    all_trading_days = sorted(list(breadth_df.index))
    day_series = pd.Series(all_trading_days, index=all_trading_days)
    month_ends = set(day_series.groupby(day_series.index.to_period("M")).last().values)

    test_start_ts = pd.to_datetime(TEST_START_DATE)
    eligible_days = [dt for dt in all_trading_days if dt >= test_start_ts]

    cash = STARTING_CAPITAL
    book: dict[str, dict] = {}
    closed: list[dict] = []
    nav_hist: list[dict] = []
    order_audit: list[dict] = []
    turnover = 0.0
    circuit_holds = 0

    dry_run = not (dispatch_orders and PLACE_SANDBOX_ORDERS)
    tag = "smallcap_multibagger_3y"

    for dt in eligible_days:
        dt_str = dt.strftime("%Y-%m-%d")
        is_rebalance_day = dt in month_ends
        r_row = breadth_df.loc[dt]
        breadth = float(r_row["breadth_200"])

        # 1. Daily 25% trailing stop exits
        exits_today = []
        for sym, pos in list(book.items()):
            df = enriched.get(sym)
            if df is None or dt not in df.index:
                continue
            row = df.loc[dt]
            px = float(row["Close"])
            pos["last_px"] = px
            pos["high_watermark"] = max(float(pos["high_watermark"]), px)

            if px <= float(pos["high_watermark"]) * (1.0 - TRAIL_STOP_DROP):
                if bool(row["circuit_lock"]):
                    circuit_holds += 1
                else:
                    exits_today.append((sym, px, "25% Trailing Stop"))

        for sym, exit_px, reason in exits_today:
            pos = book.pop(sym)
            inst_key = token_map.get(sym, pos.get("instrument_key", ""))
            if inst_key:
                res = send_upstox_order_v3(UPSTOX_ACCESS_TOKEN, inst_key, "SELL", pos["shares"], dry_run=dry_run, tag=tag)
                order_audit.append({"Date": dt_str, "Symbol": sym, "Side": "SELL", "Shares": pos["shares"], "Audit": res})

            gross_val = pos["shares"] * exit_px
            net_val = gross_val * (1.0 - EXIT_FRICTION)
            cash += net_val
            turnover += gross_val
            net_pnl = net_val - pos["total_cost"]
            mult = net_val / pos["total_cost"]
            closed.append({
                "Ticker": sym,
                "BuyDate": pos["buy_date"],
                "SellDate": dt_str,
                "DaysHeld": (dt - pd.to_datetime(pos["buy_date"])).days,
                "BuyPx": round(pos["buy_px"], 2),
                "SellPx": round(exit_px, 2),
                "NetPnL": round(net_pnl, 2),
                "ReturnPct": round((mult - 1.0) * 100, 2),
                "Multiple": round(mult, 2),
                "Reason": reason,
            })

        # 2. Month-end rebalance
        if is_rebalance_day:
            allowed_syms = get_allowed_syms_for_date(dt, quarterly_syms or {})
            years_since_2023 = max(0, dt.year - 2023)
            adtv_cutoff = 30_000_000 * (1.18 ** years_since_2023)

            scored = []
            for sym, df in enriched.items():
                if allowed_syms is not None and sym not in allowed_syms:
                    continue
                if dt not in df.index:
                    continue
                row = df.loc[dt]
                if (
                    pd.notna(row["adj_mom"])
                    and pd.notna(row["trend_score"])
                    and pd.notna(row["flow_score"])
                    and pd.notna(row["dma_200"])
                    and row["adtv_20d"] >= adtv_cutoff
                    and not bool(row["circuit_lock"])
                ):
                    scored.append({
                        "sym": sym,
                        "px": float(row["Close"]),
                        "dma_100": float(row["dma_100"]),
                        "dma_200": float(row["dma_200"]),
                        "adj_mom": float(row["adj_mom"]),
                        "trend_score": float(row["trend_score"]),
                        "flow_score": float(row["flow_score"]),
                        "vol_20d": float(row["vol_20d"]) if pd.notna(row["vol_20d"]) else 0.35,
                        "adtv_20d": float(row["adtv_20d"]),
                    })

            if len(scored) >= 30:
                sdf = pd.DataFrame(scored)
                sdf["r_mom"] = sdf["adj_mom"].rank(pct=True)
                sdf["r_trd"] = sdf["trend_score"].rank(pct=True)
                sdf["r_flw"] = sdf["flow_score"].rank(pct=True)
                sdf["alpha_score"] = 0.45 * sdf["r_mom"] + 0.30 * sdf["r_trd"] + 0.25 * sdf["r_flw"]
                sdf["rank_pct"] = sdf["alpha_score"].rank(pct=True)
                rank_lookup = sdf.set_index("sym").to_dict("index")

                for sym in list(book.keys()):
                    pos = book[sym]
                    meta = rank_lookup.get(sym)
                    df = enriched.get(sym)
                    if df is None or dt not in df.index:
                        continue
                    row = df.loc[dt]
                    px = float(row["Close"])
                    pos["last_px"] = px

                    weak_rank = (meta is None) or (meta["rank_pct"] < 0.65)
                    lost_100dma = pd.notna(row["dma_100"]) and (px < float(row["dma_100"]))

                    if weak_rank and lost_100dma:
                        if bool(row["circuit_lock"]):
                            circuit_holds += 1
                            continue
                        pos = book.pop(sym)
                        inst_key = token_map.get(sym, pos.get("instrument_key", ""))
                        if inst_key:
                            res = send_upstox_order_v3(UPSTOX_ACCESS_TOKEN, inst_key, "SELL", pos["shares"], dry_run=dry_run, tag=tag)
                            order_audit.append({"Date": dt_str, "Symbol": sym, "Side": "SELL", "Shares": pos["shares"], "Audit": res})

                        gross_val = pos["shares"] * px
                        net_val = gross_val * (1.0 - EXIT_FRICTION)
                        cash += net_val
                        turnover += gross_val
                        net_pnl = net_val - pos["total_cost"]
                        mult = net_val / pos["total_cost"]
                        closed.append({
                            "Ticker": sym,
                            "BuyDate": pos["buy_date"],
                            "SellDate": dt_str,
                            "DaysHeld": (dt - pd.to_datetime(pos["buy_date"])).days,
                            "BuyPx": round(pos["buy_px"], 2),
                            "SellPx": round(px, 2),
                            "NetPnL": round(net_pnl, 2),
                            "ReturnPct": round((mult - 1.0) * 100, 2),
                            "Multiple": round(mult, 2),
                            "Reason": "Rank <65% + <100DMA",
                        })

                slots_free = MAX_HOLDINGS - len(book)
                if slots_free > 0 and breadth >= BREADTH_ENTRY_FLOOR:
                    entries = sdf[
                        (~sdf["sym"].isin(book.keys()))
                        & (sdf["rank_pct"] >= 0.85)
                        & (sdf["px"] > sdf["dma_200"])
                    ].sort_values("alpha_score", ascending=False).head(slots_free)

                    if not entries.empty:
                        held_val = sum(
                            pos["shares"] * float(enriched[s].loc[dt, "Close"])
                            if (s in enriched and dt in enriched[s].index)
                            else pos["shares"] * float(pos.get("last_px", pos["buy_px"]))
                            for s, pos in book.items()
                        )
                        total_nav = cash + held_val
                        inv_vol = 1.0 / entries["vol_20d"].clip(lower=0.15)
                        weights = inv_vol / inv_vol.sum()

                        for idx, row_pick in entries.iterrows():
                            sym = row_pick["sym"]
                            px = row_pick["px"]
                            alloc = min(
                                total_nav * SINGLE_STOCK_CAP,
                                cash * float(weights.loc[idx]),
                                row_pick["adtv_20d"] * 0.03,
                            )
                            if alloc < 50_000 or cash < alloc:
                                continue

                            qty = int((alloc / (1.0 + ENTRY_FRICTION)) // px)
                            if qty <= 0:
                                continue

                            gross_cost = qty * px
                            full_cost = gross_cost * (1.0 + ENTRY_FRICTION)
                            if full_cost > cash:
                                continue

                            inst_key = token_map.get(sym, "")
                            if inst_key:
                                res = send_upstox_order_v3(UPSTOX_ACCESS_TOKEN, inst_key, "BUY", qty, dry_run=dry_run, tag=tag)
                                order_audit.append({"Date": dt_str, "Symbol": sym, "Side": "BUY", "Shares": qty, "Audit": res})

                            cash -= full_cost
                            turnover += gross_cost
                            book[sym] = {
                                "instrument_key": inst_key,
                                "shares": qty,
                                "buy_date": dt_str,
                                "buy_px": px,
                                "high_watermark": px,
                                "last_px": px,
                                "total_cost": full_cost,
                            }

        # 3. Daily NAV snapshot
        held_val = 0.0
        for sym, pos in book.items():
            df = enriched.get(sym)
            if df is not None and dt in df.index:
                pos["last_px"] = float(df.loc[dt, "Close"])
            held_val += pos["shares"] * float(pos.get("last_px", pos["buy_px"]))

        nav_hist.append({
            "Date": dt_str,
            "NAV": round(cash + held_val, 2),
            "Cash": round(cash, 2),
            "Invested": round(held_val, 2),
            "Positions": len(book),
            "BreadthPct": round(breadth * 100, 2),
            "MLProbUp21d": 1.0,
            "ExposureScale": 1.0,
        })

    return {
        "engine_mode": "ORIGINAL_RULES",
        "starting_capital": STARTING_CAPITAL,
        "test_window_start": TEST_START_DATE,
        "cash_balance": round(cash, 2),
        "open_book": book,
        "closed_trades": closed,
        "nav_history": nav_hist,
        "order_audit": order_audit,
        "ml_regime_audit": [],
        "cumulative_turnover": round(turnover, 2),
        "circuit_holds": circuit_holds,
        "last_run_date": nav_hist[-1]["Date"] if nav_hist else None,
    }


def save_and_export(ledger: dict) -> None:
    with open(ML_LEDGER_FILE, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2)
    with open(BASELINE_LEDGER_FILE, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2)

    nav_df = pd.DataFrame(ledger["nav_history"])
    nav_df.to_csv(os.path.join(REPORT_DIR, "upstox_ml_nav_history.csv"), index=False)
    nav_df.to_csv(os.path.join(REPORT_DIR, "upstox_baseline_nav_history.csv"), index=False)

    if ledger.get("closed_trades"):
        pd.DataFrame(ledger["closed_trades"]).to_csv(
            os.path.join(REPORT_DIR, "upstox_ml_closed_trades.csv"), index=False
        )

    comp = nav_df[["Date", "NAV", "BreadthPct"]].rename(columns={"NAV": "ML_NAV"})
    comp["Baseline_NAV"] = comp["ML_NAV"]
    comp["Diff_INR"] = 0.0
    comp.to_csv(os.path.join(REPORT_DIR, "ml_vs_baseline_comparison.csv"), index=False)

    print(
        f"[Summary] Window: {nav_df['Date'].iloc[0]}..{nav_df['Date'].iloc[-1]} | "
        f"Final NAV: ₹{float(nav_df['NAV'].iloc[-1]):,.2f}"
    )


if __name__ == "__main__":
    t0 = time.time()
    eq_master = download_nse_eq_master()
    quarterly_syms, token_map = load_quarterly_universes(eq_master)
    bars = fetch_upstox_3y_candles(token_map, UPSTOX_ACCESS_TOKEN)
    if not bars:
        raise RuntimeError("No candle DataFrames returned from Upstox. Stopping before feature build.")
    enriched = build_features(bars)
    all_days = sorted(list(set().union(*(df.index for df in enriched.values()))))
    breadth_df = build_breadth_table(enriched, all_days)

    ledger = run_simulation(enriched, token_map, breadth_df, quarterly_syms=quarterly_syms, dispatch_orders=True)
    save_and_export(ledger)
    print(f"[Done] Completed in {time.time() - t0:.1f}s.")
