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
# UPSTOX 3Y ML SMALLCAP ENGINE CONFIG (₹3 CRORE)
# ==========================================
STARTING_CAPITAL = 30_000_000.0
TEST_START_DATE = "2023-12-11"
WARMUP_DAYS_BEFORE_START = 430

MAX_HOLDINGS = 20
SINGLE_STOCK_CAP = 0.06
TRAIL_STOP_DROP = 0.25
BREADTH_ENTRY_FLOOR = 0.40

# Walk-Forward ML Regime & Seasonality Overlay Config (Tuned Floor & Curve)
MIN_TRAIN_MONTHS = 6       # Prior realized month-ends needed before ML weights activate
FWD_HORIZON_DAYS = 21      # Forward trading days used to label realized historical regimes
L2_REG = 1.0               # L2 regularization strength against small-sample overfitting
MIN_EXPOSURE_SCALE = 0.55  # Raised from 0.25 so weak ML scores trim rather than starve entries
MAX_EXPOSURE_SCALE = 1.00  # Full deployment scale in high-confidence regimes
PROB_SCALE_LOW = 0.15      # Probability at or below which MIN_EXPOSURE_SCALE applies
PROB_SCALE_HIGH = 0.65     # Probability at or above which MAX_EXPOSURE_SCALE applies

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
    """Extracts trailing ISIN (e.g. INE040H01021) from keys like NSE_EQ|INE040H01021."""
    if "|" not in inst_key:
        return ""
    tail = _clean_code(inst_key.split("|")[-1])
    return tail if re.match(r"^IN[A-Z0-9]{10}$", tail) else ""


def _parse_year_quarter(filename: str) -> tuple[int, int] | None:
    """Parses (year, quarter) from filenames like 2023Q3, 2023-Q3, or Q3_2023."""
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
    """Loads symbols and/or ISINs from a CSV file."""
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
    """Downloads and normalizes the Upstox NSE equity master once."""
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
    """Maps a universe's symbols or ISINs to {symbol: instrument_key}."""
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
    """Loads all data/universes/*YYYYQn*.csv files and returns ({(y,q): set_of_syms}, combined_token_map)."""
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
                print(f"[Quarterly Universe Skip] Could not parse YYYYQn from '{os.path.basename(path)}'")
                continue
            uni = load_universe_from_csv(path)
            tmap = map_universe_with_master(eq_df, uni)
            quarterly_syms[yq] = set(tmap.keys())
            combined_tokens.update(tmap)
            print(f"[Quarterly Universe] {yq[0]}Q{yq[1]} -> {len(tmap)} mapped symbols ({os.path.basename(path)})")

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

    print(f"[Instruments] Total unique symbols across active/quarterly CSVs: {len(combined_tokens)}")
    return quarterly_syms, combined_tokens


def get_allowed_syms_for_date(
    dt: pd.Timestamp,
    quarterly_syms: dict[tuple[int, int], set[str]],
) -> set[str] | None:
    """Returns the allowed small-cap symbol set for dt's (year, quarter), or most recent prior quarter."""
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
    """Fetches daily OHLCV candles from Upstox V3 covering warmup + 3-year window."""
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
    tag: str = "smallcap_multibagger_3y_ml",
) -> dict:
    """Places or logs an Upstox V3 delivery order (supports sandbox/dry-run guard)."""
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


def build_regime_feature_table(
    enriched: dict[str, pd.DataFrame],
    all_trading_days: list[pd.Timestamp],
) -> pd.DataFrame:
    """Builds daily market-breadth, basket momentum/vol, and cyclical quarter/month features."""
    if not all_trading_days:
        raise RuntimeError(
            "No trading days available from candle data. Check instrument mapping and UPSTOX_ACCESS_TOKEN."
        )

    rows = []
    for dt in all_trading_days:
        above_200 = 0
        elig_200 = 0
        above_100 = 0
        elig_100 = 0
        rets_1d = []
        vols_20d = []

        for df in enriched.values():
            if dt not in df.index:
                continue
            row = df.loc[dt]
            if pd.notna(row["dma_200"]):
                elig_200 += 1
                if row["Close"] > row["dma_200"]:
                    above_200 += 1
            if pd.notna(row["dma_100"]):
                elig_100 += 1
                if row["Close"] > row["dma_100"]:
                    above_100 += 1
            if pd.notna(row["daily_ret"]):
                rets_1d.append(float(row["daily_ret"]))
            if pd.notna(row["vol_20d"]):
                vols_20d.append(float(row["vol_20d"]))

        breadth_200 = (above_200 / elig_200) if elig_200 > 0 else 0.0
        breadth_100 = (above_100 / elig_100) if elig_100 > 0 else 0.0
        basket_ret_1d = float(np.median(rets_1d)) if rets_1d else 0.0
        basket_vol_20d = float(np.median(vols_20d)) if vols_20d else 0.35

        month = int(dt.month)
        quarter = int(dt.quarter)
        rows.append({
            "Date": dt,
            "breadth_200": breadth_200,
            "breadth_100": breadth_100,
            "basket_ret_1d": basket_ret_1d,
            "basket_vol_20d": basket_vol_20d,
            "month": month,
            "quarter": quarter,
            "sin_m": np.sin(2.0 * np.pi * month / 12.0),
            "cos_m": np.cos(2.0 * np.pi * month / 12.0),
            "sin_q": np.sin(2.0 * np.pi * quarter / 4.0),
            "cos_q": np.cos(2.0 * np.pi * quarter / 4.0),
        })

    fdf = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    fdf["basket_index"] = (1.0 + fdf["basket_ret_1d"]).cumprod()
    fdf["basket_mom_21d"] = (fdf["basket_index"] / fdf["basket_index"].shift(21)) - 1.0
    fdf["breadth_delta_21d"] = fdf["breadth_200"] - fdf["breadth_200"].shift(21)
    fdf["fwd_21d_ret"] = (fdf["basket_index"].shift(-FWD_HORIZON_DAYS) / fdf["basket_index"]) - 1.0
    fdf["target_pos"] = np.where(
        fdf["fwd_21d_ret"].notna(),
        (fdf["fwd_21d_ret"] > 0.0).astype(float),
        np.nan,
    )
    return fdf.set_index("Date")


def fit_predict_walkforward_prob(
    history_df: pd.DataFrame,
    current_row: pd.Series,
    feature_cols: list[str],
    l2_reg: float = L2_REG,
) -> float:
    """Fits L2-regularized logistic regression strictly on past realized samples and scores current_row."""
    train = history_df.dropna(subset=feature_cols + ["target_pos"]).copy()
    if len(train) < MIN_TRAIN_MONTHS or train["target_pos"].nunique() < 2:
        return 0.55

    if current_row[feature_cols].isna().any():
        return 0.55

    X_raw = train[feature_cols].to_numpy(dtype=float)
    y = train["target_pos"].to_numpy(dtype=float)
    x_cur_raw = current_row[feature_cols].to_numpy(dtype=float)

    mu = X_raw.mean(axis=0)
    sd = X_raw.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)

    X = (X_raw - mu) / sd
    x_cur = (x_cur_raw - mu) / sd

    X_b = np.column_stack([np.ones(len(X)), X])
    x_cur_b = np.concatenate([[1.0], x_cur])

    w = np.zeros(X_b.shape[1], dtype=float)
    pen = np.concatenate([[0.0], np.full(len(feature_cols), l2_reg)])

    for _ in range(250):
        z = np.clip(X_b @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (X_b.T @ (p - y)) / len(y) + (pen * w) / len(y)
        w -= 0.15 * grad

    z_cur = float(np.clip(x_cur_b @ w, -30.0, 30.0))
    return float(1.0 / (1.0 + np.exp(-z_cur)))


def exposure_scale_from_prob(prob_up: float) -> float:
    """Maps regime probability [0..1] smoothly into [MIN_EXPOSURE_SCALE..MAX_EXPOSURE_SCALE]."""
    span = max(1e-6, PROB_SCALE_HIGH - PROB_SCALE_LOW)
    clipped = float(np.clip((prob_up - PROB_SCALE_LOW) / span, 0.0, 1.0))
    return round(MIN_EXPOSURE_SCALE + clipped * (MAX_EXPOSURE_SCALE - MIN_EXPOSURE_SCALE), 4)


def run_simulation(
    enriched: dict[str, pd.DataFrame],
    token_map: dict[str, str],
    regime_df: pd.DataFrame,
    quarterly_syms: dict[tuple[int, int], set[str]] | None = None,
    use_ml_regime: bool = True,
    dispatch_orders: bool = False,
) -> dict:
    """Runs full 3Y simulation with quarterly small-cap constituent switching at rebalance dates."""
    all_trading_days = sorted(list(regime_df.index))
    day_series = pd.Series(all_trading_days, index=all_trading_days)
    month_ends = set(day_series.groupby(day_series.index.to_period("M")).last().values)

    test_start_ts = pd.to_datetime(TEST_START_DATE)
    eligible_days = [dt for dt in all_trading_days if dt >= test_start_ts]

    feature_cols = [
        "breadth_200",
        "breadth_100",
        "basket_mom_21d",
        "breadth_delta_21d",
        "basket_vol_20d",
        "sin_m",
        "cos_m",
        "sin_q",
        "cos_q",
    ]

    cash = STARTING_CAPITAL
    book: dict[str, dict] = {}
    closed: list[dict] = []
    nav_hist: list[dict] = []
    order_audit: list[dict] = []
    ml_audit: list[dict] = []
    turnover = 0.0
    circuit_holds = 0

    dry_run = not (dispatch_orders and PLACE_SANDBOX_ORDERS)
    tag = "smallcap_multibagger_3y_ml" if use_ml_regime else "smallcap_multibagger_3y_base"

    realized_month_rows: list[pd.Series] = []
    start_pos_in_all = all_trading_days.index(eligible_days[0])
    for past_idx in range(0, max(0, start_pos_in_all - FWD_HORIZON_DAYS)):
        past_dt = all_trading_days[past_idx]
        if past_dt in month_ends and pd.notna(regime_df.loc[past_dt, "target_pos"]):
            realized_month_rows.append(regime_df.loc[past_dt])

    current_scale = MAX_EXPOSURE_SCALE
    current_prob = 0.55

    for dt in eligible_days:
        dt_str = dt.strftime("%Y-%m-%d")
        is_rebalance_day = dt in month_ends
        r_row = regime_df.loc[dt]
        breadth = float(r_row["breadth_200"])

        cur_all_idx = all_trading_days.index(dt)
        matured_idx = cur_all_idx - FWD_HORIZON_DAYS
        if matured_idx >= 0:
            matured_dt = all_trading_days[matured_idx]
            if matured_dt in month_ends and pd.notna(regime_df.loc[matured_dt, "target_pos"]):
                if not realized_month_rows or realized_month_rows[-1].name < matured_dt:
                    realized_month_rows.append(regime_df.loc[matured_dt])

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

        # 2. Month-end rebalance with quarterly constituent switching
        if is_rebalance_day:
            if use_ml_regime:
                hist_train_df = pd.DataFrame(realized_month_rows) if realized_month_rows else pd.DataFrame()
                current_prob = fit_predict_walkforward_prob(hist_train_df, r_row, feature_cols)
                current_scale = exposure_scale_from_prob(current_prob)
                ml_audit.append({
                    "Date": dt_str,
                    "Quarter": int(r_row["quarter"]),
                    "Month": int(r_row["month"]),
                    "Breadth200Pct": round(breadth * 100, 2),
                    "TrainSamples": int(len(hist_train_df)),
                    "MLProbUp21d": round(current_prob, 4),
                    "ExposureScale": current_scale,
                })
            else:
                current_prob = 1.0
                current_scale = 1.0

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

            if use_ml_regime:
                print(
                    f"[Rebalance {dt_str} | {dt.year}Q{dt.quarter}] "
                    f"Allowed={len(allowed_syms) if allowed_syms is not None else len(enriched)} | "
                    f"Scored(>=30 req)={len(scored)} | Scale={current_scale}"
                )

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
                        deployable_cash = cash * current_scale

                        inv_vol = 1.0 / entries["vol_20d"].clip(lower=0.15)
                        weights = inv_vol / inv_vol.sum()

                        for idx, row_pick in entries.iterrows():
                            sym = row_pick["sym"]
                            px = row_pick["px"]
                            alloc = min(
                                total_nav * SINGLE_STOCK_CAP * current_scale,
                                deployable_cash * float(weights.loc[idx]),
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
            "MLProbUp21d": round(current_prob, 4),
            "ExposureScale": round(current_scale, 4),
        })

    return {
        "engine_mode": "ML_WALKFORWARD_REGIME" if use_ml_regime else "BASELINE_RULES",
        "starting_capital": STARTING_CAPITAL,
        "test_window_start": TEST_START_DATE,
        "cash_balance": round(cash, 2),
        "open_book": book,
        "closed_trades": closed,
        "nav_history": nav_hist,
        "order_audit": order_audit,
        "ml_regime_audit": ml_audit,
        "cumulative_turnover": round(turnover, 2),
        "circuit_holds": circuit_holds,
        "last_run_date": nav_hist[-1]["Date"] if nav_hist else None,
    }


def save_and_export(ml_ledger: dict, base_ledger: dict) -> None:
    with open(ML_LEDGER_FILE, "w", encoding="utf-8") as fh:
        json.dump(ml_ledger, fh, indent=2)
    with open(BASELINE_LEDGER_FILE, "w", encoding="utf-8") as fh:
        json.dump(base_ledger, fh, indent=2)

    ml_nav = pd.DataFrame(ml_ledger["nav_history"])
    base_nav = pd.DataFrame(base_ledger["nav_history"])

    ml_nav.to_csv(os.path.join(REPORT_DIR, "upstox_ml_nav_history.csv"), index=False)
    base_nav.to_csv(os.path.join(REPORT_DIR, "upstox_baseline_nav_history.csv"), index=False)

    if ml_ledger.get("closed_trades"):
        pd.DataFrame(ml_ledger["closed_trades"]).to_csv(
            os.path.join(REPORT_DIR, "upstox_ml_closed_trades.csv"), index=False
        )
    if ml_ledger.get("ml_regime_audit"):
        pd.DataFrame(ml_ledger["ml_regime_audit"]).to_csv(
            os.path.join(REPORT_DIR, "upstox_ml_regime_audit.csv"), index=False
        )

    comp = pd.merge(
        ml_nav[["Date", "NAV", "BreadthPct", "MLProbUp21d", "ExposureScale"]],
        base_nav[["Date", "NAV"]].rename(columns={"NAV": "Baseline_NAV"}),
        on="Date",
        how="left",
    ).rename(columns={"NAV": "ML_NAV"})
    comp["Diff_INR"] = (comp["ML_NAV"] - comp["Baseline_NAV"]).round(2)
    comp.to_csv(os.path.join(REPORT_DIR, "ml_vs_baseline_comparison.csv"), index=False)

    print(
        f"[Summary] Window: {ml_nav['Date'].iloc[0]}..{ml_nav['Date'].iloc[-1]} | "
        f"ML NAV: ₹{float(ml_nav['NAV'].iloc[-1]):,.2f} | "
        f"Baseline NAV: ₹{float(base_nav['NAV'].iloc[-1]):,.2f}"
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
    regime_df = build_regime_feature_table(enriched, all_days)

    ml_ledger = run_simulation(enriched, token_map, regime_df, quarterly_syms=quarterly_syms, use_ml_regime=True, dispatch_orders=True)
    base_ledger = run_simulation(enriched, token_map, regime_df, quarterly_syms=quarterly_syms, use_ml_regime=False, dispatch_orders=False)

    save_and_export(ml_ledger, base_ledger)
    print(f"[Done] Completed in {time.time() - t0:.1f}s.")
