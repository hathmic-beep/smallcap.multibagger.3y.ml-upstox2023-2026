from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


def summarize_ledger(path_str: str) -> dict:
    data = json.loads(Path(path_str).read_text(encoding="utf-8"))
    closed = pd.DataFrame(data.get("closed_trades", []))
    nav = pd.DataFrame(data.get("nav_history", []))
    open_book = data.get("open_book", {})

    open_mtm = sum(float(p["last_px"]) * int(p["shares"]) for p in open_book.values())
    open_cost = sum(float(p["total_cost"]) for p in open_book.values())

    wins = closed[closed["NetPnL"] > 0]["NetPnL"] if not closed.empty else pd.Series(dtype=float)
    losses = closed[closed["NetPnL"] <= 0]["NetPnL"] if not closed.empty else pd.Series(dtype=float)
    profit_factor = (wins.sum() / abs(losses.sum())) if (not losses.empty and losses.sum() != 0) else 0.0

    nav_series = nav["NAV"].astype(float) if not nav.empty else pd.Series(dtype=float)
    max_dd = ((nav_series - nav_series.cummax()) / nav_series.cummax()).min() * 100.0 if not nav_series.empty else 0.0

    return {
        "file": path_str,
        "last_run_date": data.get("last_run_date"),
        "final_nav": float(nav_series.iloc[-1]) if not nav_series.empty else 0.0,
        "cash": float(data.get("cash_balance", 0.0)),
        "open_positions": len(open_book),
        "open_mtm": round(open_mtm, 2),
        "open_unrealized_vs_cost": round(open_mtm - open_cost, 2),
        "closed_trades": len(closed),
        "win_rate_pct": round(float((closed["NetPnL"] > 0).mean() * 100.0), 2) if not closed.empty else 0.0,
        "profit_factor": round(float(profit_factor), 2),
        "max_dd_pct": round(float(max_dd), 2),
        "exit_reasons": closed["Reason"].value_counts().to_dict() if not closed.empty else {},
        "turnover": float(data.get("cumulative_turnover", 0.0)),
        "circuit_holds": int(data.get("circuit_holds", 0)),
    }


if __name__ == "__main__":
    print(json.dumps({
        "baseline": summarize_ledger("upstox_baseline_ledger.json"),
        "ml": summarize_ledger("upstox_ml_ledger.json"),
    }, indent=2))
