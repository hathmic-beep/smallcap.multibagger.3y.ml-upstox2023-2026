from __future__ import annotations

import json
import os
import urllib.request


def evaluate_regime_alarm(
    date_str: str,
    breadth_200: float,
    breadth_50: float,
    median_vol_20d: float,
    adtv_chg_20d: float,
    idx_above_200dma: bool,
) -> dict:
    flags: list[str] = []
    if breadth_200 < 0.40:
        flags.append("BREADTH_200_BELOW_40PCT")
    if breadth_50 < 0.30:
        flags.append("BREADTH_50_BELOW_30PCT")
    if median_vol_20d > 0.42:
        flags.append("HIGH_VOL_REGIME")
    if adtv_chg_20d < -0.25:
        flags.append("LIQUIDITY_CONTRACTION")
    if not idx_above_200dma:
        flags.append("INDEX_BELOW_200DMA")

    if len(flags) >= 4 or (breadth_200 < 0.20 and not idx_above_200dma):
        level = "RED"
        action = "ALERT_AND_CUT_IN_TRANCHES"
    elif len(flags) >= 2:
        level = "AMBER"
        action = "FREEZE_NEW_BUYS_TIGHTEN_STOPS"
    else:
        level = "GREEN"
        action = "NORMAL_EXECUTION"

    return {
        "date": date_str,
        "level": level,
        "action": action,
        "flags": flags,
        "breadth_200": round(breadth_200 * 100, 2),
        "breadth_50": round(breadth_50 * 100, 2),
        "median_vol_20d": round(median_vol_20d * 100, 2),
        "adtv_chg_20d_pct": round(adtv_chg_20d * 100, 2),
    }


def dispatch_webhook_alarm(alarm: dict) -> None:
    url = os.getenv("REGIME_ALARM_WEBHOOK_URL", "").strip()
    if not url or alarm.get("level") == "GREEN":
        return
    body = json.dumps({"text": f"[{alarm['level']}] {alarm['date']} -> {alarm['action']} | Flags: {', '.join(alarm['flags'])}"}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10):
        pass
