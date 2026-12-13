"""Plant-wide health scoring, predictive maintenance recommendations, report export, and Slack alerts."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.benchmark import ROOT

RECOMMENDATIONS = {
    "fan": {
        "Healthy": "Acoustic profile nominal. Continue standard 16 kHz periodic monitoring.",
        "Warning": "Elevated spectral energy detected in fan audio. Schedule intake/blade inspection and check for imbalance.",
        "Critical": "Review flagged recordings for unusual fan noise, imbalance, or airflow obstruction.",
    },
    "bearing": {
        "Healthy": "Vibration energy within early-life baseline. Maintain normal lubrication schedule.",
        "Warning": "Rising 100-1,000 Hz vibration energy. Plan bearing lubrication check and vibration re-test.",
        "Critical": "Review the sustained vibration alarms and inspect the bearing for signs of wear.",
    },
    "cnc": {
        "Healthy": "Spindle power and acoustic/vibration sensors nominal across cutting intervals.",
        "Warning": "Review flagged cutting intervals for tool wear or changes in coolant and feed.",
        "Critical": "Review recurring cutting alarms and inspect tool condition, spindle load, and feed settings.",
    },
}


ASSETS = {
    "fan": "Industrial Fan (MIMII DUE)",
    "bearing": "Industrial Bearing (NASA IMS)",
    "cnc": "CNC Milling (MSM Archive)",
}
REPLAY_SOURCES = {
    "fan": [
        ("fan_segments/predictions.csv", {"model": "segment_svm", "domain": "target", "section": "00"},
         "MIMII DUE · section 00 · target evaluation order", None),
        ("fan/predictions.csv", {"model": "covariance", "domain": "target", "section": "00"},
         "MIMII DUE · section 00 · target evaluation order", None),
    ],
    "bearing": [
        ("bearing_reference/persistence_predictions.csv", {"model": "low_band"},
         "NASA IMS · channel 1 · chronological snapshots · 3-of-5 alarm", "alarm_3_of_5"),
        ("bearing_reference/predictions.csv", {"model": "low_band"},
         "NASA IMS · low-band energy · chronological snapshots", None),
        ("bearing/predictions.csv", {"model": "covariance"},
         "NASA IMS · covariance · chronological snapshots", None),
    ],
    "cnc": [
        ("cnc_full/industrial_fallback_predictions.csv", {"machine": "tmf_vf10"},
         "MSM Milling · TMF VF10 · intervals grouped by run", None),
        ("cnc_full/predictions.csv", {"machine": "tmf_vf10", "model": "validation_fusion"},
         "MSM Milling · TMF VF10 · intervals grouped by run", None),
        ("cnc/predictions.csv", {"model": "fusion"},
         "MSM Milling · controller benchmark · intervals grouped by run", None),
    ],
}


def _load_replay(machine_key):
    for relative, filters, source_label, alarm in REPLAY_SOURCES[machine_key]:
        path = ROOT / "results" / relative
        if not path.is_file():
            continue
        frame = pd.read_csv(path, dtype={"section": str})
        for column, value in filters.items():
            frame = frame[frame[column].eq(value)]
        if frame.empty:
            continue
        order = [column for column in ("timestamp", "run", "start") if column in frame]
        if order:
            frame = frame.sort_values(order)
        if alarm:
            frame = frame.assign(predicted=frame[alarm].astype(int))
        frame.attrs["source_label"] = source_label
        return frame
    return pd.DataFrame()


def _compute_status(health_pct: float, recent_alarm_rate: float) -> str:
    if health_pct < 60.0 or recent_alarm_rate >= 0.4:
        return "Critical"
    if health_pct < 85.0 or recent_alarm_rate >= 0.15:
        return "Warning"
    return "Healthy"


def compute_plant_summary(window: int = 25) -> list[dict[str, Any]]:
    """Compute normalized 0-100% health, status, and maintenance advice for Fan, Bearing, and CNC."""
    rows: list[dict[str, Any]] = []
    for key, label in ASSETS.items():
        df = _load_replay(key)
        if df.empty:
            rows.append(dict(key=key, machine=label, health_pct=None, status="Unavailable",
                             recent_alarm_rate=None, latest_score=None, threshold=None, samples=0,
                             recommendation="No evaluation records are available.",
                             source="Unavailable"))
            continue

        tail = df.tail(window)
        alarm_rate = float(tail["predicted"].astype(float).mean()) if "predicted" in tail else 0.0
        latest = tail.iloc[-1]
        score = float(latest["score"])
        thresh = float(latest["threshold"])
        margin = max(0.0, score / thresh - 0.8) if thresh > 0 else max(0.0, score - thresh)
        health = float(np.clip(100.0 * (1.0 - 0.55 * alarm_rate - 0.25 * margin), 5.0, 100.0))
        status_label = _compute_status(health, alarm_rate)
        rows.append({
            "key": key,
            "machine": label,
            "health_pct": round(health, 1),
            "status": status_label,
            "recent_alarm_rate": round(alarm_rate * 100.0, 1),
            "latest_score": round(score, 4),
            "threshold": round(thresh, 4),
            "samples": int(len(df)),
            "source": df.attrs["source_label"],
            "recommendation": RECOMMENDATIONS[key][status_label],
        })
    return rows


def get_replay_series(machine_key: str, limit: int = 120) -> pd.DataFrame:
    """Return a slice of the selected archived prediction series."""
    df = _load_replay(machine_key)
    if df.empty:
        return pd.DataFrame(columns=["step", "score", "threshold", "predicted"])
    sub = df.tail(limit).reset_index(drop=True).copy()
    sub["step"] = np.arange(1, len(sub) + 1)
    return sub[["step", "score", "threshold", "predicted"]]


def build_maintenance_report_md(summary: list[dict[str, Any]]) -> str:
    """Generate a Markdown predictive maintenance shift report."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# CrossSense AI — Predictive Maintenance Shift Report",
        f"Generated: {now}",
        "Source: archived evaluation records.",
        "",
        "| Machine | Health | Status | Recent Alarm Rate | Final score | Threshold | Recommended Action |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary:
        if not item["samples"]:
            lines.append(f"| {item['machine']} | · | Unavailable | · | · | · | {item['recommendation']} |")
            continue
        lines.append(
            f"| {item['machine']} | {item['health_pct']}% | {item['status']} | "
            f"{item['recent_alarm_rate']}% | {item['latest_score']} | {item['threshold']} | {item['recommendation']} |"
        )
    return "\n".join(lines) + "\n"


def send_slack_alert(summary: list[dict[str, Any]], *, channel: str, token: str | None = None) -> tuple[bool, str]:
    """Send a formatted plant health & anomaly alert to Slack."""
    bot_token = (token or os.environ.get("SLACK_BOT_TOKEN") or os.environ.get("DSH_SUPERAGENT_SLACK_TOKEN") or "").strip()
    if not bot_token:
        return False, "No Slack bot token provided (set SLACK_BOT_TOKEN or enter it in Reports and Slack)."

    lines = ["*CrossSense AI · Archived maintenance review*"]
    for item in summary:
        health = f"{item['health_pct']}% replay health" if item["samples"] else "Evaluation unavailable"
        lines.append(f"*{item['machine']}* · {item['status']} · {health}")
        lines.append(f"_{item['recommendation']}_")

    resp = requests.post(
        "https://slack.com/api/chat.postMessage",
        headers={"Authorization": f"Bearer {bot_token}", "Content-Type": "application/json; charset=utf-8"},
        json={"channel": channel, "text": "\n".join(lines)},
        timeout=10,
    )
    data = resp.json()
    if not data.get("ok"):
        return False, f"Slack API error: {data.get('error', resp.status_code)}"
    return True, f"Alert posted to Slack channel {channel}."
