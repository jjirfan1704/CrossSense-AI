"""Plant overview and archived signal replay."""
import pandas as pd
import streamlit as st

from src.dashboard_ui import heading, score_chart
from src.plant_health import build_maintenance_report_md, compute_plant_summary, get_replay_series, send_slack_alert

ASSETS = {
    "fan": ("Fan acoustics", "MIMII DUE", ":material/graphic_eq:", "app_pages/fan.py"),
    "bearing": ("Bearing vibration", "NASA IMS", ":material/vibration:", "app_pages/bearing.py"),
    "cnc": ("CNC milling", "MSM Milling", ":material/manufacturing:", "app_pages/cnc.py"),
}
COLORS = {"Healthy": "green", "Warning": "orange", "Critical": "red", "Unavailable": "gray"}

heading("Plant overview", "Inspect recorded machine signals and review detector alarms.", "ARCHIVED MONITORING")
summary = compute_plant_summary()
observed = [asset for asset in summary if asset["samples"]]
health = sum(asset["health_pct"] for asset in observed) / len(observed) if observed else None
needs_review = sum(asset["status"] in ("Warning", "Critical") for asset in observed)
a, b, c = st.columns(3)
a.metric("Replay health index", f"{health:.1f}%" if health is not None else "—", border=True)
b.metric("Assets flagged for review", f"{needs_review} / {len(observed)}", border=True)
c.metric("Scored records in replay sources", f"{sum(asset['samples'] for asset in observed):,}", border=True)

trend, queue = st.columns([2.2, 1])
with trend.container(border=True):
    left, right = st.columns([1, 1.25])
    left.markdown("#### Signal replay")
    key = right.segmented_control("Replay asset", list(ASSETS), selection_mode="single", default="bearing",
                                  label_visibility="collapsed", format_func=lambda key: ASSETS[key][0],
                                  key="replay_asset") or "bearing"
    frame = get_replay_series(key, limit=700 if key == "bearing" else 120)
    if frame.empty:
        st.info("No archived predictions are available for this asset.")
    else:
        st.caption(frame.attrs.get("source_label", "Saved evaluation records"))
        count = len(frame)
        step = st.slider("Records to display", 1, count, count, key=f"replay_count_{key}") if count > 1 else 1
        segment = frame.iloc[:step]
        score_chart(segment.rename(columns={"step": "Record"}), "Record", height=245)
        st.caption(f"{int(segment.predicted.sum())} of {step} displayed records flagged. Red markers indicate alarms.")

with queue.container(border=True):
    st.markdown("#### Maintenance review")
    for asset in sorted(summary, key=lambda item: item["health_pct"] if item["samples"] else 101):
        if asset["status"] in ("Warning", "Critical"):
            color = COLORS[asset["status"]]
            st.markdown(f"**{ASSETS[asset['key']][0]}** :{color}-badge[{asset['status']}]")
            st.caption(asset["recommendation"])
    if not needs_review:
        st.caption("No warnings or critical states in the available replay records.")
    with st.popover("Reports and Slack", icon=":material/description:", width="stretch"):
        st.caption("Exports summarize saved evaluation records.")
        st.download_button("Download CSV", pd.DataFrame(summary).fillna("").to_csv(index=False),
                           "crosssense_shift_report.csv", mime="text/csv", width="stretch")
        st.download_button("Download Markdown", build_maintenance_report_md(summary),
                           "crosssense_shift_report.md", mime="text/markdown", width="stretch")
        with st.form("slack-alert"):
            channel = st.text_input("Slack channel ID", placeholder="C…")
            token = st.text_input("Bot token", type="password", help="Leave blank to use the configured environment token.")
            if st.form_submit_button("Send replay summary", width="stretch"):
                if not channel.strip():
                    st.error("Enter a destination channel ID.")
                else:
                    try:
                        ok, message = send_slack_alert(summary, token=token or None, channel=channel.strip())
                        (st.success if ok else st.error)(message)
                    except (OSError, ValueError):
                        st.error("Slack could not be reached or returned an invalid response.")

st.subheader("Machine records", anchor=False)
for asset in summary:
    title, source, _, path = ASSETS[asset["key"]]
    st.divider()
    name, state, index, rate = st.columns([1.4, 1, 1, 1])
    name.page_link(path, label=title)
    name.caption(source)
    state.write(asset["status"])
    if asset["samples"]:
        index.markdown(f"**{asset['health_pct']:.1f}%** health index")
        rate.markdown(f"**{asset['recent_alarm_rate']:.1f}%** recent alarms")
    else:
        index.caption("Evaluation data unavailable")
