"""Bearing vibration workspace and chronological signal trend."""
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src import bearing, bearing_reference
from src.alarm_policies import bearing_alarm
from src.benchmark import ROOT
from src.dashboard_ui import csv, evaluation, family_picker, heading, label, model_bundle, result, score_chart, waveform


@st.cache_data(max_entries=128, show_spinner=False)
def local_score(path, modified, family, channel, rate):
    extractor = bearing_reference.snapshot if family == "bearing_reference" else bearing.snapshot
    values, _ = extractor(path, channel, rate)
    return values


heading("Bearing vibration", "Inspect an IMS snapshot against the detector threshold.", "NASA IMS / VIBRATION")
view = st.segmented_control("Bearing workspace view", ["Analyze snapshot", "Model evaluation"],
                            default="Analyze snapshot", selection_mode="single", label_visibility="collapsed",
                            key="bearing_view")
settings, acquisition = st.columns([2, 1])
with settings:
    options, detector = st.columns(2)
    with options:
        family = family_picker({"bearing_reference": "Frequency bands and reference channels",
                                "bearing": "Multivariate baseline"}, "bearing_family")
        models = model_bundle(family)
    methods = sorted(models, key=lambda name: (name != "low_band", name))
    method = detector.selectbox("Detector", methods, format_func=label, key=f"bearing_detector_{family}")
    model = models[method]
with acquisition.container(border=True):
    st.markdown(f"**Channel {model['channel']} · {model['rate'] / 1000:g} kHz**")
    st.caption(f"{label(method)} · threshold {model['threshold']:.5g}")

if view == "Model evaluation":
    evaluation(family, method)
    st.stop()

trend_panel = st.container()
with st.expander("Choose a snapshot", expanded=False):
    inputs, history_input = st.columns(2)
    uploaded = inputs.file_uploader("Upload numeric IMS snapshot", key="bearing_snapshot")
    inputs.caption(f"Use a snapshot containing channel {model['channel']} sampled at {model['rate'] / 1000:g} kHz.")
    examples = []
    sample = None
    if uploaded is None:
        run = ROOT / Path(model["run"])
        if not run.is_dir():
            run = ROOT / "dataset/bearing/IMS/2nd_test"
        if run.is_dir():
            for path in sorted(run.iterdir()):
                if path.is_file():
                    try:
                        timestamp = datetime.strptime(path.name, "%Y.%m.%d.%H.%M.%S")
                    except ValueError:
                        continue
                    examples.append((timestamp, path))
        if examples:
            selected = history_input.selectbox("Local IMS snapshot", list(range(len(examples))), index=None,
                                               format_func=lambda i: str(examples[i][0]), key="bearing_sample")
            if selected is not None:
                sample = examples[selected][1]
        else:
            history_input.info("Install the IMS dataset to browse local snapshots.")

source = uploaded if uploaded is not None else sample
if source is None:
    path = ROOT / "results" / family / "predictions.csv"
    if path.is_file():
        past = csv(path)
        past = past[past.model.eq(method)].copy()
        if not past.empty:
            past["Timestamp"] = pd.to_datetime(past.timestamp)
            past = past.sort_values("Timestamp")
            if method == "low_band":
                past["predicted"] = bearing_alarm(past.score, past.threshold, 5, 3)
            trend_panel.subheader("Archived condition trend", anchor=False)
            trend_panel.caption("Saved IMS evaluation snapshots. Red points mark flagged snapshots.")
            with trend_panel:
                score_chart(past, "Timestamp", height=320)
            if method == "low_band":
                trend_panel.caption("The alarm requires at least three threshold crossings in the latest five snapshots.")
    st.stop()

try:
    predict = bearing_reference.predict if family == "bearing_reference" else bearing.predict
    value, anomalous, features, signal = predict(source, model)
    detail = "Single-snapshot decision."
    if sample is not None and selected > 0:
        first = max(0, selected - 39)
        prior = []
        for _, path in examples[first:selected]:
            vector = local_score(path, path.stat().st_mtime_ns, family, model["channel"], model["rate"])
            scorer = bearing_reference.score if family == "bearing_reference" else bearing.score
            prior.append(float(scorer(model, vector[None])[0]))
        scores = [*prior, value]
        threshold = model["threshold"]
        decisions = [score > threshold for score in scores]
        if method == "low_band" and len(scores) >= 5:
            alarms = bearing_alarm(scores, threshold, 5, 3)
            decisions[4:] = alarms[4:]
            anomalous = bool(alarms[-1])
            detail = "Alarm requires at least three threshold crossings in the latest five snapshots."
        st.subheader("Local condition trend", anchor=False)
        trend = pd.DataFrame({"Timestamp": [stamp for stamp, _ in examples[first:selected + 1]],
                              "score": scores, "threshold": threshold, "predicted": decisions})
        score_chart(trend, "Timestamp", height=320)
        st.caption(detail)
    st.subheader("Uploaded snapshot" if uploaded is not None else "Selected local snapshot", anchor=False)
    result(value, model["threshold"], anomalous, detail)
    waveform(signal, model["rate"], "Vibration amplitude")
    with st.expander("Extracted vibration features"):
        frame = pd.Series(features, name="Value").rename_axis("Feature").reset_index()
        st.dataframe(frame, hide_index=True, alt="Vibration features for this snapshot")
except (OSError, ValueError, RuntimeError, KeyError) as error:
    st.error(f"Could not analyze this snapshot. {error}")
