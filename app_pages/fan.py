"""Fan acoustics workspace."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import fan, fan_segments, fan_supervised
from src.dashboard_ui import csv, evaluation, family_picker, heading, label, model_bundle, waveform
from src.benchmark import ROOT
from src.plant_health import RECOMMENDATIONS

heading("Fan acoustics", "Inspect a fan recording for abnormal spectral patterns.", "MIMII DUE  /  ACOUSTIC MONITORING")
view = st.segmented_control("Fan workspace view", ["Analyze recording", "Model evaluation"],
                            default="Analyze recording", selection_mode="single", label_visibility="collapsed",
                            key="fan_view")
if view == "Model evaluation":
    setup, output = st.container(), st.container()
else:
    setup, output = st.columns([1, 2.25], gap="large")
with setup:
    st.subheader("Recording setup", anchor=False)
    config, section_col, detector = st.container(), st.container(), st.container()
    with config:
        family = family_picker({"fan_segments": "Segment classifiers", "fan_supervised": "Supervised spectrum",
                                "fan": "Normal-only baseline"}, "fan_family")
        models = model_bundle(family)
    section = section_col.selectbox("Recording section", sorted({key[0] for key in models}), key="fan_section")
    methods = sorted((name for sec, name in models if sec == section),
                     key=lambda name: (name not in ("extra_trees", "segment_svm"), name))
    method = detector.selectbox("Detector", methods, format_func=label, key=f"fan_detector_{family}")
    model = models[section, method]

if view == "Model evaluation":
    with output:
        evaluation(family, method, section=section)
    st.stop()

with setup:
    input_col, source_col = st.container(), st.container()
    audio = input_col.file_uploader("Upload fan recording", type="wav", key="fan_wav")
    input_col.caption("10 seconds · mono WAV · 16 kHz")
    domain = "source"
    if audio is not None and family == "fan_supervised":
        domain = source_col.segmented_control("Recording domain", ["source", "target"], default="source",
                                      selection_mode="single", format_func=str.title, key="fan_input_domain") or "source"
    sample = None
    if audio is None:
        try:
            examples = [path for path, sec, _, split, _ in fan.recordings(ROOT / "dataset/fan")
                        if sec == section and split == "test"]
        except (OSError, ValueError) as error:
            source_col.warning(f"Could not index the local fan dataset. {error}")
            examples = []
        prediction_file = ROOT / "results" / family / "predictions.csv"
        if family != "fan" and prediction_file.is_file():
            tested = set(csv(prediction_file).file)
            examples = [path for path in examples if path.name in tested]
        if examples:
            sample = source_col.selectbox("Local development recording", examples, index=None,
                                  format_func=lambda path: path.name, key="fan_sample")
        else:
            source_col.caption("Local samples appear when the fan dataset is installed.")
        if sample is not None:
            domain = sample.name.split("_")[2]

with output:
    st.subheader("Acoustic signal", anchor=False)
    source = audio if audio is not None else sample
    if source is None:
        st.write("Choose a recording to hear the audio and inspect its waveform and spectrum.")
        path = ROOT / "results" / family / "predictions.csv"
        if path.is_file():
            saved = csv(path)
            saved = saved[saved.section.eq(section) & saved.model.eq(method)].copy()
            if not saved.empty:
                st.divider()
                st.markdown("#### Archived scores for this detector")
                saved["Recording label"] = saved.actual.map({0: "Normal", 1: "Anomalous"})
                chart = alt.Chart(saved).mark_tick(opacity=.45, size=22).encode(
                    x=alt.X("score:Q", title="Anomaly score"),
                    y=alt.Y("Recording label:N", title=None),
                    tooltip=["Recording label", "domain", alt.Tooltip("score:Q", format=".4g")])
                st.altair_chart(chart.properties(height=120), width="stretch", alt="Held-out scores grouped by recording label")
                st.caption(f"Held-out recordings / section {section} / threshold {model['threshold']:.4g}")
    else:
        try:
            if family == "fan_supervised":
                value, anomalous, signal, times, spectral = fan_supervised.predict(source, model, domain)
            else:
                predict = fan_segments.predict if family == "fan_segments" else fan.predict
                value, anomalous, signal, times, spectral = predict(source, model)
            st.caption("Uploaded recording" if audio is not None else f"Local development recording / {sample.name}")
            playback, decision = st.columns([2.1, 1], vertical_alignment="center")
            playback.audio(audio.getvalue() if audio is not None else sample.read_bytes(), format="audio/wav")
            decision.markdown("**Decision:** :red[Anomaly]" if anomalous else "**Decision:** Normal")
            decision.caption(f"Score {value:.5g} / threshold {model['threshold']:.5g}")
            waveform(signal, 16000, "Amplitude")
            with st.container(border=True):
                st.subheader("Frequency spectrum", anchor=False)
                stride = max(1, int(np.ceil(spectral.size / 4500)))
                energy = spectral[:, ::stride]
                grid = pd.DataFrame({
                    "Time (s)": np.tile(times[::stride], len(energy)),
                    "Band": np.repeat(np.arange(len(energy)), energy.shape[1]),
                    "Energy": energy.ravel(),
                })
                heatmap = alt.Chart(grid).mark_rect().encode(
                    x=alt.X("Time (s):O", scale=alt.Scale(padding=0),
                            axis=alt.Axis(values=sorted(grid["Time (s)"].unique())[::max(1, energy.shape[1] // 7)],
                                          labelAngle=0, format=".1f")),
                    y=alt.Y("Band:O", title="Frequency band index", sort="descending",
                            axis=alt.Axis(labels=False, ticks=False)),
                    color=alt.Color("Energy:Q", scale=alt.Scale(scheme="viridis")),
                    tooltip=[alt.Tooltip("Time (s):Q", format=".2f"), "Band", "Energy"],
                )
                st.altair_chart(heatmap.properties(height=225), width="stretch", alt="Fan spectrogram by frequency band")
                band = pd.DataFrame({"Band": np.arange(len(spectral)), "Mean energy": spectral.mean(axis=1)})
                st.bar_chart(band, x="Band", y="Mean energy", height=175, alt="Mean fan energy by frequency band")
            st.caption(RECOMMENDATIONS["fan"]["Critical" if anomalous else "Healthy"])
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            st.error(f"Could not analyze this recording. {error}")
