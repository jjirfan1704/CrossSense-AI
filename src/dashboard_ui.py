"""Shared presentation and data loading for the monitoring console."""
from html import escape
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.benchmark import ROOT

SIGNAL = "#204bc1"
LIMIT = "#536F89"
ALARM = "#A64645"
SENSORS = {
    "acc": "Accelerometer", "ct": "Spindle current", "mtc": "MTConnect controller",
    "mtc_power": "Controller power", "mtc_vibration": "Controller vibration",
    "mtc_load": "Controller load", "s0": "Microphone S0", "s1": "Microphone S1",
    "s2": "Microphone S2",
}
DETECTORS = {
    "low_band": "Low-band energy (100–1,000 Hz)", "covariance": "Covariance distance",
    "neighbors": "Nearest-neighbor distance", "isolation": "Isolation Forest",
    "segment_svm": "Segment SVM", "segment_trees": "Segment Extra Trees",
    "extra_trees": "Extra Trees", "random_forest": "Random Forest", "svm": "SVM",
    "validation_fusion": "Validation-weighted fusion", "equal_fusion": "Equal-weight fusion",
    "power_then_s0": "Controller power with microphone fallback",
}


def label(value):
    if "/" in value:
        sensor, detector = value.split("/", 1)
        return f"{label(sensor)} / {label(detector)}"
    return DETECTORS.get(value, SENSORS.get(value, value.replace("_", " ").capitalize()))


def heading(title, description, source):
    st.html(f'<header class="cs-workhead"><div><div class="cs-source">{escape(source)}</div>'
            f'<h1>{escape(title)}</h1></div><p>{escape(description)}</p></header>')


@st.cache_resource
def _model(path, modified):
    return joblib.load(path)


def model_bundle(family):
    path = ROOT / "models" / family / "benchmark.joblib"
    if not path.is_file():
        st.warning("This detector needs a trained model bundle. See the training commands in README.md.")
        st.stop()
    try:
        return _model(path, path.stat().st_mtime_ns)
    except (OSError, ValueError, ImportError, EOFError, AttributeError) as error:
        st.error(f"Could not load the detector. Check that the project dependencies match the saved model. {error}")
        st.stop()


@st.cache_data
def _csv(path, modified):
    return pd.read_csv(path, dtype={"section": str}, float_precision="round_trip")


def csv(path):
    path = Path(path)
    return _csv(path, path.stat().st_mtime_ns)


def family_picker(options, key):
    available = {family: title for family, title in options.items()
                 if (ROOT / "models" / family / "benchmark.joblib").is_file()}
    if not available:
        st.warning("No trained detector bundles were found for this machine.")
        st.stop()
    return st.selectbox("Model family", list(available), format_func=available.__getitem__, key=key)


def result(score, threshold, anomalous, detail=None):
    condition, value, limit = st.columns(3)
    condition.metric("Decision", "Anomaly" if anomalous else "Normal")
    value.metric("Anomaly score", f"{score:.5g}")
    limit.metric("Decision threshold", f"{threshold:.5g}")
    if detail:
        st.caption(detail)


def waveform(samples, rate, unit):
    stride = max(1, int(np.ceil(len(samples) / 3200)))
    frame = pd.DataFrame({"Time (s)": np.arange(0, len(samples), stride) / rate,
                          unit: samples[::stride]})
    st.line_chart(frame, x="Time (s)", y=unit, height=230, alt=f"{unit} over time")


def score_chart(frame, axis="Sample", height=270):
    series = frame.rename(columns={"score": "Anomaly score", "threshold": "Threshold"})
    long = series.reset_index(drop=True).melt(id_vars=axis, value_vars=["Anomaly score", "Threshold"],
                                               var_name="Series", value_name="Score")
    base = alt.Chart(long).mark_line(strokeWidth=2.2).encode(
        x=alt.X(f"{axis}:T" if axis == "Timestamp" else f"{axis}:Q", axis=alt.Axis(tickCount=7)),
        y=alt.Y("Score:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(
            domain=["Anomaly score", "Threshold"], range=[SIGNAL, LIMIT]),
            legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(
            domain=["Anomaly score", "Threshold"], range=[[1, 0], [6, 4]]), legend=None),
        tooltip=[axis, "Series", alt.Tooltip("Score:Q", format=".5g")],
    )
    if "predicted" in series:
        flagged = series.loc[series.predicted.eq(1)]
        marks = alt.Chart(flagged).mark_point(color=ALARM, filled=True, size=19).encode(
            x=f"{axis}:T" if axis == "Timestamp" else f"{axis}:Q",
            y=alt.Y("Anomaly score:Q", title="Score"), tooltip=[axis, alt.Tooltip("Anomaly score:Q", format=".5g")],
        )
        base = base + marks
    st.altair_chart(base.properties(height=height), width="stretch", alt="Anomaly scores and decision threshold")


PERCENT = {"accuracy", "recall", "precision", "f1", "balanced_accuracy", "alarm_rate",
           "late_proxy_detection_rate", "roc_auc", "average_precision", "standardized_pauc_10"}
COLUMN_LABELS = {
    "roc_auc": "ROC AUC", "standardized_pauc_10": "Standardized partial AUC",
    "late_proxy_detection_rate": "Late-life proxy detection", "labeled": "Labeled samples",
    "f1": "F1", "tp": "True positives", "fp": "False positives", "tn": "True negatives",
    "fn": "False negatives",
}


def table(frame, alt_text):
    display = frame.copy()
    if "model" in display:
        display["model"] = display.model.map(label)
    formatters = {
        col: st.column_config.NumberColumn(COLUMN_LABELS.get(col, label(col)), format="percent")
        if col in PERCENT else COLUMN_LABELS.get(col, label(col))
        for col in display
    }
    st.dataframe(display, column_config=formatters, hide_index=True, alt=alt_text)


def evaluation(family, method=None, machine=None, section=None):
    folder = ROOT / "results" / family
    if not (folder / "metrics.csv").is_file() or not (folder / "predictions.csv").is_file():
        st.info("Evaluation results are unavailable for this model family.")
        return

    def filtered(frame):
        for column, selected in (("machine", machine), ("section", section)):
            if selected is not None and column in frame:
                frame = frame[frame[column].eq(selected)]
        return frame

    metrics = filtered(csv(folder / "metrics.csv"))
    scores = filtered(csv(folder / "predictions.csv"))
    if scores.empty:
        st.info("No saved evaluation rows match this configuration.")
        return
    models = list(scores.model.unique())
    chosen = st.selectbox("Evaluation detector", models, index=models.index(method) if method in models else 0,
                          format_func=label, key=f"eval-{family}-{machine}-{section}-{method}")
    selected = scores[scores.model.eq(chosen)].copy()
    curves = folder / "roc.csv"
    if "domain" in selected:
        domain = st.segmented_control("Test domain", ["source", "target"], default="target",
                                      selection_mode="single", format_func=str.title, key=f"domain-{family}")
        selected = selected[selected.domain.eq(domain or "target")]
    else:
        domain = None
    rows = metrics[metrics.model.eq(chosen)]
    if domain and "domain" in rows:
        rows = rows[rows.domain.eq(domain)]
    measures = (["alarm_rate", "late_proxy_detection_rate", "samples"] if family.startswith("bearing")
                else ["accuracy", "recall", "f1", "samples"])
    if not rows.empty:
        available = [col for col in measures if col in rows and pd.notna(rows[col].mean())]
        for tile, col in zip(st.columns(len(available)), available):
            value = rows[col].mean()
            tile.metric(COLUMN_LABELS.get(col, label(col)),
                        f"{value:.1%}" if col in PERCENT else f"{int(rows[col].sum()):,}", border=True)
    with st.container(border=True):
        st.markdown("#### Held-out score trace")
        axis = "Sample"
        if "timestamp" in selected:
            selected["Timestamp"] = pd.to_datetime(selected.timestamp)
            selected = selected.sort_values("Timestamp")
            axis = "Timestamp"
        else:
            selected[axis] = np.arange(1, len(selected) + 1)
        score_chart(selected, axis)
        if family.startswith("bearing"):
            st.caption("Late-life snapshots serve as a proxy for degradation. The dataset has no labeled failure onset.")
        else:
            st.caption("Samples are shown in evaluation-file order.")
    if curves.is_file():
        with st.expander("ROC curve"):
            roc = filtered(csv(curves))
            roc = roc[roc.model.eq(chosen)]
            if domain and "domain" in roc:
                roc = roc[roc.domain.eq(domain)]
            if not roc.empty:
                enc = {"x": alt.X("fpr:Q", title="False-positive rate"),
                       "y": alt.Y("tpr:Q", title="True-positive rate")}
                if "section" in roc and roc.section.nunique() > 1:
                    enc["color"] = alt.Color("section:N", title="Section")
                chart = alt.Chart(roc).mark_line().encode(**enc)
                st.altair_chart(chart.properties(height=250), width="stretch", alt="ROC curve on held-out samples")
    with st.expander("Metrics and comparisons"):
        table(metrics, "Detector performance on saved evaluation data")
        references = {
            "fan": [ROOT / "results/fan_legacy_metrics.csv"],
            "fan_supervised": [folder / "matched_baseline.csv"],
            "fan_segments": [ROOT / "results/fan_supervised/metrics.csv"],
            "bearing_reference": [folder / "persistence_metrics.csv", ROOT / "results/bearing/metrics.csv"],
            "cnc_full": [folder / "matched_metrics.csv", folder / "coverage.csv"],
        }
        for path in references.get(family, []):
            if path.is_file():
                st.markdown(f"**{label(path.parent.name)} / {label(path.stem)}**")
                table(filtered(csv(path)), f"{path.stem} comparison results")
        matrix = ROOT / "graphs" / family / "confusion_matrices.png"
        if matrix.is_file():
            st.image(str(matrix), alt="Confusion matrices for benchmark detectors")
