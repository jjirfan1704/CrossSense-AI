"""CNC cutting-interval diagnostics and model evaluation."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import cnc
from src.benchmark import ROOT
from src.cnc_full import predict_features
from src.cnc_prepare import CACHE
from src.dashboard_ui import SIGNAL, csv, evaluation, heading, label, model_bundle, result, table

heading("CNC milling", "Inspect sensor scores over a cutting interval.", "MSM MILLING  /  PROCESS MONITORING")
source, workspace = st.columns([1, 1])
mode = source.segmented_control("CNC data source", ["Archived runs", "Controller CSV"], default="Archived runs",
                            selection_mode="single", key="cnc_mode") or "Archived runs"
view = workspace.segmented_control("CNC workspace view", ["Analyze interval", "Model evaluation"],
                            default="Analyze interval", selection_mode="single",
                            key="cnc_view")
family = "cnc_full" if mode == "Archived runs" else "cnc"
bundle = model_bundle(family)
machine = None
method = None
if family == "cnc_full":
    with st.container():
        machine_col, detector_col = st.columns(2)
        machine = machine_col.selectbox("Machine configuration", list(bundle), key="cnc_machine")
        model = bundle[machine]
        power, mic = "mtc_power/random_forest", "s0/random_forest"
        fallback = machine == "tmf_vf10" and {power, mic} <= set(model["estimators"])
        methods = ["validation_fusion", *model["estimators"]]
        if fallback:
            methods.insert(0, "power_then_s0")
        method = detector_col.selectbox("Detector", methods, format_func=label, key=f"cnc_detector_{machine}")
else:
    model = bundle
    st.caption(f"Controller configuration · {model['machine']}")

if view == "Model evaluation":
    if method == "power_then_s0":
        policy = ROOT / "results/cnc_full/industrial_fallback_metrics.csv"
        if policy.is_file():
            st.markdown("#### Industrial fallback results")
            st.caption("Replayed on saved held-out predictions after the fallback rule was selected.")
            table(csv(policy), "Industrial CNC fallback and fusion comparison")
    evaluation(family, method, machine)
    st.stop()

if family == "cnc_full":
    with st.container():
        if not CACHE.is_file():
            st.info("The archive feature table is missing. Switch to Controller CSV or prepare the full CNC dataset.")
            st.stop()
        frame = csv(CACHE)
        frame = frame[frame.machine.eq(machine) & frame.actual.isin([0, 1])]
        if method == "power_then_s0":
            sensors = ["mtc_power", "s0"]
        elif method == "validation_fusion":
            sensors = list({key.split("/")[0] for key in model["weights"]})
        else:
            sensors = [method.split("/")[0]]
        usable = np.logical_or.reduce([frame[model["schemas"][sensor]].notna().all(axis=1) for sensor in sensors])
        frame = frame[usable]
        if frame.empty:
            st.info("No archived interval has the sensor data required by this detector.")
            st.stop()
        run_col, interval_col = st.columns([1, 2])
        run = run_col.selectbox("Machining run", sorted(frame.run.unique()), key=f"cnc_run_{machine}_{method}")
        intervals = frame[frame.run.eq(run)].sort_values("start")
        index = interval_col.selectbox("Cutting interval", list(intervals.index),
                             format_func=lambda i: f"{intervals.at[i, 'start']:g}–{intervals.at[i, 'end']:g} s",
                             key=f"cnc_interval_{machine}_{method}_{run}")
        row = intervals.loc[index]
    st.subheader("Run timeline", anchor=False)
    timeline = intervals[["start", "end"]].copy().assign(
        Annotation=np.where(intervals.actual.eq(1), "Abnormal cutting", "Stable cutting"),
        Selected=intervals.index == index,
    )
    timeline_chart = alt.Chart(timeline).mark_bar(size=24, cornerRadius=2).encode(
        x=alt.X("start:Q", title="Time into run (s)", scale=alt.Scale(zero=False)),
        x2="end:Q",
        color=alt.Color("Annotation:N", scale=alt.Scale(
            domain=["Stable cutting", "Abnormal cutting"], range=[SIGNAL, "#A64645"]),
            legend=alt.Legend(title="Expert annotation", orient="top")),
        opacity=alt.condition(alt.datum.Selected, alt.value(1.0), alt.value(0.35)),
        tooltip=[alt.Tooltip("start:Q", title="Start (s)"), alt.Tooltip("end:Q", title="End (s)"),
                 "Annotation:N", "Selected:N"],
    )
    selection = alt.Chart(timeline[timeline.Selected]).mark_rule(color="#16283A", strokeDash=[4, 3]).encode(x="start:Q")
    st.altair_chart((timeline_chart + selection).properties(height=55), width="stretch",
                    alt="Annotated cutting intervals in the selected run. The dashed marker identifies the selected interval.")
    st.caption(f"{run} / selected interval {row.start:g} to {row.end:g} s")
    with st.container(border=True):
        st.subheader("Selected interval", anchor=False)
        annotation = "Abnormal cutting" if row.actual == 1 else "Stable cutting"
        st.markdown(f"**Expert annotation:** {annotation}")
        detector = method
        if method == "power_then_s0":
            detector = power if row[model["schemas"]["mtc_power"]].notna().all() else mic
            st.caption(f"Selected sensor · {label(detector)}")
        try:
            value, anomalous, scores = predict_features(row, model, detector)
            result(value, model["thresholds"].get(detector, .5), anomalous,
                   "Archive diagnostic uses models fitted on all eligible runs. Model evaluation uses held-out runs.")
            st.markdown("**Scored sensor channels**")
            data = pd.DataFrame({"Channel": [label(key) for key in scores], "Score": list(scores.values())})
            chart = alt.Chart(data).mark_bar(color=SIGNAL, cornerRadiusEnd=3).encode(
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Channel:N", sort="-x", title=None),
                tooltip=["Channel", alt.Tooltip("Score:Q", format=".3f")],
            )
            st.altair_chart(chart.properties(height=max(85, 29 * len(data))), width="stretch",
                            alt="Anomaly scores for available CNC sensor channels")
        except (ValueError, KeyError, RuntimeError) as error:
            st.error(f"Could not score this interval. {error}")
else:
    with st.container(border=True):
        st.subheader("Controller files and time range", anchor=False)
        source_names = sorted({cnc.source_modality(name) for name in model["schemas"]})
        files = {name: st.file_uploader(f"{label(name)} CSV", type="csv", key=f"cnc_csv_{name}")
                 for name in source_names}
        selected_run = None
        default_start, default_end = 0.0, 1.0
        if not any(file is not None for file in files.values()) and model.get("data_root") is not None:
            runs = sorted((ROOT / model["data_root"]).rglob("label.csv"))
            if runs:
                selected_run = st.selectbox("Local machining run", runs, index=None,
                                            format_func=lambda path: path.parent.name, key="cnc_local_run")
        if selected_run is not None:
            try:
                labels = csv(selected_run)
                labels.columns = labels.columns.str.strip().str.lower()
                choices = list(labels[["start", "end"]].itertuples(index=False, name=None))
                if choices:
                    default_start, default_end = st.selectbox(
                        "Annotated interval", choices, format_func=lambda item: f"{item[0]:g}–{item[1]:g} s",
                        key=f"cut_annotation_{selected_run.parent.name}")
            except (OSError, ValueError, KeyError) as error:
                st.error(f"Could not read the local annotations. {error}")
        start_col, end_col = st.columns(2)
        interval_key = f"{selected_run}-{default_start}-{default_end}"
        start = start_col.number_input("Start (s)", value=float(default_start), key=f"start-{interval_key}")
        end = end_col.number_input("End (s)", value=float(default_end), key=f"end-{interval_key}")
    with st.container(border=True):
        st.subheader("Controller diagnostic", anchor=False)
        if selected_run is None and any(file is None for file in files.values()):
            st.info("Upload each required CSV or select a local run, then enter the cutting interval in seconds.")
        else:
            try:
                sensors = {}
                for name, file in files.items():
                    if selected_run is not None:
                        matches = list(selected_run.parent.glob(f"*_{name}.csv"))
                        if len(matches) != 1:
                            raise ValueError(f"The selected run needs one {name} CSV.")
                        file = matches[0]
                    sensors[name] = cnc.read_sensor(file, name)
                scores, value, anomalous = cnc.predict(sensors, start, end, model)
                result(value, .5, anomalous, "Controller decision uses the weighted blend of the available sensor scores.")
                breakdown = pd.DataFrame({"Sensor": [label(name) for name in scores], "Score": list(scores.values()),
                                          "Fusion weight": [model["weights"][name] for name in scores]})
                st.dataframe(breakdown, hide_index=True, alt="Controller sensor scores and fusion weights")
                with st.expander("Controller traces"):
                    for name, frame in sensors.items():
                        channels = list(dict.fromkeys(
                            column for sensor, columns in model["schemas"].items()
                            if cnc.source_modality(sensor) == name for column in columns))
                        signal = frame.loc[start:end, channels]
                        st.markdown(f"**{label(name)}**")
                        st.line_chart(signal.iloc[::max(1, len(signal) // 3000)], x_label="Time (s)",
                                      height=220, alt=f"{label(name)} signals in the cutting interval")
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                st.error(f"Could not analyze these files. {error}")
