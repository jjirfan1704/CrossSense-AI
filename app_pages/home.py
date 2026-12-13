"""Machine directory."""
from html import escape

import streamlit as st

from src.benchmark import ROOT
from src.cnc_prepare import CACHE

archive_ready = CACHE.is_file() and (ROOT / "models/cnc_full/benchmark.joblib").is_file()
machines = (
    ("fan", "Fan acoustics", "Listen to a recording and inspect its spectrum.", "10-second mono WAV / 16 kHz"),
    ("bearing", "Bearing vibration", "Trace changes in vibration across snapshots.", "Numeric NASA IMS snapshot"),
    ("cnc", "CNC milling", "Inspect a cutting interval and compare its sensors.",
     "Open archived example / CSV upload also available" if archive_ready else "Controller sensor CSVs"),
)
rows = "".join(
    f'<a class="cs-machine" href="./{path}" target="_self"><strong>{title}</strong>'
    f'<span class="cs-detail">{description}</span><small>{escape(source)}</small>'
    '<span class="cs-arrow" aria-hidden="true">→</span></a>'
    for path, title, description, source in machines
)
st.html(f"""
<div class="cs-directory">
  <div><h1>CrossSense<span>AI</span></h1>
  <p class="cs-intro">Analyze industrial recordings and sensor readings. Choose a machine to see what its detector flagged and the measurements behind the decision.</p></div>
  <section aria-labelledby="select-machine"><h2 id="select-machine" class="cs-list-title">Choose a machine</h2>
  {rows}
  <a class="cs-report" href="./plant" target="_self"><span><strong>Plant overview</strong>
  <small>Archived alarms, replay and shift reports</small></span><span aria-hidden="true">→</span></a></section>
</div>
""")
