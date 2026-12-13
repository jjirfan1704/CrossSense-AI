"""Launch the CrossSense AI monitoring application."""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="CrossSense AI", page_icon=":material/monitoring:", layout="wide")
root = Path(__file__).resolve().parent
st.html(root / "assets/interface.css")
routes = [
    ("home", "Home", ""),
    ("fan", "Fan acoustics", "fan"),
    ("bearing", "Bearing vibration", "bearing"),
    ("cnc", "CNC milling", "cnc"),
    ("overview", "Plant overview", "plant"),
]
pages = [
    st.Page(f"app_pages/{file}.py", title=title, url_path=path or None, default=not path)
    for file, title, path in routes
]
page = st.navigation(pages, position="hidden")
links = []
for _, title, path in routes:
    current = ' aria-current="page"' if page.url_path == path else ""
    links.append(f'<a href="./{path}" target="_self"{current}>{title}</a>')
st.html(f'<nav class="cs-nav" aria-label="Main navigation"><a href="./" class="cs-brand" '
        f'target="_self">CrossSense AI</a><div class="cs-links">{"".join(links)}</div></nav>')
page.run()
