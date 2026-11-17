"""Smart Book Recommender — Streamlit entry point.

Run with:  streamlit run app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import importlib  # noqa: E402

import streamlit as st  # noqa: E402


def _reload_changed_helpers() -> None:
    """Streamlit reruns page scripts on every change, but not modules imported from src/.
    Reload them when their file changed, so edits show up without restarting the server."""
    changed = False
    for name in ("hybrid_recommender", "open_library", "ui"):  # dependency order: ui imports hybrid_recommender
        mod = sys.modules.get(name)
        if mod is None:
            continue
        mtime = Path(mod.__file__).stat().st_mtime
        if changed or getattr(mod, "_loaded_mtime", mtime) != mtime:
            mod = importlib.reload(mod)
            changed = True
        mod._loaded_mtime = mtime
    if changed:
        st.cache_resource.clear()  # rebuild the recommender from the reloaded class


_reload_changed_helpers()

from ui import inject_css  # noqa: E402

st.set_page_config(
    page_title="Smart Book Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

pages = [
    st.Page("views/home.py", title="Home", icon="🏠", default=True),
    st.Page("views/recommend.py", title="Recommendation System", icon="📚"),
    st.Page("views/book_matrix.py", title="Book Matrix", icon="🔢"),
    st.Page("views/compare_models.py", title="Comparing Models", icon="📊"),
    st.Page("views/about.py", title="About", icon="ℹ️"),
]

st.navigation(pages).run()
