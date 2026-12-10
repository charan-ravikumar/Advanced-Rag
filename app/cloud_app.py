"""Entry point for a host that runs only one Streamlit script (Streamlit Community Cloud):  streamlit run app/cloud_app.py

It starts the API (``api.main``) as a second process on the loopback address, serving the frozen collection (store.qdrant.serving), and then runs the ordinary page
(``app/streamlit_app.py``), which is a client of that API as everywhere else. See ``docs/deploy_streamlit.md``. Importing this module does nothing."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    import streamlit as st

    from app import bootstrap

    problem = bootstrap.ensure_hosted_api()
    runpy.run_path(str(ROOT / "app" / "streamlit_app.py"), run_name="__main__")
    if problem:
        st.error(f"Starting the answer service failed: {problem}")


if __name__ == "__main__":
    main()
