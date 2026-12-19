"""Start the Streamlit frontend dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit.web.cli as stcli  # noqa: E402

if __name__ == "__main__":
    sys.argv = [
        "streamlit",
        "run",
        str(ROOT / "app" / "streamlit_app.py"),
        "--server.port=8501",
        "--server.address=localhost",
    ]
    sys.exit(stcli.main())