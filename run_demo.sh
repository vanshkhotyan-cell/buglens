#!/usr/bin/env bash
set -euo pipefail
exec python -m streamlit run app/streamlit_app.py --server.port 8501
