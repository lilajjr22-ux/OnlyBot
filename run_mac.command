#!/bin/bash
cd "$(dirname "$0")"
python3 -m pip install --quiet streamlit plotly pandas numpy requests
python3 -m streamlit run dashboard.py --theme.base dark --theme.backgroundColor "#000000" --theme.secondaryBackgroundColor "#0b0b0b" --theme.primaryColor "#00d4aa" --theme.textColor "#e6e6e6"
