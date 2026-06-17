#!/usr/bin/env bash
# ARCTA - Start-Skript für Linux Mint
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d "venv" ]; then
    echo ">>> Erstelle Virtual Environment..."
    python3 -m venv venv
fi

echo ">>> Aktiviere Virtual Environment..."
source venv/bin/activate

if [ ! -f "venv/.requirements_installed" ]; then
    echo ">>> Installiere Python-Abhängigkeiten..."
    pip install --upgrade pip
    pip install -r requirements.txt
    touch venv/.requirements_installed
fi

echo ">>> Starte ARCTA (Streamlit)..."
streamlit run src/main.py --server.port 8501 --server.headless true --server.maxUploadSize 1024