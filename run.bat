@echo off
REM ARCTA - Start-Skript für Windows-Kompatibilität
cd /d "%~dp0"

if not exist "venv\" (
    echo >>> Erstelle Virtual Environment...
    python -m venv venv
)

echo >>> Aktiviere Virtual Environment...
call venv\Scripts\activate.bat

if not exist "venv\.requirements_installed" (
    echo >>> Installiere Python-Abhängigkeiten...
    pip install --upgrade pip
    pip install -r requirements.txt
    type nul > venv\.requirements_installed
)

echo >>> Starte ARCTA (Streamlit)...
streamlit run src/main.py --server.port 8501 --server.headless true --server.maxUploadSize 1024