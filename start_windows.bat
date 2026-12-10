@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo Environnement Python absent.
    echo Lance d'abord : py -3.11 -m venv .venv
    echo Puis : .venv\Scripts\activate.bat ^&^& pip install -r requirements.txt
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
streamlit run app.py
