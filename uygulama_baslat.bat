@echo off
REM TID Hastane Iletisim Asistani (Streamlit). Tarayici kendiliginden acilir.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m streamlit run app\streamlit_uygulama.py
