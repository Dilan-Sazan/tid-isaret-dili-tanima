@echo off
REM TID Hastane Iletisim Asistani (Streamlit). Tarayici kendiliginden acilir.
REM Sadece bu bilgisayardan erisilir (kamera goruntusu agda paylasilmasin).
cd /d "%~dp0"
".venv\Scripts\python.exe" -m streamlit run app\streamlit_uygulama.py --server.address localhost
