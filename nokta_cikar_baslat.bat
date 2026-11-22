@echo off
REM ============================================================================
REM AUTSL nokta cikarma isini BAGIMSIZ bir surec olarak baslatir.
REM
REM Neden boyle bir dosya var: nokta cikarma 14 saat suruyor. Bu is bir terminal
REM oturumuna ya da editore bagli calistirildiginda, oturum kesildiginde is de
REM oluyor (uc kez basimiza geldi). Windows Gorev Zamanlayici uzerinden
REM baslatildiginda is kendi basina calisir; terminal kapansa, oturum dusse,
REM hatta kullanici oturumdan ciksa bile devam eder.
REM
REM --kesintisiz bayragi: is dort kez Ctrl+C ile oldu (gorev sonuc kodu
REM 0xC000013A = STATUS_CONTROL_C_EXIT). Bu bayrak sureci o sinyale bagisik
REM yapar. Durdurmak icin:  schtasks /End /TN TID_nokta_cikar
REM
REM Is KESINTIYE DAYANIKLI: ayni komut tekrar calistirildiginda zaten uretilmis
REM .npy dosyalarini atlar, kaldigi yerden devam eder. Hicbir sey bosa gitmez.
REM
REM Ilerleme takibi:
REM   - gunluk       : nokta_cikar_gunluk.txt
REM   - kalite olcumu: data\processed\{bolum}_kalite.csv  (satir satir yazilir)
REM ============================================================================

cd /d "%~dp0"

echo [%DATE% %TIME%] nokta cikarma basliyor >> nokta_cikar_gunluk.txt

".venv\Scripts\python.exe" "src\nokta_cikar.py" --bolum hepsi --isci 6 --karmasiklik 1 --kesintisiz >> nokta_cikar_gunluk.txt 2>&1

echo [%DATE% %TIME%] nokta cikarma bitti, cikis kodu %ERRORLEVEL% >> nokta_cikar_gunluk.txt
