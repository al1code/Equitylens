@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\work\venv\Scripts\python.exe" set "PY=..\work\venv\Scripts\python.exe"
if not exist "%PY%" (
    py -3.14 -m venv .venv
    if errorlevel 1 goto fail
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
)
if defined EQUITYLENS_RUN goto check
if not exist "models\classification_model.joblib" goto missing
if not exist "models\regression_model.joblib" goto missing
if not exist "models\model_metadata.json" goto missing
if not exist "models\baseline_hashes.json" goto missing
if not exist "data\processed\manifest.json" goto restore
if not exist "data\processed\panel.csv.gz" goto restore
if not exist "results\predictions.csv" goto restore
goto check
:restore
"%PY%" restore.py
if errorlevel 1 goto fail
:check
"%PY%" restore.py --check
if errorlevel 1 goto fail
if /i "%~1"=="--check" exit /b 0
"%PY%" -m streamlit run app.py --server.headless false --server.port 8501
if errorlevel 1 goto fail
exit /b 0
:missing
echo Hazir model dosyalari eksik. Otomatik egitim yapilmadi.
echo README.md - Tam yeniden uretim adimlarini izleyin.
:fail
echo Baslatma basarisiz. README.md dosyasindaki kurulum adimlarini kontrol edin.
if /i not "%~1"=="--check" pause
exit /b 1
