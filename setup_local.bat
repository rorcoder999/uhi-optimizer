@echo off
REM ===========================================================================
REM  UHI-Optimizer -- first-time environment setup (Windows)
REM ===========================================================================
REM  Creates .venv in the repo root and installs requirements.txt.
REM  Safe to re-run: an existing .venv is reused and dependencies upgraded.
REM ===========================================================================

setlocal
cd /d "%~dp0"

echo.
echo ============================================================
echo   UHI-Optimizer -- environment setup
echo ============================================================
echo.

where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [FATAL] python not found on PATH. Install Python 3.11 or newer.
    exit /b 1
)

for /f "delims=" %%v in ('python --version 2^>^&1') do echo [info] found %%v

if not exist ".venv\Scripts\python.exe" (
    echo [info] creating virtual environment in .venv ...
    python -m venv .venv
    if %ERRORLEVEL% NEQ 0 (
        echo [FATAL] failed to create .venv
        exit /b 1
    )
    echo [ok]   .venv created
) else (
    echo [ok]   .venv already exists - reusing
)

set "VPY=%CD%\.venv\Scripts\python.exe"

echo [info] upgrading pip ...
"%VPY%" -m pip install --upgrade pip --quiet

echo [info] installing dependencies (this takes several minutes) ...
"%VPY%" -m pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [FATAL] dependency installation failed. See the error above.
    exit /b 1
)

echo.
echo [info] verifying the geospatial stack imports ...
"%VPY%" -c "import rasterio, geopandas, xgboost, pymoo, shap, esda; print('[ok]   stack imports cleanly')"
if %ERRORLEVEL% NEQ 0 (
    echo [FATAL] the stack installed but does not import. See the error above.
    exit /b 1
)

echo.
echo ============================================================
echo   Setup complete.  Next:  run_local.bat
echo ============================================================
echo.

endlocal
