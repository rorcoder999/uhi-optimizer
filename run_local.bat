@echo off
REM ===========================================================================
REM  UHI-Optimizer -- local launcher (Windows)
REM ===========================================================================
REM  Activates an environment, verifies the interpreter can import the stack,
REM  starts uvicorn on 127.0.0.1:8000 and opens the browser.
REM
REM  Environment resolution order:
REM    1. .venv in the repo root        (primary path -- see requirements.txt)
REM    2. conda env named "uhi"         (portability path -- environment.yml)
REM    3. bare "python" on PATH         (last resort, warns)
REM
REM  First-time setup:  setup_local.bat
REM ===========================================================================

setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "HOST=127.0.0.1"
set "PORT=8000"
set "PYTHON="
set "ENVKIND="

echo.
echo ============================================================
echo   UHI-Optimizer -- starting local server
echo ============================================================
echo.

REM --- 1. repo-local venv ----------------------------------------------------
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=%CD%\.venv\Scripts\python.exe"
    set "ENVKIND=venv (.venv)"
    goto :found
)

REM --- 2. conda env ----------------------------------------------------------
where conda >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [info] no .venv found, trying conda env "uhi" ...
    call conda activate uhi >nul 2>&1
    if !ERRORLEVEL! EQU 0 (
        set "PYTHON=python"
        set "ENVKIND=conda (uhi)"
        goto :found
    )
)

REM --- 3. bare python --------------------------------------------------------
where python >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [warn] no project environment found - falling back to system python.
    echo [warn] run setup_local.bat to create an isolated .venv instead.
    set "PYTHON=python"
    set "ENVKIND=system python (UNISOLATED)"
    goto :found
)

echo [FATAL] No Python interpreter found.
echo         Install Python 3.11+ then run setup_local.bat
exit /b 1

:found
echo [ok]   environment: !ENVKIND!
for /f "delims=" %%v in ('"!PYTHON!" --version 2^>^&1') do echo [ok]   interpreter: %%v

REM --- preflight: can we import the stack? -----------------------------------
echo [info] preflight import check ...
"!PYTHON!" -c "import fastapi, uvicorn, yaml, pydantic_settings, rasterio, geopandas" 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [FATAL] The environment is missing dependencies.
    echo         Run:  setup_local.bat
    echo.
    exit /b 1
)
echo [ok]   dependencies present

REM --- config validation before binding a port -------------------------------
REM  Catch a bad config here, where the error is readable, rather than inside
REM  uvicorn's reloader where it is buried in a traceback.
echo [info] validating configuration ...
pushd backend
"!PYTHON!" -c "from app.core.config import load_config; c=load_config(); print('[ok]   region:', c.region.display_name)"
if %ERRORLEVEL% NEQ 0 (
    popd
    echo.
    echo [FATAL] Configuration failed to load. See the error above.
    echo         Check config\config.yaml and config\regions\*.yaml
    echo.
    exit /b 1
)

REM --- launch ----------------------------------------------------------------
echo.
echo [info] starting uvicorn on http://%HOST%:%PORT%
echo [info] API docs:      http://%HOST%:%PORT%/docs
echo [info] health check:  http://%HOST%:%PORT%/health
echo [info] press CTRL+C to stop
echo.

REM Give the server a moment before the browser races it to the port.
start "" /b cmd /c "timeout /t 3 /nobreak >nul && start http://%HOST%:%PORT%/docs"

"!PYTHON!" -m uvicorn app.main:app --host %HOST% --port %PORT% --reload

popd
endlocal
