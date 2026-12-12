@echo off
rem ===========================================================================
rem  run-web.bat - start the SHARP live reel (FastAPI backend + web frontend)
rem
rem  Double-click to serve the built frontend; the reel URL is printed below.
rem
rem    run-web.bat                 build if needed, serve on the LAN, print URLs
rem    run-web.bat --dev           Vite hot-reload dev server + backend
rem    run-web.bat --rebuild       force a production frontend rebuild
rem    run-web.bat --local         restrict to this machine (loopback only)
rem    run-web.bat --port 9000     use a different port (default 8080)
rem    run-web.bat --open          also open the reel in the default browser
rem    run-web.bat --help          show this help
rem
rem  Anything else is forwarded unchanged to `python -m webapp.server`, e.g.
rem  --device cpu, --no-warm, --no-watch, --input DIR, --cache DIR, --verbose.
rem ===========================================================================
setlocal EnableExtensions

pushd "%~dp0" >nul

rem Pause before closing only when the batch was launched by double-click.
set "PAUSE_ON_ERROR="
echo %CMDCMDLINE% | find /i "/c" >nul && set "PAUSE_ON_ERROR=1"

set "DEV="
set "REBUILD="
set "LANARG=--lan"
set "OPEN="
set "PORT=8080"
set "PASSTHRU="

:parse_args
if "%~1"=="" goto args_parsed
if /i "%~1"=="--help" goto usage
if /i "%~1"=="-h" goto usage
if /i "%~1"=="--dev" (set "DEV=1" & shift & goto parse_args)
if /i "%~1"=="--rebuild" (set "REBUILD=1" & shift & goto parse_args)
if /i "%~1"=="--local" (set "LANARG=--local" & shift & goto parse_args)
if /i "%~1"=="--lan" (set "LANARG=--lan" & shift & goto parse_args)
if /i "%~1"=="--open" (set "OPEN=--open" & shift & goto parse_args)
if /i "%~1"=="--port" (
  if "%~2"=="" goto missing_port
  set "PORT=%~2"
  shift
  shift
  goto parse_args
)
set "PASSTHRU=%PASSTHRU% %1"
shift
goto parse_args

:missing_port
echo [error] --port needs a value, for example: --port 9000
goto fail

:args_parsed

rem -- Pick an interpreter: use the existing .venv when it already has the web
rem    dependencies, otherwise let uv install them.
set "PY="
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import fastapi, uvicorn, sharp" >nul 2>nul
  if not errorlevel 1 set "PY=.venv\Scripts\python.exe"
)
if not defined PY (
  where uv >nul 2>nul
  if errorlevel 1 goto no_python
  set "PY=uv run python"
)

rem -- Production mode serves web/dist; build it when missing or requested.
if defined DEV goto after_build
if not exist "web\dist\index.html" set "REBUILD=1"
if not defined REBUILD goto after_build
call :build_web
if errorlevel 1 goto build_failed

:after_build
if defined DEV goto dev_mode

echo.
echo [reel] local: http://127.0.0.1:%PORT%
if /i "%LANARG%"=="--lan" echo [reel] LAN:   the reachable network URL is printed below.
if /i "%LANARG%"=="--lan" echo [reel] Note: anyone on your network can view the photos.
echo [reel] Press Ctrl+C to stop the server.
echo.
%PY% -m webapp.server --port %PORT% %LANARG% %OPEN% %PASSTHRU%
if errorlevel 1 (
  echo.
  echo [reel] The server stopped with an error; see the log above.
  if defined PAUSE_ON_ERROR pause
)
goto done

:dev_mode
where npm >nul 2>nul
if errorlevel 1 goto no_node
rem Keep Vite's /api proxy pointed at whatever port the backend uses.
set "SHARP_BACKEND_PORT=%PORT%"
echo.
echo [reel] backend:  http://127.0.0.1:%PORT%
if /i "%LANARG%"=="--lan" echo [reel] LAN:      the reachable URL is printed in the backend window.
echo [reel] frontend: http://localhost:5173  (Vite, hot reload)
echo [reel] The backend runs in a second window; close it to stop the server.
echo.
start "SHARP reel server" cmd /k "%PY% -m webapp.server --port %PORT% %LANARG% %PASSTHRU%"
pushd web
if defined OPEN (
  call npm run dev -- --open
) else (
  call npm run dev
)
popd
goto done

rem -- Frontend build helper: install deps once, then run the production build.
:build_web
where npm >nul 2>nul
if errorlevel 1 goto no_node
if exist "web\node_modules" goto build_web_run
echo [web] Installing frontend dependencies ^(first run only^)...
pushd web
call npm install
if errorlevel 1 (
  popd
  exit /b 1
)
popd
:build_web_run
echo [web] Building frontend into web\dist ...
pushd web
call npm run build
if errorlevel 1 (
  popd
  exit /b 1
)
popd
exit /b 0

:no_python
echo [error] Python was not found: there is no working .venv and no "uv" on PATH.
echo         Install uv from https://docs.astral.sh/uv/ then run: uv sync
goto fail

:no_node
echo [error] Node.js/npm is not on PATH, but it is needed for the web frontend.
echo         Install Node.js 20+ from https://nodejs.org/ and try again.
goto fail

:build_failed
echo [error] The frontend build failed. Fix the errors above, then re-run.
goto fail

:usage
echo.
echo  SHARP live reel launcher
echo.
echo    run-web.bat                build if needed, serve on the LAN, print URLs
echo    run-web.bat --dev          Vite hot-reload dev server + backend
echo    run-web.bat --rebuild      force a production frontend rebuild
echo    run-web.bat --local        restrict to this machine (loopback only)
echo    run-web.bat --port 9000    serve on a different port (default 8080)
echo    run-web.bat --open         also open the reel in the default browser
echo    run-web.bat --no-warm      forward backend options as-is
echo.
popd
endlocal
exit /b 0

:fail
echo.
if defined PAUSE_ON_ERROR pause
popd
endlocal
exit /b 1

:done
popd
endlocal
exit /b 0
