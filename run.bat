@echo off
REM One-click start on Windows: creates a virtual env, installs packages, starts the server.
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment...
    py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt
python -m pip install --upgrade yt-dlp >nul
where deno >nul 2>nul || echo  Note: install Deno for YouTube links:  winget install DenoLand.Deno
echo.
echo  LipCheck is running at http://127.0.0.1:8000
echo.
start "" http://127.0.0.1:8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
