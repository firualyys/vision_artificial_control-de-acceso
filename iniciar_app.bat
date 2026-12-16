@echo off
title SENTINEL - Servidor
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo Iniciando SENTINEL...
start "" /b streamlit run app.py --server.headless true --server.address localhost --server.port 8501
timeout /t 6 /nobreak >nul
set URL=http://localhost:8501
set BRAVE=%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe
set CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe
set EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe
if exist "%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe" set BRAVE=%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe
if exist "%BRAVE%" start "" "%BRAVE%" --app=%URL% --start-maximized & goto listo
if exist "%CHROME%" start "" "%CHROME%" --app=%URL% --start-maximized & goto listo
if exist "%EDGE%" start "" "%EDGE%" --app=%URL% --start-maximized & goto listo
start "" %URL%
:listo
echo.
echo  SENTINEL esta funcionando en %URL%
echo  No cierres esta ventana mientras uses el sistema.
echo.
pause >nul
