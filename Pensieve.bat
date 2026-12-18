@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERRORE] Ambiente virtuale .venv non trovato in %~dp0
    echo Crea prima il venv con: py -3.13 -m venv .venv
    pause
    exit /b 1
)

rem Ollama serve per la versione AudioPen (stili Pulizia, Nota, Punti chiave): avvialo se non risponde.
curl.exe -s -o nul --max-time 2 http://127.0.0.1:11434/api/version
if errorlevel 1 (
    if exist "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" (
        echo Avvio Ollama...
        start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
    ) else (
        echo [AVVISO] Ollama non trovato: la trascrizione funziona, la riscrittura AudioPen no.
    )
)

echo Avvio server faster-whisper su http://localhost:8000 ...
start "" "http://localhost:8000"
".venv\Scripts\python.exe" app.py %*

if errorlevel 1 (
    echo.
    echo [ERRORE] Il server si e' arrestato con un errore.
    pause
)