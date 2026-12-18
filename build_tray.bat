@echo off
setlocal
cd /d "%~dp0"

set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe"
if not exist "%CSC%" (
    echo [ERRORE] csc.exe del .NET Framework 4 non trovato.
    exit /b 1
)

"%CSC%" /nologo /target:winexe /optimize+ /warn:4 /warnaserror+ /platform:anycpu ^
    /reference:System.dll /reference:System.Drawing.dll /reference:System.Windows.Forms.dll ^
    /win32icon:"%~dp0tray\pensieve.ico" /resource:"%~dp0tray\pensieve.ico",pensieve.ico ^
    /out:"%~dp0WhisperTray.exe" "%~dp0tray\WhisperTray.cs"
if errorlevel 1 (
    echo [ERRORE] Compilazione fallita.
    exit /b 1
)
echo Creato %~dp0WhisperTray.exe
exit /b 0
