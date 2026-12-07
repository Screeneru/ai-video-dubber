@echo off
setlocal
cd /d "%~dp0"
title Doublage FR-EN - transcription puis doublage
chcp 65001 >nul
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
set PYTHONUTF8=1

if not exist "env\Scripts\python.exe" (
  echo Lance d'abord 1_preparer.bat
  goto fin
)
"env\Scripts\python.exe" lanceur.py tout

:fin
echo.
echo Termine. Tu peux fermer cette fenetre.
pause >nul
endlocal
