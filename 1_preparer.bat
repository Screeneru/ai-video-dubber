@echo off
setlocal
cd /d "%~dp0"
title Doublage FR-EN - etape 1 : installation et preparation
chcp 65001 >nul
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
set PYTHONUTF8=1

where uv >nul 2>nul
if errorlevel 1 (
  echo == Installation de uv, le gestionnaire Python ==
  powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; irm https://astral.sh/uv/install.ps1 | iex"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo uv introuvable apres installation>erreur.txt
  echo ERREUR : uv introuvable.
  goto fin
)

if not exist "env\Scripts\python.exe" (
  echo == Creation de l'environnement Python 3.12 ==
  uv venv env --python 3.12
)
if not exist "env\Scripts\python.exe" (
  echo environnement Python non cree>erreur.txt
  echo ERREUR : environnement Python non cree.
  goto fin
)

"env\Scripts\python.exe" lanceur.py preparer

:fin
echo.
echo Termine. Tu peux fermer cette fenetre.
pause >nul
endlocal
