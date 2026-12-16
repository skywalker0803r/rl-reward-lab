@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe goto :nosetup
.venv\Scripts\python.exe run.py
pause
exit /b 0

:nosetup
echo 尚未安裝，請先執行 setup.bat
pause
exit /b 1
