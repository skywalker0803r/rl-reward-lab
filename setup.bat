@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   RL Reward Lab 安裝程式
echo ============================================
echo.

py -3.12 -c "import sys" >nul 2>&1
if %errorlevel% equ 0 goto :havepython
echo 找不到 Python 3.12，嘗試自動安裝 ...
py install 3.12
py -3.12 -c "import sys" >nul 2>&1
if %errorlevel% neq 0 goto :nopython

:havepython
if exist .venv\Scripts\python.exe goto :havevenv
echo [1/5] 建立 Python 3.12 虛擬環境 ...
py -3.12 -m venv .venv || goto :fail
goto :venvready
:havevenv
echo [1/5] 使用現有的 .venv
:venvready
call .venv\Scripts\activate.bat
python -c "import sys; print('使用 Python', sys.version.split()[0])"
python -m pip install --upgrade pip -q

echo [2/5] 安裝套件 ...
pip install -r requirements.txt || goto :fail

echo [3/5] 安裝 PyTorch GPU 版 CUDA 12.8，檔案很大，請耐心等候 ...
pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128 || goto :fail

echo [4/5] 安裝 Box2D，LunarLander 與 CarRacing 需要 ...
pip install box2d || echo [提醒] Box2D 安裝失敗：CartPole 仍可使用，LunarLander / CarRacing 會停用

echo [5/5] 檢查 PyTorch ...
python -c "import torch; print('PyTorch', torch.__version__, '/ GPU 可用:', torch.cuda.is_available())"
if %errorlevel% neq 0 goto :novcredist

if not exist settings.env copy settings.example.env settings.env >nul

echo.
echo ============================================
echo   安裝完成！之後執行 start.bat 就能啟動
echo   若上面顯示 GPU 可用: False，請更新 NVIDIA 顯示卡驅動
echo   CartPole / LunarLander 用 CPU 就能訓練，不受影響
echo ============================================
pause
exit /b 0

:novcredist
echo.
echo [錯誤] PyTorch 載入失敗，通常是缺少 Microsoft Visual C++ 執行環境。
echo.
echo 即將開啟下載: vc_redist.x64.exe
echo 1. 安裝它
echo 2. 重新開機
echo 3. 再執行一次 setup.bat, 不會重新下載, 很快
start "" https://aka.ms/vs/17/release/vc_redist.x64.exe
pause
exit /b 1

:nopython
echo [錯誤] 找不到 Python 3.12
echo.
echo 請在 cmd 執行：py install 3.12
echo 或到 https://www.python.org/downloads/windows/ 下載 Python 3.12 的 Windows installer 64-bit
echo 裝好後再執行一次 setup.bat
echo.
echo 目前電腦上已安裝的 Python 版本：
py list
pause
exit /b 1

:fail
echo.
echo [錯誤] 安裝失敗，請把上面的訊息截圖
pause
exit /b 1
