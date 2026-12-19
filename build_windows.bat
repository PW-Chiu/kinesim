@echo off
chcp 65001 >nul
setlocal EnableExtensions
title KineSim 打包
cd /d "%~dp0"
REM ======================================================================
REM  產生可攜版 dist\KineSim\ ：
REM    KineSim.exe      雙擊啟動（小型啟動器）
REM    python\          官方 Python 3.12 可攜版（NuGet 套件，免安裝）＋所有套件
REM    app\             KineSim 程式
REM  不使用 PyInstaller 凍結整個程式，CuPy (GPU) 因此可以正常運作。
REM  需要網路（下載 Python 與套件），NVIDIA 電腦約 1.2 GB，其他約 400 MB。
REM ======================================================================
set PYVER=3.12.10
set OUT=dist\KineSim
set PY=%OUT%\python\python.exe

echo [1/5] 下載官方可攜版 Python %PYVER% ...
if exist "%OUT%\python\python.exe" goto havepy
if not exist build mkdir build
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://www.nuget.org/api/v2/package/python/%PYVER%' -OutFile 'build\python.zip'" || goto :err
powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Force 'build\python.zip' 'build\pynuget'" || goto :err
if not exist "%OUT%" mkdir "%OUT%"
move "build\pynuget\tools" "%OUT%\python" >nul || goto :err
:havepy
"%PY%" -c "import sys; print('  Python', sys.version.split()[0])" || goto :err

echo [2/5] 安裝 pip 與套件 numpy scipy matplotlib pywebview ...
"%PY%" -m ensurepip --upgrade >nul 2>nul
"%PY%" -m pip install --disable-pip-version-check --no-warn-script-location -U pip >nul
"%PY%" -m pip install --disable-pip-version-check --no-warn-script-location numpy scipy matplotlib pywebview || goto :err

echo [3/5] GPU 套件 ...
where nvidia-smi >nul 2>nul
if errorlevel 1 goto nogpu
echo   偵測到 NVIDIA 顯示卡，安裝 CuPy（約 800 MB）...
"%PY%" -m pip install --disable-pip-version-check --no-warn-script-location "cupy-cuda12x[ctk]"
if errorlevel 1 echo   CuPy 安裝失敗，程式會改用 CPU 多核心（不影響結果）
goto gpudone
:nogpu
echo   沒有 NVIDIA 顯示卡，略過（使用 CPU 多核心）
:gpudone

echo [4/5] 複製程式 ...
if not exist "%OUT%\app" mkdir "%OUT%\app"
robocopy . "%OUT%\app" *.py *.md /XD dist build .venv jobs __pycache__ bench /NFL /NDL /NJH /NJS /NP >nul
robocopy viewer "%OUT%\app\viewer" /E /NFL /NDL /NJH /NJS /NP >nul
REM the Rust core (rust\ks_core): rebuilt when Rust is installed, else the built copy in this folder is used;
REM without it the program runs the same Python code, only slower
where cargo >nul 2>nul
if not errorlevel 1 (
  echo   編譯 Rust 核心 ...
  call rust\ks_core\build.bat
)
if exist ks_core.pyd (copy /Y ks_core.pyd "%OUT%\app\" >nul) else (echo   沒有 ks_core.pyd：使用 Python 版（結果相同，較慢）)
copy /Y "KineSim_debug.bat" "%OUT%\" >nul

echo [5/5] 產生啟動器 KineSim.exe ...
"%PY%" -m pip install --disable-pip-version-check --no-warn-script-location pyinstaller >nul || goto :err
"%PY%" -m PyInstaller --noconfirm --onefile --windowed --name KineSim --distpath "%OUT%" --workpath build\pyi --specpath build launcher.py >nul 2>build\pyinstaller.log || goto :err
"%PY%" -m pip uninstall -y pyinstaller pyinstaller-hooks-contrib >nul 2>nul

"%PY%" -c "import sys; sys.path.insert(0, r'%OUT%\app'); import gpu; print('  碰撞計算裝置:', gpu.enable())"
echo.
echo 完成：%OUT%\KineSim.exe
echo 整個 %OUT% 資料夾可以複製到其他 Windows 電腦（同樣的顯示卡類型）直接使用。
echo 若程式沒有反應，請改用資料夾裡的「KineSim_debug.bat」查看錯誤訊息。
pause
exit /b 0
:err
echo.
echo [錯誤] 打包失敗，請把上面的訊息截圖給我。
pause
exit /b 1
