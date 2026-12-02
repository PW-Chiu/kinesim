@echo off
chcp 65001 >nul
title KineSim 啟動中
cd /d "%~dp0"
echo ==============================================
echo  KineSim 運動評估 - 啟動
echo  （請勿點擊此視窗內部，點了會暫停；若標題出現「選取」，按 Esc 繼續）
echo ==============================================
if not exist "desktop.py" (
  echo [錯誤] 找不到 desktop.py。請先把 zip「解壓縮」到資料夾，再從資料夾裡執行本檔。
  pause & exit /b 1
)
where python >nul 2>nul
if errorlevel 1 (
  echo [錯誤] 找不到 Python。請到 https://www.python.org 安裝 3.10 以上版本，安裝時勾選 Add python.exe to PATH。
  pause & exit /b 1
)
python -c "import sys;assert sys.version_info>=(3,10)" 2>nul
if errorlevel 1 (
  echo [錯誤] Python 版本太舊或是 Microsoft Store 的捷徑，請從 python.org 安裝 3.10 以上版本。
  python --version
  pause & exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] 建立獨立環境 .venv（約 10-30 秒）...
  python -m venv .venv || (echo [錯誤] 建立環境失敗 & pause & exit /b 1)
)
echo [2/3] 檢查／安裝套件（第一次約 1-3 分鐘，需要網路）...
".venv\Scripts\python.exe" -c "import numpy,scipy,matplotlib,webview" 2>nul || (
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check numpy scipy matplotlib pywebview || (echo [錯誤] 套件安裝失敗，請確認網路 & pause & exit /b 1)
)
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  ".venv\Scripts\python.exe" -c "import cupy" 2>nul || (
    echo [GPU] 偵測到 NVIDIA 顯示卡，安裝 GPU 加速套件 CuPy（第一次約 500 MB，需要幾分鐘）...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check "cupy-cuda12x[ctk]" || echo [GPU] 安裝失敗，改用 CPU 多核心計算（不影響結果）
  )
)
echo [3/3] 開啟 KineSim 視窗...
".venv\Scripts\python.exe" desktop.py
if errorlevel 1 (
  echo [錯誤] 程式結束時發生錯誤，請把上面的訊息截圖給我。
  pause
)
