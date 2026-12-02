@echo off
chcp 65001 >nul
title KineSim 除錯模式
cd /d "%~dp0app"
echo 以主控台模式啟動 KineSim，錯誤訊息會顯示在這裡。
"%~dp0python\python.exe" desktop.py
echo.
echo 程式已結束。若有錯誤訊息，請截圖回報。
pause
