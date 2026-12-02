# KineSim 運動評估（Windows 桌面版）

不開瀏覽器：程式本身就是一個視窗（Windows 內建的 WebView2 繪製 3D）。完全在本機計算，不連任何外部服務。

## 方法一：打包成 KineSim.exe（建議）
1. 電腦需要有網路；不需要事先安裝 Python。
2. 雙擊 `build_windows.bat`。它會：
   - 下載官方可攜版 Python 3.12（來自 NuGet，免安裝，放在 dist\KineSim\python）
   - 安裝 numpy、scipy、matplotlib、pywebview；有 NVIDIA 顯示卡時再裝 CuPy（GPU 加速）
   - 產生啟動器 `dist\KineSim\KineSim.exe`
3. 之後雙擊 `dist\KineSim\KineSim.exe` 即可。整個 `dist\KineSim` 資料夾可以複製到別台 Windows 電腦直接用。
4. 程式沒反應時，執行同資料夾的 `KineSim_debug.bat`，會顯示錯誤訊息。

為什麼不用 PyInstaller 把整個程式凍結成單一 exe：CuPy 執行時需要即時編譯 GPU 程式，所需的 DLL 與標頭檔在凍結後常常缺漏（開源社群多次回報，PyInstaller 也沒有 CuPy 的官方 hook）。
因此採用 pynsist / PyApp 同樣的做法：附上一份完整的 Python，KineSim.exe 只是啟動它，CuPy 與一般安裝時完全相同。

## 方法二：直接從原始碼執行
需要已安裝 Python 3.10 以上（python.org，勾選 Add python.exe to PATH），雙擊 `run_windows.bat`。

## 使用
把 .step / .stp 拖進視窗（或點一下選檔）→ 自動分析（有進度條）→ 3D 預覽。
點顏色點會跳出該部件的運動動畫：紅＝干涉、橘＝碰到工件、黃＝機構極限、綠＝無干涉。左下「← 回首頁」回到上傳畫面與分析紀錄。

## 加速
- 多核心：自動依 CPU 核心數與可用記憶體決定（每個工作程序約 1.2 GB，4 核以上至少 2 個）。可用環境變數 KINESIM_WORKERS=6 指定。
- GPU（NVIDIA）：碰撞判斷在 GPU 上算；啟動時先自我檢查，與 CPU 結果不一致就自動改回 CPU。KINESIM_GPU=0 可強制只用 CPU。
  分析紀錄會寫「碰撞計算：GPU …」或「CPU」，以及「平行運算：N 個核心」。

若視窗一片空白：舊版 Windows 10 可能缺 WebView2，請安裝 Microsoft Edge WebView2 Runtime（微軟官網免費）。
