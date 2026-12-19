# KineSim — 從 STEP 組立自動判斷機構、模擬運動與干涉

[English](README.md) | **繁體中文**

> 開發中（v1.0.0）。這個倉庫同時是我的開發紀錄，每一版的變更寫在 [docs/DEVLOG.zh-TW.md](docs/DEVLOG.zh-TW.md)。

把一個 STEP 組立檔丟進去，KineSim 會自己：

1. 讀 STEP、把每個零件網格化（自己寫的 STEP 解析器與 B-Rep 網格化，不用任何 CAD 核心）
2. 找出零件之間的接觸，依「設計意圖規則」判斷哪些是鎖死、哪些是旋轉副／滑動副／圓柱副
3. 組成機構（含閉迴路、皮帶、螺桿、齒輪等耦合），用螺旋理論算出整體自由度
4. 找出真正有馬達／氣缸帶動的運動（只有被驅動的才會動）
5. 逐一掃描每個驅動的行程，做三角形等級的碰撞判斷，找出干涉、機構極限、碰到工件
6. 在桌面視窗裡用 3D 顯示結果，點一下標記就播放該機構的運動動畫

**完全在本機計算**：不使用商用 CAD 軟體、幾何核心（OpenCASCADE 等）或任何外部 API／雲端服務。
只用 numpy / scipy / matplotlib，加上可選的 CuPy（NVIDIA GPU 加速）與 pywebview（桌面視窗）。
你的模型與資料不會離開電腦。

---

## 安裝

### 系統需求
- Windows 10 / 11（64 位元）。macOS / Linux 可以用「從原始碼執行」跑引擎與命令列，桌面視窗未完整測試。
- 記憶體 8 GB 以上（大型組立建議 16 GB）。
- 選用：NVIDIA 顯示卡（驅動 525 以上）可啟用 GPU 碰撞計算；沒有也能跑，結果相同。
- 若視窗一片空白：安裝 Microsoft Edge WebView2 Runtime（微軟官網免費下載）。
- CPU 要有 FMA 指令（約 2013 年以後的 Intel／AMD）才能用較快的 Rust 核心；沒有時改跑原本的 Python 程式，結果相同，只是較慢。

### 方法一：打包成可攜版 KineSim.exe（建議）
不需要事先安裝 Python，需要網路。

```powershell
git clone https://github.com/PW-Chiu/kinesim.git
cd kinesim
.\build_windows.bat
```

`build_windows.bat` 會：
1. 從 NuGet 下載官方可攜版 Python 3.12（免安裝，放在 `dist\KineSim\python`）
2. 安裝 numpy、scipy、matplotlib、pywebview；偵測到 NVIDIA 顯示卡時再裝 CuPy
3. 複製程式和 Rust 核心 `ks_core.pyd` 到 `dist\KineSim\app`。有安裝 Rust 時會先重新編譯核心（見 [rust/README.md](rust/README.md)），沒有就用儲存庫裡已編譯好的檔案
4. 產生啟動器 `dist\KineSim\KineSim.exe`

完成後雙擊 `dist\KineSim\KineSim.exe`。整個 `dist\KineSim` 資料夾可以複製到別台 Windows 電腦直接使用。
程式沒反應時，執行同資料夾的 `KineSim_debug.bat` 看錯誤訊息。

> 為什麼不用 PyInstaller 把整個程式凍結成單一 exe：CuPy 執行時要即時編譯 GPU 程式，凍結後常缺 DLL 與標頭檔。
> 所以採用「附一份完整 Python + 小啟動器」的做法，CuPy 與一般 pip 安裝時完全相同。

### 方法二：直接從原始碼執行
需要 Python 3.10 以上（python.org 版本，安裝時勾選 *Add python.exe to PATH*）。

```powershell
.\run_windows.bat
```
第一次會建立 `.venv` 並安裝套件。手動安裝：

```bash
python -m venv .venv
.venv\Scripts\activate           # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install "cupy-cuda12x[ctk]"  # 選用：NVIDIA GPU
python desktop.py                # 桌面視窗
```

---

## 使用

### 桌面程式
介面預設英文，右上角的「中文／English」按鈕可切換，選擇會記住。

把 `.step` / `.stp` 組立檔拖到首頁（或按「選擇檔案」）→ 自動檢查（進度頁分 5 個步驟顯示）→ 開啟 3D 檢視。完成的檢查會在首頁顯示成一張卡片，用一個大數字告訴你結果（外部碰撞數，或綠色勾號）。

每個可動機構會得到四種狀態之一：

| 顏色 | 狀態 | 意思 |
|---|---|---|
| 紅 | 外部碰撞 | 撞到機架或其他外部機構，必須修改設計。 |
| 橘 | 接觸工件 | 碰到輸送或夾持的產品（夾爪、推桿屬正常接觸，其餘請確認）。 |
| 黃 | 機構止擋 | 機構內部零件互相頂到而停下（如氣缸到底、撞到擋塊），請確認停止位置。 |
| 綠 | 無碰撞 | 在檢查的行程範圍內完全沒有撞到任何零件。 |

3D 檢視的版面：
- **上方**：四個狀態數字。點一個只看那一類，再點一次全部顯示。
- **左欄**：機構清單，需注意的排最上面，無碰撞的先收合。
- **中間**：3D 模型，右上角有 X／Y／Z 軸。
- **右欄**：選取機構的詳細資料（運動型式、驅動來源、總設計行程、安全無碰撞行程、碰撞對象）。

左右兩欄都可以收起，「⛶ 只看 3D」會一次收起兩欄。

- **先選取、再拖曳**：點一下零件（或清單項目）選取它，只有選取中的零件可以沿運動方向拖曳；在其他地方拖曳都是旋轉視角，不會誤動零件。
- **狀態燈號**：預設只在需注意的項目上顯示圓點，按鈕可切換「需注意／全部／關」。
- **▶ 測試所有驅動機構**：所有有動力的機構同時來回動作。**▶ 模擬工件輸送**：虛擬工件沿輸送線（滾筒、皮帶或鏈條）前進。途中的問題可以跳過，許多問題會附修正建議，可套用後重跑。
- **🎬 製作展示頁**：錄下產線運轉，做成一個給別人看的 HTML 檔。用瀏覽器就能開，不需要網路，並會自動配合慢電腦和慢網路。
- **↻ 重新分析**：用目前版本的程式重新檢查，之前的手動修正會保留。
- 同一個檔案改版後再分析，沒變的零件與機構會沿用上次結果（以零件形狀＋位置的指紋比對）。

### 命令列
```bash
python run_step.py 組立.step work/                                 # 解析 → 網格 → 接觸 → 機構，結果存在 work/
python run_step.py 組立.step work/ --sweep 5:0 --step 3 --range 150  # 掃描第 5 個機構的第 0 個關節
python app.py                                                      # 瀏覽器版，開 http://localhost:8080
```

### 手動修正（overrides.json）
放在工作資料夾，用來補充自動判斷不到的意圖，例如：
```json
{
  "workpiece": ["drum"],
  "not_workpiece": ["roller"],
  "ignore_pairs": [[387, 388]]
}
```
`ignore_pairs` 表示這兩個零件之間的碰撞不算（例如 CAD 畫成互相穿插的密封件）。

### 環境變數
| 變數 | 作用 |
|---|---|
| `KINESIM_WORKERS=6` | 指定平行運算的程序數（預設依 CPU 核心與可用記憶體自動決定） |
| `KINESIM_GPU=0` | 強制只用 CPU |
| `KINESIM_JOBS=路徑` | 分析紀錄存放的資料夾 |
| `KINESIM_NATIVE=0` | 不用 Rust 核心（結果相同，較慢） |
| `KINESIM_THREADS=n` | 每個程序裡 Rust 核心用幾條執行緒 |

---

## 運作原理（簡述）

- **接觸 → 自由度**：每個接觸點 (p, n) 給一條限制 n·(v + ω×p) = 0；整組疊成矩陣做 SVD，零空間就是允許的相對運動
  （旋轉／滑動／圓柱／平面／球面／固定）。這是螺旋理論，不需要訓練資料。
- **設計意圖規則**：螺絲鎖固、軸承配合、氣缸缸筒與活塞桿（依型號辨識亞德客、CKD、Festo 與部分 SMC 的一般／導桿／滑台氣缸；沒有型號時依形狀：活塞桿插在盲孔缸筒裡。行程優先用型號，其次看活塞在缸筒內能走多遠，都沒有就估計並標示）、同軸同徑孔推定銷軸、平放接觸＝螺絲鎖固……
  把幾何上「可以動」但設計上不會動的接觸處理掉（規則清單見 [docs/DEVLOG.zh-TW.md](docs/DEVLOG.zh-TW.md)）。
- **驅動傳遞**：自由度只代表「能動」。從馬達、氣缸出發，沿皮帶、螺桿、齒輪、連桿往下傳，只有被帶動的部件才會動。
- **運動求解**：固定比例的機構用指數積（product of exponentials）封閉解直接算姿態；其他用中點積分＋牛頓漂移修正，
  閉迴路一起解。
- **干涉判斷**：網格加速的三角形對三角形檢查，撞到後二分到約 0.01 mm／0.01°。
  同姿態的零件合併查詢、移動件在自己的座標系查詢靜態件（快取空間索引），可用 GPU 跑精確判斷。
  導軌上滑動、軸上轉動的「設計上本來就貼合」的面不算干涉；具名線軌（MGN12、HGR20…）上嵌著的滑塊密封件也不算。

## 程式結構

| 檔案 | 內容 |
|---|---|
| `step_reader.py` | 自寫 STEP (ISO 10303-21) 解析器、組立樹、座標轉換 |
| `step_mesh.py` | 自寫 B-Rep 網格化：平面／圓柱／圓錐／球／環面／NURBS／拉伸面與旋轉面＋修剪邊界 |
| `layout.py`, `analyze_layout.py` | 接觸偵測、設計意圖規則、剛體群組、關節 |
| `fasteners.py`, `multibody.py`, `workpiece.py` | 螺絲螺帽、一個零件內含多個實體、工件判斷 |
| `mechanism.py` | 關節約束、整體自由度、網格加速碰撞 |
| `belts.py`, `dragchains.py` | 皮帶耦合、拖鏈顯示 |
| `actuation.py` | 驅動傳遞：哪些運動真的有東西帶動 |
| `assess.py` | 整體評估：選驅動、掃描、結果整理 |
| `simulate.py` | 運動掃描與干涉判斷核心 |
| `parallel.py`, `gpu.py` | 多核心、GPU（CuPy）加速 |
| `native.py`、`rust/ks_core/` | Rust 核心：碰撞、平面切割、點到三角形距離、產線流程、接觸力等內層迴圈，結果與 NumPy 版逐位元相同 |
| `fingerprint.py` | 零件指紋：改版時沿用沒變的結果 |
| `cycle.py`, `dynamics.py` | 工作循環、工件剛體動力學（重力、摩擦） |
| `viewer_export.py`, `viewer/index.html` | 3D 預覽資料與網頁檢視器 |
| `lineflow.py` | 產線流程：瓶子依序經過罐裝產線各工位 |
| `showcase.py`、`lod.py`、`viewer/showcase.html` | 展示頁、模型精簡 |
| `app.py`, `desktop.py`, `launcher.py` | 分析流程、桌面視窗、exe 啟動器 |
| `bench/` | 自動出題、自動批改的求解器基準測試 |
| `kinesim.py`, `keyframes.py`, `reuse.py`, `ai_layer.py`, … | 早期原型（STL 輸入、多姿態推論、設計重用、AI 推測層） |

## 測試

```bash
python bench/run_bench.py four_bar,slider_crank,hinge_stop,slider_stop,cylinder_lever,lead_screw,cam_follower,cam_roller,cam_profile,cam_profile_roller,cylinder 3
```
每個案例：程式產生機構 → 寫成真正的 STEP → 完整流程 → 與理論解比對
（四連桿 Freudenstein、曲柄滑塊閉合解、擋塊接觸角、氣缸餘弦定律、螺桿滑台 導程 × 圈數、偏心輪凸輪升程閉合解、任意外形（B-spline）凸輪依精確曲線算出的升程、氣缸的行程範圍與行程來源、是否被當成驅動源）。
隨機變化尺寸、整體旋轉、零件原點、間隙、銷軸畫法、零件名稱有無意義。

Rust 核心另有和 Python 版逐一比對的測試，見 [rust/README.md](rust/README.md)。

目前結果：**360 / 360 通過**，運動誤差 < 1e-8（任意外形凸輪 < 1e-4 mm），干涉極限誤差 ≤ 0.072 mm／°。詳見 [bench/README.zh-TW.md](bench/README.zh-TW.md)。

## 目前限制
- 開發階段，規則仍在調整，結果請當參考並人工確認標示「待確認」的關節。
- 接觸是雙向限制：無法單靠幾何分辨「放在上面」與「被夾住」，需要工件名稱或手動修正。名稱含桶、瓶、罐（bottle、jar、can、vial，土耳其文 şişe）的零件視為工件；有瓶子的產線上，瓶蓋（cap、lid、瓶蓋）也是工件。
- 模型本身畫成懸空（機架與底座之間有間隙、沒有任何接觸）的部分，KineSim 無法判斷它固定在哪裡，會把它當成可動件。
- 凸輪：支援繞銷軸轉動的盤形凸輪，包括偏心輪（圓形）和任意外形（B-spline 側面），從動件可為平底、滾子、刀口。溝槽凸輪、圓柱凸輪，以及外形由許多小面拼成的凸輪還不會辨識。齒輪只處理固定比例。
- 桌面視窗目前只在 Windows 上完整測試。

## 授權
[Apache License 2.0](LICENSE)
