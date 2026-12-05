/* KineSim language support (English / 繁體中文), shared by the app pages and the 3D viewer.

   English is the default; the choice is kept in the browser (localStorage "kinesim_lang").
   The analysis writes its texts in Chinese (they are also used as keys); KS.tr() turns them into English for
   display: first the patterns with numbers / part names in them, then fixed phrases (longest first), then
   punctuation.  Part names from the CAD file are left as they are.  KS.ui() is an exact-match table for the
   fixed texts of the pages. */
(function () {
  var KEY = "kinesim_lang";
  var lang = "en";
  try { lang = localStorage.getItem(KEY) || "en"; } catch (e) {}
  if (window.KS_LANG === "en" || window.KS_LANG === "zh") lang = window.KS_LANG;   // saved by the app (survives restarts)
  var KS = { lang: lang, en: lang === "en" };
  // remember the choice: in the browser, and in the app's settings file (the desktop window gets a new
  // address every start, so the browser's storage alone is forgotten); a shared preview has no app: ignored
  KS.set = function (l) {
    try { localStorage.setItem(KEY, l); } catch (e) {}
    KS.lang = l; KS.en = l === "en";
    try { return fetch("/settings", {method: "POST", body: JSON.stringify({lang: l}), keepalive: true}).catch(function () {}); }
    catch (e) { return Promise.resolve(); }
  };
  KS.toggle = function () {
    var p = KS.set(KS.en ? "zh" : "en"), go = function () { location.reload(); };
    if (p && p.then) { p.then(go, go); setTimeout(go, 800); } else go();
  };
  KS.L = function (zh, en) { return KS.en ? en : zh; };

  var N = "([-+]?\\d+(?:\\.\\d+)?)";
  // [pattern, replacement]: applied in this order
  var RX = [
    ["螺桿螺帽 lead screw（導程 " + N + " mm）", "Lead screw (lead $1 mm)"],
    ["由 (.+?) 帶動（", "Driven by $1 ("],
    ["與周邊零件干涉；可動範圍 " + N + "(°| mm)", "Interferes with surrounding parts; free range $1$2"],
    ["；同設計另一台畫在 " + N + " mm 位置，推得行程 " + N + " ～ " + N + " mm",
      "; an identical unit is drawn at $1 mm, which gives a stroke of $2 to $3 mm"],
    ["；CAD 畫在行程端點，可往正向移動 " + N + " mm", "; drawn at the end of its stroke in CAD, it can move $1 mm in the + direction"],
    ["；CAD 畫在行程端點，可往反向移動 " + N + " mm", "; drawn at the end of its stroke in CAD, it can move $1 mm in the − direction"],
    ["；行程 " + N + " mm 定位於 " + N + " ～ " + N + " mm", "; stroke of $1 mm placed at $2 to $3 mm"],
    ["CAD 畫了 0～" + N + " mm 兩個姿態，但在 " + N + " mm 就發生干涉", "CAD shows two poses 0 to $1 mm, but it interferes already at $2 mm"],
    ["；工件 (.+?)：", "; workpiece $1: "],
    ["，" + N + "(mm|°) 處拾起", ", picks it up at $1 $2"],
    ["，" + N + "(mm|°) 處放到 (.+?) 上", ", puts it down on $3 at $1 $2"],
    ["；被帶動的工件碰到 ", "; the carried workpiece hits "],
    ["使用者指定不算障礙物：零件 (\\d+) 個、零件組合 (\\d+) 組", "Obstacles you set to ignore: $1 parts, $2 part pairs"],
    ["平行運算：(\\d+) 個核心（電腦共 (\\d+) 個執行緒，可用記憶體 " + N + " GB，每個核心約需 0.9 GB；關閉其他程式可多開幾個）",
      "Parallel: $1 workers ($2 threads on this computer, $3 GB of free memory, about 0.9 GB per worker; close other programs to allow more)"],
    ["掃描可動部件 (\\d+)/(\\d+)（(\\d+) 核心並行）", "Sweeping moving parts $1/$2 ($3 workers in parallel)"],
    ["掃描可動部件 (\\d+)/(\\d+)（機構 (\\d+)，", "Sweeping moving parts $1/$2 (mechanism $3, "],
    ["網格化零件 (\\d+)/(\\d+)（(\\d+) 核心並行）", "Meshing parts $1/$2 ($3 workers in parallel)"],
    ["網格化零件 (\\d+)/(\\d+)：", "Meshing parts $1/$2: "],
    ["檢查零件接觸 (\\d+)/(\\d+)（(\\d+) 核心並行）", "Checking part contacts $1/$2 ($3 workers in parallel)"],
    ["檢查零件接觸 (\\d+)/(\\d+)", "Checking part contacts $1/$2"],
    ["傳動（鏈條／皮帶／齒輪）：(\\d+) 組，帶動 (\\d+) 個轉動件", "Transmissions (chain / belt / gear): $1, driving $2 rotating parts"],
    ["驅動源 (\\d+) 個；(\\d+) 個可動自由度中 (\\d+) 個有動力，(\\d+) 個無動力（被動）",
      "$1 drives; of $2 movable degrees of freedom, $3 are powered and $4 unpowered (passive)"],
    ["與先前的 (.+?) 有 (\\d+)% 零件相同：沒變的部分直接沿用結果", "$2% of the parts are the same as in $1: unchanged parts reuse those results"],
    ["找到同一個檔案先前的結果（(.+?)），沿用網格、接觸、機構與掃描", "Found earlier results of the same file ($1): reusing meshes, contacts, mechanisms and sweeps"],
    ["找到同一個檔案先前的結果（(.+?)），沿用網格與接觸", "Found earlier results of the same file ($1): reusing meshes and contacts"],
    ["沿用先前相同機構的掃描結果：", "Reused sweep results of identical mechanisms: "],
    ["機構: (\\d+) 群組, (\\d+) 關節, 自由度 ", "Mechanism: $1 groups, $2 joints, DOF "]
  ];
  // fixed phrases (sorted longest first below)
  var PH = {
    "氣壓缸 cylinder stroke": "Cylinder stroke",
    "滑動副 prismatic": "Prismatic joint", "旋轉副 revolute": "Revolute joint", "圓柱副 cylindrical": "Cylindrical joint",
    "平面副 planar": "Planar joint", "球面副 spherical": "Spherical joint", "螺旋副 helical": "Helical joint", "固定 fixed": "Fixed",
    "樞轉銷 pivot": "Pivot pin", "內建樞軸 built-in pivot": "Built-in pivot", "螺絲樞轉 screw pivot": "Screw pivot",
    "推定銷軸 inferred pin": "Inferred pin", "軸承 bearing": "Bearing",
    "圓柱副（迴路內：推定致動器／導桿）": "Cylindrical joint (in a loop: assumed actuator / guide rod)",
    "旋轉副（多姿態推斷）": "Revolute joint (inferred from two poses)",
    "固定（縮減機構）": "Fixed (reduced mechanism)",
    "旋轉副": "Revolute joint", "滑動副": "Prismatic joint", "圓柱副": "Cylindrical joint",
    "（導桿型，CAD 畫在行程端點）": " (guided type, drawn at the end of its stroke)",
    "（端面為行程端點）": " (end faces are the travel ends)",
    "（無名稱線索，待確認）": " (no name clue, to be confirmed)",
    "（導軌）": " (guide rail)", "（多姿態推斷）": " (inferred from two poses)", "（整支滾筒）": " (whole roller)",
    "（使用者指定可動）": " (set as moving by you)",
    "（兩個 CAD 姿態推得）": " (from two CAD poses)", "（型號行程）": " (stroke from the model number)",
    "（兩側都受限）": " (limited on both sides)",
    "（CAD 的完成姿態本身也重疊，屬設計干涉）": " (the end pose in CAD already overlaps: a design interference)",
    "全範圍無干涉": "No interference over the full range",
    "行程內無干涉": "No interference within the stroke",
    "碰到工件（可能是作業位置／放料）": "Touches the workpiece (probably a working or unloading position)",
    "同機構內零件相碰（機械極限）": "Parts of the same mechanism touch (mechanical limit)",
    "自由度 0（剛性連接）": "0 degrees of freedom (rigid connection)",
    "全部為迴轉對稱零件，旋轉不改變幾何": "All parts are rotationally symmetric: turning does not change the geometry",
    "整支滾筒是單一零件（內含軸承），視為繞自身軸線旋轉；外形對稱，旋轉不會碰到其他零件":
      "The whole roller is one part (with bearings inside), taken to turn about its own axis; it is symmetric, so turning never hits other parts",
    "記憶體不足，未能評估": "Not assessed: out of memory",
    "正向推動": "pushes it in the + direction", "反向推動": "pushes it in the − direction",
    "正向承載": "carries it in the + direction", "反向承載": "carries it in the − direction",
    "正向": "+ direction", "反向": "− direction",
    "馬達→螺桿": "motor → lead screw", "馬達→皮帶": "motor → belt", "馬達→鏈條": "motor → chain", "馬達→齒輪": "motor → gear",
    "馬達→傳動機構": "motor → transmission", "馬達→": "motor → ",
    "馬達直接驅動": "direct motor drive", "本身就是驅動軸": "it is the driving axis itself",
    "氣缸／致動器": "cylinder / actuator", "風扇馬達": "fan motor", "螺桿（推定）": "lead screw (assumed)",
    "螺桿（未見馬達，推定由馬達驅動）": "lead screw (no motor found; assumed motor-driven)",
    "有把手／手輪，屬手動": "Has a handle or handwheel: operated by hand",
    "可動，但驅動源（馬達、氣缸、鏈條／皮帶）不經過它：沒有外力時不會動":
      "Can move, but no drive (motor, cylinder, chain or belt) reaches it: it does not move without an outside force",
    "整個檔案找不到馬達／氣缸等驅動源（零件名稱不足），無法判斷是否有動力":
      "No motor or cylinder found in the whole file (the part names say too little): cannot tell whether it is powered",
    "這組機構沒有任何驅動源（馬達、氣缸、鏈條／皮帶傳動都沒有連到它）：幾何上可動，但不會自己動":
      "No drive reaches this mechanism (no motor, cylinder, chain or belt): it can move geometrically but does not move by itself",
    "名稱標示為動力滾筒": "Named as a powered roller",
    "無動力滾筒：沒有鏈輪／皮帶輪連到馬達，只會被工件帶著轉":
      "Unpowered roller: no sprocket or pulley connects it to a motor; it only turns with the workpiece",
    "干涉": "External Collision", "碰到工件": "Workpiece Contact", "機構極限": "Internal Stop", "無干涉": "Clear",
    "剛性": "Rigid", "評估失敗": "Assessment failed", "運動評估": "Motion assessment", "固定件／滾筒": "Fixed parts / rollers",
    "依接觸面推斷軸承、銷軸、氣壓缸、滑軌…": "Inferring bearings, pins, cylinders and slides from the contact faces…",
    "拆分成獨立機構、計算自由度": "Splitting into separate mechanisms, computing degrees of freedom",
    "比對同一組件的不同姿態（推斷氣缸行程）": "Matching poses of the same assembly (inferring cylinder strokes)",
    "碰撞計算：": "Collision checks: ", "未知原因": "unknown reason",
    "（與先前結果相同，沿用）": " (same as before, reused)",
    "：沒有碰到其他零件，無法固定": ": touches no other part, cannot be fixed",
    "：找不到可轉動或滑動的圓孔／軸配合，還是無法判斷它怎麼動":
      ": no round hole or shaft fit to turn or slide on was found, so how it moves is still unknown",
    "解析 STEP 檔（大檔案可能需要幾分鐘）": "Parsing the STEP file (large files can take a few minutes)",
    "比對先前結果略過：": "Comparison with earlier results skipped: ",
    "沿用上次同一檔案的機構辨識與掃描結果（只重算工作循環與預覽）":
      "Reusing the mechanisms and sweeps of the last run of this file (only the work cycle and preview are recomputed)",
    "模擬工作循環（夾緊→抬起→放下→張開，剛體動力學）": "Simulating the work cycle (clamp → lift → lower → open, rigid-body dynamics)",
    "動力學失敗，改用準靜態重力：": "Dynamics failed, using quasi-static gravity instead: ",
    "工作循環模擬略過：": "Work-cycle simulation skipped: ", "整理 3D 模型與動畫": "Preparing the 3D model and animation",
    "單檔 layout 略過：": "Single-file layout skipped: ", "單檔 layout：": "Single-file layout: ",
    "沒有安裝 CuPy（": "CuPy is not installed (", "找不到 CUDA 顯示卡": "no CUDA GPU found",
    "GPU 自我測試結果與 CPU 不一致": "the GPU self-test disagrees with the CPU", "此後端不支援": "not supported by this backend",
    "自我測試結果與 CPU 不一致": "the self-test disagrees with the CPU", "（粗篩＋精確比對）": " (broad + exact phase)",
    "（僅精確比對；粗篩停用：": " (exact phase only; broad phase off: ", "CUDA 初始化失敗（": "CUDA initialization failed (",
    "上次程式關閉時中斷，請重新拖入檔案": "interrupted when the app last closed; please drop the file in again",
    "這個檔案還在分析中，完成後才能操作": "This file is still being analysed; try again when it is done",
    "讀取 STEP、網格化": "Import CAD & Build Mesh", "接觸偵測": "Detect Part Contacts", "辨識機構": "Identify Mechanisms",
    "掃描所有可動部件": "Sweep Full Motion Range", "產生預覽": "Generate 3D Preview", "排隊中": "Queued",
    "失敗：": "Failed: ", "   固定端:": "   ground:", "   動件:": "   moving:",
    "可動範圍": "free range", "無名稱線索": "no name clue", "待確認": "to be confirmed"
  };
  var keys = Object.keys(PH).sort(function (a, b) { return b.length - a.length; });
  var rx = RX.map(function (r) { return [new RegExp(r[0], "g"), r[1]]; });
  var PUNCT = [["；", "; "], ["（", " ("], ["）", ")"], ["、", ", "], ["：", ": "], ["，", ", "], ["～", " – "], ["。", ". "]];
  var HAN = /[一-鿿]/;

  KS.tr = function (s) {
    if (!KS.en || s == null) return s;
    s = String(s);
    if (!HAN.test(s)) return s;
    for (var i = 0; i < rx.length; i++) s = s.replace(rx[i][0], rx[i][1]);
    for (var k = 0; k < keys.length; k++) if (s.indexOf(keys[k]) >= 0) s = s.split(keys[k]).join(PH[keys[k]]);
    for (var p = 0; p < PUNCT.length; p++) s = s.split(PUNCT[p][0]).join(PUNCT[p][1]);
    return s.replace(/ {2,}/g, " ").replace(/^ /, "");
  };
  // the stage names the analysis writes, shown under their current (clearer) Chinese names
  var STAGE_ZH = {"讀取 STEP、網格化": "讀取 3D 模型與網格", "接觸偵測": "偵測零件接觸關係", "辨識機構": "辨識可動機構",
    "掃描所有可動部件": "掃描完整運動行程", "產生預覽": "產生 3D 檢視畫面"};
  KS.stage = function (s) {
    s = String(s || "");
    if (!KS.en) return STAGE_ZH[s] || s;
    if (s === "完成") return "Done";
    if (s === "失敗") return "Failed";
    return KS.tr(s);
  };

  // exact texts of the pages (trimmed text nodes, title / placeholder attributes)
  var UI = {};
  KS.addUI = function (o) { for (var k in o) UI[k] = o[k]; };
  KS.ui = function (s) { return KS.en && UI[s] != null ? UI[s] : s; };
  KS.translateDom = function (root) {
    if (!KS.en) return;
    var w = document.createTreeWalker(root || document.body, NodeFilter.SHOW_TEXT, null), n, list = [];
    while ((n = w.nextNode())) list.push(n);
    list.forEach(function (t) {
      var raw = t.nodeValue, s = raw.trim();
      if (s && UI[s] != null) t.nodeValue = raw.replace(s, UI[s]);
    });
    (root || document).querySelectorAll("[title],[placeholder]").forEach(function (e) {
      ["title", "placeholder"].forEach(function (a) {
        var v = e.getAttribute(a);
        if (v && UI[v] != null) e.setAttribute(a, UI[v]);
      });
    });
    document.documentElement.lang = "en";
  };
  // the version, small in the bottom-right corner (only inside the app, which tells the page)
  if (window.KS_VER) {
    var addVer = function () {
      if (document.getElementById("ks-ver")) return;
      var d = document.createElement("div");
      d.id = "ks-ver"; d.textContent = "KineSim v" + window.KS_VER;
      d.title = "GitHub release v" + window.KS_VER;
      d.style.cssText = "position:fixed;right:8px;bottom:4px;font:11px/1.4 -apple-system,'Segoe UI',sans-serif;color:#9ca3af;" +
        "z-index:60;pointer-events:none;user-select:none;background:rgba(255,255,255,.85);padding:0 6px;border-radius:4px";
      document.body.appendChild(d);
    };
    if (document.body) addVer(); else document.addEventListener("DOMContentLoaded", addVer);
  }
  window.KS = KS;
})();
