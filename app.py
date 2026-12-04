#!/usr/bin/env python3
"""KineSim local app: upload a STEP file -> automatic motion & interference assessment -> 3D preview.

    python3 app.py            then open http://localhost:8080

Pure Python standard library + numpy/scipy/matplotlib (no CAD software, no web framework).
"""
import http.server
import json
import os
import shutil
import sys
import threading
import time
import traceback
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = getattr(sys, "_MEIPASS", HERE)                         # bundled resources (PyInstaller) or source folder
_base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else HERE
JOBS = os.environ.get("KINESIM_JOBS") or os.path.join(_base, "jobs")
os.makedirs(JOBS, exist_ok=True)

# Shared language switch for the home and progress pages: English by default, the choice is kept in the
# browser (localStorage "kinesim_lang").  Stage names stay Chinese inside status.json (they are keys); the
# pages translate them for display.
I18N = r"""
const LANG_KEY='kinesim_lang';
let LANG=(()=>{try{return localStorage.getItem(LANG_KEY)||'en'}catch(e){return 'en'}})();
const STAGE_EN={"讀取 STEP、網格化":"Reading STEP & meshing","接觸偵測":"Detecting contacts","辨識機構":"Recognizing mechanisms",
 "掃描所有可動部件":"Sweeping all moving parts","產生預覽":"Building preview","完成":"Done","排隊中":"Queued"};
function stageText(s){s=String(s||'');if(LANG!=='en')return s;if(STAGE_EN[s])return STAGE_EN[s];
 if(s.startsWith('失敗'))return 'Failed'+s.slice(2).replace(/^：/,': ').replace('上次程式關閉時中斷，請重新拖入檔案','interrupted when the app last closed; please drop the file in again');return s}
function t(k){return (T[LANG]&&T[LANG][k])||T.zh[k]||k}
function applyLang(){document.documentElement.lang=LANG==='en'?'en':'zh-Hant';
 document.querySelectorAll('[data-t]').forEach(e=>e.textContent=t(e.dataset.t));
 document.querySelectorAll('[data-th]').forEach(e=>e.innerHTML=t(e.dataset.th));
 document.title=t('title');const b=document.getElementById('lang');if(b)b.textContent=LANG==='en'?'中文':'English';
 if(typeof onLang==='function')onLang()}
function toggleLang(){LANG=LANG==='en'?'zh':'en';try{localStorage.setItem(LANG_KEY,LANG)}catch(e){}applyLang()}
"""

LANG_BTN = ('<button id="lang" onclick="toggleLang()" title="Language / 語言" style="position:fixed;top:12px;right:12px;'
            'border:1px solid #d0d5dd;background:#fff;border-radius:8px;padding:5px 12px;cursor:pointer;font-size:13px;'
            'color:#1d2330;box-shadow:0 1px 4px rgba(0,0,0,.08)">中文</button>')

PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>KineSim</title>
<style>body{font-family:-apple-system,"Segoe UI","PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif;background:#f4f5f7;margin:0;color:#1d2330}
.wrap{max-width:760px;margin:40px auto;padding:0 16px}.card{background:#fff;border-radius:14px;box-shadow:0 2px 10px rgba(0,0,0,.07);padding:22px;margin-bottom:16px}
#drop{border:2px dashed #b9c0cc;border-radius:12px;padding:38px;text-align:center;color:#6b7280;cursor:pointer}
#drop.on{border-color:#3b82f6;color:#3b82f6}a{color:#2563eb;text-decoration:none}.job{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #eef0f3;font-size:14px}
.mute{color:#6b7280;font-size:13px}</style></head><body>""" + LANG_BTN + """<div class="wrap">
<div class="card"><h2 style="margin-top:0" data-t="h">Motion assessment</h2><p class="mute" data-t="intro"></p>
<div id="drop"><span data-t="drop"></span><input id="f" type="file" accept=".step,.stp,.STEP,.STP" hidden></div>
<div class="mute" style="margin-top:12px;display:flex;gap:14px;flex-wrap:wrap;align-items:center"><span data-t="dyn"></span>
<label><span data-t="mass"></span> <input id="mass" type="number" value="230" min="1" step="1" style="width:70px"> kg</label>
<label><span data-t="mu"></span> <input id="mu" type="number" value="0.25" min="0" max="1.5" step="0.01" style="width:60px"></label>
<span data-t="hint"></span></div>
<p id="msg" class="mute"></p></div><div class="card"><h3 style="margin-top:0" data-t="jobs">Analyses</h3><div id="jobs" class="mute" data-t="none"></div></div></div>
<script>""" + I18N + """
const T={en:{title:'KineSim - Motion assessment',h:'Motion assessment',
 intro:'Upload a STEP file. KineSim finds every moving part, sweeps its full range of motion and checks for interference, then marks the problems with red dots in a 3D preview. Everything is computed on this computer.',
 drop:'Drop a .step / .stp file here, or click to choose one',dyn:'Dynamics:',mass:'Workpiece mass',mu:'Friction coefficient',
 hint:'(a full 200 L drum is about 230 kg; HDPE drum on steel is about 0.2-0.3)',jobs:'Analyses',none:'(none yet)',
 uploading:'Uploading... ',del:'Delete',sure:'Delete for sure?',cant:'Cannot delete'},
zh:{title:'KineSim 運動評估',h:'運動評估',
 intro:'上傳 STEP 檔，系統會自動辨識所有可動部件、掃描整個運動範圍並檢查干涉，完成後在 3D 預覽中以紅點標出問題位置。全部在本機計算。',
 drop:'把 .step / .stp 檔拖到這裡，或點一下選擇檔案',dyn:'動力學參數：',mass:'工件質量',mu:'摩擦係數',
 hint:'（200 L 滿桶約 230 kg；HDPE 塑膠桶對鋼約 0.2–0.3）',jobs:'分析紀錄',none:'（尚無）',
 uploading:'上傳中… ',del:'刪除',sure:'確定刪除？',cant:'無法刪除'}};
const d=document.getElementById('drop'),f=document.getElementById('f'),msg=document.getElementById('msg');
d.onclick=()=>f.click();d.ondragover=e=>{e.preventDefault();d.classList.add('on')};d.ondragleave=()=>d.classList.remove('on');
d.ondrop=e=>{e.preventDefault();d.classList.remove('on');up(e.dataTransfer.files[0])};f.onchange=()=>up(f.files[0]);
async function up(file){if(!file)return;msg.textContent=t('uploading')+file.name;
 const r=await fetch('/upload',{method:'POST',headers:{'X-Filename':encodeURIComponent(file.name),
   'X-Mass':document.getElementById('mass').value,'X-Mu':document.getElementById('mu').value},body:file});const j=await r.json();location.href='/job/'+j.id+'/';}
let JOBS=[];
function draw(){if(!JOBS.length)return;
 const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
 document.getElementById('jobs').innerHTML=JOBS.map(j=>`<div class="job"><a href="/job/${j.id}/">${esc(j.name)}</a><span>${esc(stageText(j.stage))}　${j.mb||0} MB　<button class="del" data-id="${j.id}" style="border:1px solid #d0d5dd;background:#fff;border-radius:6px;padding:2px 8px;cursor:pointer">${t('del')}</button></span></div>`).join('');
 document.querySelectorAll('.del').forEach(b=>b.onclick=async()=>{
  if(b.dataset.sure!=='1'){b.dataset.sure='1';b.textContent=t('sure');b.style.background='#dc2626';b.style.color='#fff';setTimeout(()=>{b.dataset.sure='';b.textContent=t('del');b.style.background='#fff';b.style.color='';},4000);return;}
  const r=await (await fetch('/job/'+b.dataset.id+'/delete',{method:'POST'})).json();
  if(!r.ok){b.textContent=r.error||t('cant');return;} JOBS=JOBS.filter(x=>x.id!==b.dataset.id);b.closest('.job').remove();});}
const onLang=draw;
async function list(){const r=await fetch('/jobs');JOBS=await r.json();draw()}
applyLang();list();</script></body></html>"""

PROGRESS = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Analyzing...</title><style>body{font-family:"Segoe UI","Microsoft JhengHei","PingFang TC","Noto Sans TC",sans-serif;background:#f4f5f7;margin:0;color:#1d2330}
.c{max-width:720px;margin:48px auto;background:#fff;border-radius:14px;padding:26px 28px;box-shadow:0 2px 10px rgba(0,0,0,.07)}
h3{margin:0 0 4px}.sub{color:#6b7280;font-size:14px;margin-bottom:18px}
.bar{height:14px;background:#e8ebf0;border-radius:7px;overflow:hidden}.fill{height:100%;width:0;background:repeating-linear-gradient(-45deg,#2563eb 0 12px,#3b82f6 12px 24px);background-size:34px 34px;animation:mv 1s linear infinite;transition:width .6s}@keyframes mv{to{background-position:34px 0}}.fill.end{animation:none}@keyframes sp{to{transform:rotate(360deg)}}.spin{display:inline-block;animation:sp 1.6s linear infinite}
.row{display:flex;justify-content:space-between;font-size:14px;margin:8px 0 18px;color:#374151}.pct{font-weight:700;font-size:16px;color:#1d2330}
ol{list-style:none;padding:0;margin:0 0 16px}li{padding:7px 0;font-size:15px;display:flex;gap:10px;align-items:center;color:#9ca3af}
li.done{color:#16a34a}li.cur{color:#1d2330;font-weight:600}.ic{width:20px;text-align:center}
.det{font-size:13px;color:#4b5563;background:#f6f7f9;border-radius:8px;padding:8px 10px;min-height:18px}
details{margin-top:14px}summary{cursor:pointer;color:#6b7280;font-size:13px}pre{white-space:pre-wrap;font-size:12px;color:#374151;max-height:40vh;overflow:auto}
.err{color:#dc2626;font-weight:600}a{color:#2563eb}</style></head><body>""" + LANG_BTN + """<div class="c">
<h3 id="h" data-t="busy">Analyzing...</h3><div class="sub" id="sub"></div>
<div class="bar"><div class="fill" id="fill"></div></div>
<div class="row"><span class="pct" id="pct">0%</span><span id="time"></span></div>
<ol id="steps"></ol><div class="det" id="det"></div>
<details><summary data-t="log">Detailed log</summary><pre id="log"></pre></details>
<p><a href="/" data-t="home">← Home</a><span data-t="bg"></span></p></div><script>""" + I18N + """
const T={en:{title:'Analyzing...',busy:'Analyzing...',log:'Detailed log',home:'← Home',bg:' (the analysis keeps running in the background)',
 done:'Done, opening the preview...',failed:'The analysis failed; please send a screenshot of the detailed log',queued:'Queued',
 el:'Elapsed ',eta:'   about {} left in this stage',min:'{m} min {s} s',sec:'{s} s'},
zh:{title:'分析中…',busy:'分析中…',log:'詳細紀錄',home:'← 回首頁',bg:'（分析會在背景繼續）',
 done:'完成，正在開啟預覽…',failed:'分析失敗，請把詳細紀錄截圖回報',queued:'排隊中',
 el:'已經過 ',eta:'　本階段預估剩餘 {}',min:'{m} 分 {s} 秒',sec:'{s} 秒'}};
const STEPS=["讀取 STEP、網格化","接觸偵測","辨識機構","掃描所有可動部件","產生預覽"];
const fmt=s=>{s=Math.max(0,Math.round(s));const m=Math.floor(s/60),x=s%60;return (m?t('min'):t('sec')).replace('{m}',m).replace('{s}',x)};
let S=null;
function draw(){const s=S;if(!s)return;
 document.getElementById('h').textContent=s.name;document.title=s.name;
 const k=STEPS.indexOf(s.stage),fin=s.stage==='完成',bad=(s.stage||'').startsWith('失敗');
 const pct=Math.min(100,Math.max(0,s.pct||0));const F=document.getElementById('fill');F.style.width=pct+'%';F.classList.toggle('end',fin||bad);
 document.getElementById('pct').textContent=pct.toFixed(0)+'%';
 const el=Date.now()/1000-(s.t0||Date.now()/1000);let tx=t('el')+fmt(el);
 if(s.eta!=null&&s.eta>0)tx+=t('eta').replace('{}',fmt(s.eta));document.getElementById('time').textContent=tx;
 document.getElementById('steps').innerHTML=STEPS.map((n,i)=>{const c=fin||i<k?'done':(i==k?'cur':'');
  return `<li class="${c}"><span class="ic">${c=='done'?'✔':(c=='cur'?'<span class="spin">◐</span>':'○')}</span>${i+1}. ${stageText(n)}</li>`}).join('');
 const det=document.getElementById('det');if(bad){det.innerHTML='<span class="err"></span>';det.firstChild.textContent=stageText(s.stage)}else det.innerHTML=s.detail||'';
 document.getElementById('sub').textContent=fin?t('done'):(bad?t('failed'):(s.stage?stageText(s.stage):t('queued')));
 document.getElementById('log').textContent=(s.log||[]).join('\\n');}
const onLang=draw;
async function poll(){try{S=await (await fetch('status.json?'+Date.now())).json()}catch(e){return setTimeout(poll,1000)}
 draw();const fin=S.stage==='完成',bad=(S.stage||'').startsWith('失敗');
 if(fin){setTimeout(()=>location.href='view/',600);return}if(bad)return;setTimeout(poll,1000)}
applyLang();poll();</script></body></html>"""


def _read_json(p):
    for _ in range(20):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            time.sleep(0.05)
    return {}


def _write_json(p, obj):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    for _ in range(20):                      # Windows: the reader may hold the file for a moment
        try:
            os.replace(tmp, p)
            return
        except OSError:
            time.sleep(0.05)


# overall progress: (stage name, start %, end %)
STAGES = [("讀取 STEP、網格化", 0, 10), ("接觸偵測", 10, 35), ("辨識機構", 35, 38),
          ("掃描所有可動部件", 38, 97), ("產生預覽", 97, 100)]


def run_job(jid):
    wd = os.path.join(JOBS, jid)
    st_path = os.path.join(wd, "status.json")
    st = _read_json(st_path)
    st.update(t0=time.time(), pct=0.0, detail="", eta=None)
    lock = threading.Lock()
    last = [0.0]
    last_detail = [None]

    def save(force=False):
        st["now"] = time.time()
        if force or st["now"] - last[0] > 0.4 or st.get("detail") != last_detail[0]:
            last_detail[0] = st.get("detail")
            last[0] = st["now"]
            _write_json(st_path, st)

    def log(*a):
        with lock:
            st["log"].append(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a))
            st["log"] = st["log"][-300:]
            save(True)

    cur = {"a": 0, "b": 0, "ts": time.time()}

    def stage(name):
        a, b = next((x[1], x[2]) for x in STAGES if x[0] == name) if name in [x[0] for x in STAGES] else (100, 100)
        cur.update(a=a, b=b, ts=time.time())
        st["stage"], st["pct"], st["eta"] = name, float(a), None
        log("▶", name)

    def progress(frac, detail="", done=None, total=None):
        frac = min(1.0, max(0.0, frac))
        st["pct"] = cur["a"] + (cur["b"] - cur["a"]) * frac
        st["detail"] = detail
        if done and total:                         # time-based estimate from finished items
            el = time.time() - cur["ts"]
            st["eta"] = el / done * (total - done) + 20
        elif frac > 0.05:
            el = time.time() - cur["ts"]
            st["eta"] = el / frac * (1 - frac) + 60
        with lock:
            save()

    try:
        import io, contextlib, pickle
        import run_step
        import assess
        import viewer_export
        reused = _reuse_previous(wd, st, log)
        stage("讀取 STEP、網格化")
        progress(0, "解析 STEP 檔（大檔案可能需要幾分鐘）")
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            run_step.stage_parse_mesh(os.path.join(wd, "input.step"), wd, progress=progress)
        for ln in buf.getvalue().splitlines():
            log(ln)
        # a similar file run before (an earlier version of the same line): unchanged parts / machines /
        # stations take their results from there
        try:
            import fingerprint
            ok = lambda o: (o.get("stage") == "完成" and o.get("geometry_ver") == GEOMETRY_VER
                            and o.get("analysis_ver") == ANALYSIS_VER)
            fingerprint.pick_previous(wd, JOBS, log=log if reused != "analysis" else (lambda *a: None), accept=ok)
        except Exception:
            log("比對先前結果略過：" + traceback.format_exc().splitlines()[-1])
        stage("接觸偵測")
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            run_step.stage_contacts(wd, progress=progress)
        for ln in buf.getvalue().splitlines():
            log(ln)
        stage("辨識機構")
        first = [True]

        def prog2(frac, detail="", done=None, total=None):
            if total is not None and first[0]:     # sweeps begin
                first[0] = False
                stage("掃描所有可動部件")
            progress(frac, detail, done, total)
        if reused == "analysis":
            log("沿用上次同一檔案的機構辨識與掃描結果（只重算工作循環與預覽）")
        else:
            recs, mechs, A = assess.assess(wd, log=log, progress=prog2)
            pickle.dump(recs, open(os.path.join(wd, "assessment.pkl"), "wb"))
            import belts as _belts
            import dragchains as _dc
            try:
                _chains = _dc.view_data(__import__("analyze_layout").load(wd)[0], A, log)
            except Exception as e:
                log(f"drag chains skipped: {e}")
                _chains = []
            pickle.dump({"ghosts": A.get("ghosts", []), "relocate": A.get("relocate", {}), "belts": _belts.view_data(A), "chains": _chains},
                        open(os.path.join(wd, "assessment_meta.pkl"), "wb"))
            st["analysis_ver"] = ANALYSIS_VER
            save(True)
        stage("產生預覽")
        progress(0.05, "模擬工作循環（夾緊→抬起→放下→張開，剛體動力學）")
        try:
            import dynamics
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                try:
                    dynamics.build(wd, log=print, prm=st.get("params") or None)
                except Exception:
                    import cycle                       # fall back to the quasi-static gravity model
                    print("動力學失敗，改用準靜態重力：" + traceback.format_exc().splitlines()[-1])
                    cycle.build(wd, log=print)
            for ln in buf.getvalue().splitlines():
                log(ln)
        except Exception:
            log("工作循環模擬略過：" + traceback.format_exc().splitlines()[-1])
        progress(0.4, "整理 3D 模型與動畫")
        view = os.path.join(wd, "view")
        os.makedirs(view, exist_ok=True)
        shutil.copy(os.path.join(RES, "viewer", "index.html"), view)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            viewer_export.export(wd, os.path.join(view, "scene.json"), os.path.join(view, "mesh.bin"))
        for ln in buf.getvalue().splitlines():
            log(ln)
        try:                       # one file to open with a double click or to pass on (no app needed)
            viewer_export.standalone(view, os.path.join(wd, "layout.html"))
            log("單檔 layout：" + os.path.join(wd, "layout.html"))
        except Exception as e:
            log(f"單檔 layout 略過：{e}")
        st["pct"], st["eta"], st["detail"] = 100.0, 0, ""
        stage("完成")
        st["pct"] = 100.0
        save(True)
    except Exception as e:
        log(traceback.format_exc())
        stage("失敗：" + repr(e)[:160])


# results of an earlier job on the same file are reused; bump these when the code that makes them changes
GEOMETRY_VER = "3"          # leaves / meshes / contacts  (3: STEP length unit read, files in m / inch)
ANALYSIS_VER = "41"         # mechanism recognition and sweeps
GEOMETRY_FILES = ("leaves.pkl", "meshes.pkl", "contacts.pkl")
ANALYSIS_FILES = ("assessment.pkl", "assessment_meta.pkl", "assess_prep.pkl")


def _file_hash(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_region(ov, reg):
    """one correction the user made for parts picked in the preview:
    mode free (they move), fix (they do not move), same (one rigid body), wp / notwp (workpiece or not),
    reset (forget earlier corrections for these parts)"""
    ov = dict(ov)
    mode = str(reg.get("mode", ""))
    ids = sorted({int(x) for x in reg.get("ids", []) if str(x).lstrip("-").isdigit()})[:2000]
    names = [str(x) for x in reg.get("names", [])][:2000]
    free = [int(x) for x in ov.get("free_parts", []) if int(x) not in ids]
    fix = [int(x) for x in ov.get("fix_parts", []) if int(x) not in ids]
    same = [[int(x) for x in g if int(x) not in ids] for g in ov.get("same_body", [])]
    same = [g for g in same if len(g) >= 2]
    if mode == "free":
        free += ids
    elif mode == "fix":
        fix += ids
    elif mode == "same" and len(ids) >= 2:
        same.append(ids)
    elif mode in ("wp", "notwp"):
        add, rem = ("workpiece", "not_workpiece") if mode == "wp" else ("not_workpiece", "workpiece")
        ov[add] = sorted(set(ov.get(add, [])) | set(names))
        ov[rem] = [n for n in ov.get(rem, []) if n not in names]
    elif mode == "ignore":                   # never an obstacle in any sweep (a stop to be left out)
        ov["ignore_parts"] = sorted(set(int(x) for x in ov.get("ignore_parts", [])) | set(ids))
    elif mode == "reset":
        ov["workpiece"] = [n for n in ov.get("workpiece", []) if n not in names]
        ov["not_workpiece"] = [n for n in ov.get("not_workpiece", []) if n not in names]
        ov["ignore_parts"] = [int(x) for x in ov.get("ignore_parts", []) if int(x) not in ids]
        ov["ignore_pairs"] = [p for p in ov.get("ignore_pairs", []) if int(p[0]) not in ids and int(p[1]) not in ids]
    ov["free_parts"], ov["fix_parts"], ov["same_body"] = sorted(free), sorted(fix), same
    return ov


def _reuse_previous(wd, st, log):
    """copy what an earlier run on the same STEP file already computed; returns '', 'geometry' or 'analysis'"""
    if os.path.exists(os.path.join(wd, "overrides.json")):
        return ""                                     # re-analysis with the user's corrections: nothing to copy
    try:
        sha = _file_hash(os.path.join(wd, "input.step"))
    except OSError:
        return ""
    st["sha"], st["geometry_ver"] = sha, GEOMETRY_VER
    me = os.path.basename(wd)
    best = ""
    for j in sorted(os.listdir(JOBS), reverse=True):
        if j == me:
            continue
        d = os.path.join(JOBS, j)
        o = _read_json(os.path.join(d, "status.json")) if os.path.exists(os.path.join(d, "status.json")) else {}
        if o.get("sha") != sha or o.get("geometry_ver") != GEOMETRY_VER:
            continue
        if not all(os.path.exists(os.path.join(d, f)) for f in GEOMETRY_FILES):
            continue
        ana = o.get("analysis_ver") == ANALYSIS_VER and all(os.path.exists(os.path.join(d, f)) for f in ANALYSIS_FILES[:2])
        try:
            for f in GEOMETRY_FILES + ("contacts_fp.pkl",) + (ANALYSIS_FILES + ("sweep_keys.pkl",) if ana else ()):
                if os.path.exists(os.path.join(d, f)):
                    shutil.copy2(os.path.join(d, f), os.path.join(wd, f))
        except OSError:
            continue
        best = "analysis" if ana else "geometry"
        if ana:
            st["analysis_ver"] = ANALYSIS_VER
        log(f"找到同一個檔案先前的結果（{j}），沿用" + ("網格、接觸、機構與掃描" if ana else "網格與接觸"))
        break
    return best


def mark_interrupted():
    """jobs left unfinished by a previous run of the program"""
    for j in os.listdir(JOBS):
        p = os.path.join(JOBS, j, "status.json")
        s = _read_json(p) if os.path.exists(p) else None
        if s and s.get("stage") != "完成" and not str(s.get("stage", "")).startswith("失敗"):
            s["stage"] = "失敗：上次程式關閉時中斷，請重新拖入檔案"
            _write_json(p, s)


class H(http.server.SimpleHTTPRequestHandler):
    def send_json(self, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def send_html(self, html):
        b = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            return self.send_html(PAGE)
        if path == "/jobs":
            out = []
            for j in sorted(os.listdir(JOBS), reverse=True):
                try:
                    s = _read_json(os.path.join(JOBS, j, "status.json"))
                    mb = sum(os.path.getsize(os.path.join(r_, f_)) for r_, _, fs in os.walk(os.path.join(JOBS, j)) for f_ in fs) / 2 ** 20
                    out.append({"id": j, "name": s["name"], "stage": s["stage"], "mb": round(mb)})
                except Exception:
                    pass
            return self.send_json(out)
        parts = path.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "job":
            jid = parts[1]
            if ".." in jid or not os.path.isdir(os.path.join(JOBS, jid)):
                return self.send_error(404)
            rest = parts[2:]
            if not rest or rest == [""]:
                return self.send_html(PROGRESS)
            fp = os.path.join(JOBS, jid, *rest)
            if rest[-1] == "" or os.path.isdir(fp):
                fp = os.path.join(fp, "index.html")
            if not os.path.realpath(fp).startswith(os.path.realpath(JOBS)) or not os.path.exists(fp):
                return self.send_error(404)
            ctype = {"html": "text/html; charset=utf-8", "json": "application/json; charset=utf-8", "bin": "application/octet-stream"}.get(
                fp.rsplit(".", 1)[-1], "application/octet-stream")
            data = open(fp, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        return self.send_error(404)

    def do_POST(self):
        parts = urllib.parse.urlparse(self.path).path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "job" and parts[2] in ("delete", "ui", "reanalyze"):
            jid = parts[1]
            wd = os.path.join(JOBS, jid)
            if ".." in jid or "/" in jid or "\\" in jid or not os.path.isdir(wd) or \
                    os.path.dirname(os.path.realpath(wd)) != os.path.realpath(JOBS):
                return self.send_error(404)
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n else b""
            if parts[2] == "ui":                       # parts the user deleted in the preview
                try:
                    obj = json.loads(body.decode("utf-8") or "{}")
                    _write_json(os.path.join(wd, "ui.json"), {"hidden": [int(x) for x in obj.get("hidden", [])]})
                except Exception:
                    return self.send_error(400)
                return self.send_json({"ok": True})
            st = _read_json(os.path.join(wd, "status.json")) if os.path.exists(os.path.join(wd, "status.json")) else {}
            stage_ = str(st.get("stage", ""))
            if st and stage_ != "完成" and not stage_.startswith("失敗"):
                return self.send_json({"ok": False, "error": "這個檔案還在分析中，完成後才能操作"})
            if parts[2] == "reanalyze":                # the user's corrections: redo recognition and sweeps
                try:
                    obj = json.loads(body.decode("utf-8") or "{}")
                    ovp = os.path.join(wd, "overrides.json")
                    ov = _read_json(ovp) if os.path.exists(ovp) else {}
                    for k in ("pivot_on", "pivot_off", "workpiece", "not_workpiece"):
                        if k in obj:
                            ov[k] = [str(x) for x in obj.get(k, [])][:2000]
                    if obj.get("ignore_pairs"):              # stops the user wants left out (added to earlier ones)
                        got = {tuple(sorted((int(a), int(b)))) for a, b in ov.get("ignore_pairs", [])}
                        got |= {tuple(sorted((int(p[0]), int(p[1])))) for p in obj["ignore_pairs"][:500] if len(p) == 2}
                        ov["ignore_pairs"] = sorted([list(p) for p in got])
                    if obj.get("region"):
                        ov = merge_region(ov, obj["region"])
                except Exception:
                    return self.send_error(400)
                _write_json(os.path.join(wd, "overrides.json"), ov)
                # results of the previous analysis are kept aside: machines and stations the correction does
                # not touch are taken from there instead of being computed again (fingerprint.py)
                pv = os.path.join(wd, "_prev")
                try:
                    os.makedirs(pv, exist_ok=True)
                    for f in ("sweep_keys.pkl", "cycles.pkl"):
                        if os.path.exists(os.path.join(wd, f)):
                            shutil.copy2(os.path.join(wd, f), os.path.join(pv, f))
                    open(os.path.join(wd, "prev_job.txt"), "w", encoding="utf-8").write(os.path.abspath(pv))
                except Exception:
                    pass
                for f in ANALYSIS_FILES + ("cycles.pkl",):
                    try:
                        os.remove(os.path.join(wd, f))
                    except OSError:
                        pass
                st.update(stage="排隊中", log=[], pct=0)
                st.pop("analysis_ver", None)
                _write_json(os.path.join(wd, "status.json"), st)
                threading.Thread(target=run_job, args=(jid,), daemon=True).start()
                return self.send_json({"ok": True})
            shutil.rmtree(wd, ignore_errors=True)
            return self.send_json({"ok": not os.path.exists(wd)})
        if self.path != "/upload":
            return self.send_error(404)
        n = int(self.headers.get("Content-Length", 0))
        name = urllib.parse.unquote(self.headers.get("X-Filename", "model.step"))
        jid = time.strftime("%Y%m%d-%H%M%S")
        wd = os.path.join(JOBS, jid)
        os.makedirs(wd, exist_ok=True)
        with open(os.path.join(wd, "input.step"), "wb") as f:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        prm = {}
        for h_, k_ in (("X-Mass", "mass"), ("X-Mu", "mu")):
            try:
                prm[k_] = float(self.headers.get(h_))
            except (TypeError, ValueError):
                pass
        _write_json(os.path.join(wd, "status.json"), {"name": name, "stage": "排隊中", "log": [], "pct": 0, "params": prm})
        threading.Thread(target=run_job, args=(jid,), daemon=True).start()
        self.send_json({"id": jid})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    mark_interrupted()
    print(f"KineSim 運動評估：請用瀏覽器開啟 http://localhost:{port}")
    http.server.ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
