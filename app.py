#!/usr/bin/env python3
"""KineSim local app: upload a STEP file -> automatic motion & interference assessment -> 3D preview.

    python3 app.py            then open http://localhost:8080

Pure Python standard library + numpy/scipy/matplotlib (no CAD software, no web framework).
"""
import http.server
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
APP_VERSION = "1.5.0"                                         # the GitHub release this code is (shown bottom right)
RES = getattr(sys, "_MEIPASS", HERE)                         # bundled resources (PyInstaller) or source folder
_base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else HERE
JOBS = os.environ.get("KINESIM_JOBS") or os.path.join(_base, "jobs")
os.makedirs(JOBS, exist_ok=True)
# small user settings kept next to the jobs folder (the desktop window gets a new port every start, so the
# browser's own storage forgets them)
SETTINGS = os.path.join(os.path.dirname(os.path.abspath(JOBS)), "kinesim_settings.json")


def get_setting(key, default=None):
    try:
        return json.load(open(SETTINGS, encoding="utf-8")).get(key, default)
    except Exception:
        return default


def set_setting(key, value):
    try:
        cur = json.load(open(SETTINGS, encoding="utf-8"))
    except Exception:
        cur = {}
    cur[key] = value
    tmp = SETTINGS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False)
    os.replace(tmp, SETTINGS)


def lang_tag():
    """the language the user last chose, handed to the page before i18n.js runs"""
    lang = get_setting("lang")
    return (f'<script>window.KS_VER={json.dumps(APP_VERSION)};'
            + (f'window.KS_LANG={json.dumps(lang)};' if lang in ("en", "zh") else "") + '</script>')

# Shared language switch for the home and progress pages: English by default, the choice is kept in the
# browser (localStorage "kinesim_lang").  Stage names stay Chinese inside status.json (they are keys); the
# pages translate them for display.
I18N = r"""
const LANG_KEY='kinesim_lang';
let LANG=window.KS_LANG||(()=>{try{return localStorage.getItem(LANG_KEY)||'en'}catch(e){return 'en'}})();
function stageText(s){s=String(s||'');return window.KS?KS.stage(s):s}
function trText(s){return LANG==='en'&&window.KS?KS.tr(s):s}
function t(k){return (T[LANG]&&T[LANG][k])||T.zh[k]||k}
function applyLang(){document.documentElement.lang=LANG==='en'?'en':'zh-Hant';
 document.querySelectorAll('[data-t]').forEach(e=>e.textContent=t(e.dataset.t));
 document.querySelectorAll('[data-th]').forEach(e=>e.innerHTML=t(e.dataset.th));
 document.title=t('title');const b=document.getElementById('lang');if(b)b.textContent=LANG==='en'?'中文':'English';
 if(typeof onLang==='function')onLang()}
function toggleLang(){LANG=LANG==='en'?'zh':'en';try{localStorage.setItem(LANG_KEY,LANG)}catch(e){}if(window.KS)KS.set(LANG);applyLang()}
"""

TOPBAR = ('<div class="top"><a class="logo" href="/"><span class="lm">◆</span> KineSim</a>'
          '<button id="lang" onclick="toggleLang()" title="Language / 語言">中文</button></div>')
BASE_CSS = ('body{font-family:-apple-system,"Segoe UI","PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif;background:#f4f5f7;margin:0;color:#1d2330}'
            '.top{display:flex;align-items:center;justify-content:space-between;padding:10px 20px;background:#111827}'
            '.logo{font-weight:700;font-size:17px;color:#f9fafb;text-decoration:none}.lm{color:#60a5fa}'
            '#lang{border:0;background:#374151;border-radius:8px;padding:5px 12px;cursor:pointer;font-size:13px;color:#e5e7eb;font-weight:600}'
            'a{color:#2563eb;text-decoration:none}.mute{color:#6b7280;font-size:13px}')

PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>KineSim</title>
<style>""" + BASE_CSS + """
.wrap{max-width:1180px;margin:24px auto;padding:0 20px;display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:18px;align-items:start}
@media(max-width:860px){.wrap{grid-template-columns:1fr}}
.card{background:#fff;border-radius:14px;box-shadow:0 2px 10px rgba(0,0,0,.07);padding:24px}
h1{font-size:24px;margin:0 0 6px}.lead{color:#4b5563;font-size:15px;margin:0 0 18px;line-height:1.5}
#drop{border:2px dashed #93c5fd;background:#eff6ff;border-radius:12px;padding:44px 20px;text-align:center;color:#1d4ed8;cursor:pointer;font-size:15px}
#drop.on{border-color:#2563eb;background:#dbeafe}.big{font-size:34px;display:block;margin-bottom:6px}
.btn{display:inline-block;margin-top:12px;background:#2563eb;color:#fff;border:0;border-radius:8px;padding:8px 18px;font-size:14px;font-weight:600;cursor:pointer}
.facts{margin-top:12px;font-size:13px;color:#4b5563;display:flex;gap:16px;flex-wrap:wrap}.facts span:before{content:'✓ ';color:#16a34a;font-weight:700}
details.adv{margin-top:14px;font-size:13px;color:#4b5563}details.adv summary{cursor:pointer;color:#374151;font-weight:600}
.advb{display:flex;gap:18px;flex-wrap:wrap;margin-top:10px}.advb label{display:flex;flex-direction:column;gap:4px}.advb small{color:#9ca3af}
#jobs{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin-top:12px}
.jt{position:relative;display:block;border:1px solid #e5e7eb;border-radius:12px;padding:12px 12px 10px;color:#1d2330;background:#fff}.jt:hover{box-shadow:0 2px 10px rgba(0,0,0,.08)}
.jt .n{font-weight:600;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding-right:18px}
.jt .v{font-size:30px;font-weight:700;line-height:1.25;margin-top:4px}.jt .d{font-size:12.5px;color:#6b7280}.jt .m{font-size:11.5px;color:#9ca3af;margin-top:4px}
.jt.red{border-color:#fecaca}.jt.red .v{color:#dc2626}.jt.ok{border-color:#bbf7d0}.jt.ok .v{color:#16a34a}.jt.run{border-color:#bfdbfe}.jt.bad .v{color:#9ca3af;font-size:22px}
.pb{height:6px;background:#e5e7eb;border-radius:3px;margin:14px 0 8px}.pb div{height:100%;background:#2563eb;border-radius:3px}
.del{position:absolute;top:8px;right:8px;border:0;background:transparent;color:#9ca3af;cursor:pointer;font-size:14px;padding:0 4px;border-radius:5px}.del:hover{color:#dc2626}
.del.sure{background:#dc2626;color:#fff;font-size:11.5px;padding:2px 6px}
.empty{grid-column:1/-1}.tips{display:grid;gap:10px;margin-top:12px}
.tip{background:#f8fafc;border:1px solid #eef0f3;border-radius:10px;padding:10px 12px;font-size:13px;color:#4b5563}.tip b{display:block;color:#1d2330;margin-bottom:2px}
</style></head><body>""" + TOPBAR + """<div class="wrap">
<div class="card"><h1 data-t="h"></h1><p class="lead" data-t="intro"></p>
<div id="drop"><span class="big">⇪</span><span data-t="drop"></span><br><button class="btn" data-t="browse" type="button"></button>
<input id="f" type="file" accept=".step,.stp,.STEP,.STP" hidden></div>
<div class="facts"><span data-t="f1"></span><span data-t="f2"></span></div>
<details class="adv"><summary data-t="adv"></summary><div class="mute" style="margin-top:6px" data-t="advnote"></div>
<div class="advb"><label><span data-t="mass"></span><span><input id="mass" type="number" value="230" min="1" step="1" style="width:80px"> kg</span><small data-t="massh"></small></label>
<label><span data-t="mu"></span><input id="mu" type="number" value="0.25" min="0" max="1.5" step="0.01" style="width:80px"><small data-t="muh"></small></label></div></details>
<p id="msg" class="mute"></p></div>
<div class="card"><h3 style="margin:0" data-t="jobs"></h3><div id="jobs"></div></div></div>
<script src="/i18n.js"></script><script>""" + I18N + """
const T={en:{title:'KineSim - Check assembly motion & collisions',h:'Check Assembly Motion & Collisions',
 intro:'Drop a 3D STEP file. KineSim automatically detects moving parts, sweeps their full travel, and highlights collisions.',
 drop:'Drag & drop a .step or .stp assembly here',browse:'Browse File',
 adv:'Advanced: Workpiece Load & Friction (Optional)',advnote:'Only needed when simulating heavy workpieces being gripped or flipped.',
 mass:'Workpiece Mass',massh:'e.g. a full 200 L drum is about 230 kg',mu:'Friction Coefficient',muh:'e.g. HDPE on steel: 0.2–0.3',
 jobs:'Recent Checks',empty:'No checks yet — drop a STEP assembly above to start.',
 tip1:'Export as an assembly',tip1d:'A single-part file has no moving mechanisms to check.',
 tip2:'Standard formats',tip2d:'.step / .stp (AP203 / AP214).',
 tip3:'100% local & private',tip3d:'Everything is computed on this PC; files never leave it.',
 f1:'100% local — files never leave this PC',f2:'STEP AP203 / AP214',
 coll:'external collision(s)',clear:'No external collisions',warn:'{n} to review',run:'Checking',failed:'Failed',fin:'Done — open the 3D view',
 uploading:'Uploading… ',del:'Delete',sure:'Delete for sure?',cant:'Cannot delete'},
zh:{title:'KineSim 組立件運動與碰撞檢查',h:'組立件運動與碰撞檢查',
 intro:'拖入 3D STEP 組立檔，自動辨識可動機構、掃描完整行程並標出碰撞位置。',
 drop:'將 .step 或 .stp 組立檔拖曳至此',browse:'選擇檔案',
 adv:'進階設定：工件負載與摩擦係數（選填）',advnote:'僅在模擬「夾爪夾持或翻轉重型工件」時需要調整。',
 mass:'工件質量',massh:'例：200 L 滿桶約 230 kg',mu:'摩擦係數',muh:'例：HDPE 塑膠桶對鋼約 0.2–0.3',
 jobs:'最近檢查紀錄',empty:'尚無檢查紀錄 — 將上方的 STEP 組立檔拖入即可開始。',
 tip1:'請匯出為組立件',tip1d:'單一零件檔沒有可動機構可以檢查。',
 tip2:'支援標準格式',tip2d:'.step / .stp（AP203 / AP214）。',
 tip3:'完全本機運算',tip3d:'全部在這台電腦上計算，檔案絕不上傳雲端。',
 f1:'完全本機運算，檔案不上傳',f2:'支援 STEP AP203 / AP214',
 coll:'處外部碰撞',clear:'無外部碰撞',warn:'{n} 項待確認',run:'檢查中',failed:'失敗',fin:'已完成，開啟 3D 檢視',
 uploading:'上傳中… ',del:'刪除',sure:'確定刪除？',cant:'無法刪除'}};
const d=document.getElementById('drop'),f=document.getElementById('f'),msg=document.getElementById('msg');
d.onclick=()=>f.click();d.ondragover=e=>{e.preventDefault();d.classList.add('on')};d.ondragleave=()=>d.classList.remove('on');
d.ondrop=e=>{e.preventDefault();d.classList.remove('on');up(e.dataTransfer.files[0])};f.onchange=()=>up(f.files[0]);
async function up(file){if(!file)return;msg.textContent=t('uploading')+file.name;
 const r=await fetch('/upload',{method:'POST',headers:{'X-Filename':encodeURIComponent(file.name),
   'X-Mass':document.getElementById('mass').value,'X-Mu':document.getElementById('mu').value},body:file});const j=await r.json();location.href='/job/'+j.id+'/';}
let JOBS=[];
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
// one tile per check: the answer in one big number
function tile(j){const st=String(j.stage||''),c=j.counts||{},w=(c.workpiece||0)+(c.limit||0);let cls,body;
 if(st.startsWith('失敗')){cls='bad';body=`<div class="v">${t('failed')}</div><div class="d" title="${esc(stageText(st))}">${esc(stageText(st)).slice(0,60)}</div>`}
 else if(st!=='完成'){cls='run';const p=Math.round(j.pct||0);body=`<div class="pb"><div style="width:${p}%"></div></div><div class="d">${t('run')} ${p}% · ${esc(stageText(st))}</div>`}
 else if(!j.counts){cls='ok';body=`<div class="v">✔</div><div class="d">${t('fin')}</div>`}
 else if(c.interference){cls='red';body=`<div class="v">${c.interference}</div><div class="d">${t('coll')}${w?' · '+t('warn').replace('{n}',w):''}</div>`}
 else{cls='ok';body=`<div class="v">0</div><div class="d">${t('clear')}${w?' · '+t('warn').replace('{n}',w):''}</div>`}
 return `<a class="jt ${cls}" href="/job/${j.id}/" title="${esc(j.name)}"><div class="n">${esc(j.name)}</div>${body}<div class="m">${j.mb||0} MB</div><button class="del" data-id="${j.id}" title="${t('del')}">✕</button></a>`}
function draw(){const box=document.getElementById('jobs');
 if(!JOBS.length){box.innerHTML=`<div class="empty mute">${t('empty')}<div class="tips">`+[1,2,3].map(i=>`<div class="tip"><b>${t('tip'+i)}</b>${t('tip'+i+'d')}</div>`).join('')+'</div></div>';return}
 box.innerHTML=JOBS.map(tile).join('');
 document.querySelectorAll('.del').forEach(b=>b.onclick=async e=>{e.preventDefault();e.stopPropagation();
  if(b.dataset.sure!=='1'){b.dataset.sure='1';b.textContent=t('sure');b.classList.add('sure');setTimeout(()=>{b.dataset.sure='';b.textContent='✕';b.classList.remove('sure');},4000);return;}
  const r=await (await fetch('/job/'+b.dataset.id+'/delete',{method:'POST'})).json();
  if(!r.ok){b.textContent=trText(r.error)||t('cant');return;} JOBS=JOBS.filter(x=>x.id!==b.dataset.id);draw();});}
const onLang=draw;
async function list(){try{const r=await fetch('/jobs');JOBS=await r.json();draw()}catch(e){}
 if(JOBS.some(j=>j.stage!=='完成'&&!String(j.stage||'').startsWith('失敗')))setTimeout(list,2000)}
document.querySelector('.btn').onclick=e=>{e.stopPropagation();f.click()};
applyLang();list();</script></body></html>"""

PROGRESS = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Analyzing...</title><style>""" + BASE_CSS + """
.c{max-width:760px;margin:28px auto;background:#fff;border-radius:14px;padding:24px 28px;box-shadow:0 2px 10px rgba(0,0,0,.07)}
.back{font-size:14px;display:inline-block;margin-bottom:6px}.hd{display:flex;justify-content:space-between;gap:16px;align-items:flex-start}
h3{margin:0 0 2px;font-size:20px}.sub{color:#6b7280;font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pct{font-size:34px;font-weight:700;color:#2563eb;text-align:right;line-height:1.1}#time{font-size:12.5px;color:#6b7280;text-align:right;white-space:nowrap}
.segs{display:flex;gap:6px;margin:20px 0 16px}.seg{flex:1;text-align:center;font-size:12.5px;color:#9ca3af}
.seg .b{height:8px;border-radius:4px;background:#e5e7eb;margin-bottom:7px;overflow:hidden}.seg .b div{height:100%;background:#2563eb;transition:width .6s}
.seg.done{color:#16a34a}.seg.done .b{background:#16a34a}.seg.cur{color:#1d2330;font-weight:700}
.det{font-size:13px;color:#374151;background:#f6f7f9;border-radius:8px;padding:9px 12px;min-height:18px}
.tipc{margin-top:12px;font-size:13px;color:#1e40af;background:#eff6ff;border-radius:8px;padding:8px 12px}
details{margin-top:14px}summary{cursor:pointer;color:#6b7280;font-size:13px}pre{white-space:pre-wrap;font-size:12px;color:#374151;max-height:40vh;overflow:auto}
.err{color:#dc2626;font-weight:600}</style></head><body>""" + TOPBAR + """<div class="c">
<a class="back" href="/" data-t="home"></a>
<div class="hd"><div style="min-width:0"><h3 id="h" data-t="busy"></h3><div class="sub" id="sub"></div></div><div><div class="pct" id="pct">0%</div><div id="time"></div></div></div>
<div class="segs" id="steps"></div><div class="det" id="det"></div>
<div class="tipc" id="tipc" data-t="tip"></div>
<details><summary data-t="log"></summary><pre id="log"></pre></details></div>
<script src="/i18n.js"></script><script>""" + I18N + """
const T={en:{title:'Analyzing...',busy:'Analyzing Assembly Motion...',log:'View Technical Log',home:'← Back to Home (keeps running in the background)',
 done:'Done — opening the 3D preview...',failed:'The check failed. Please send a screenshot of the technical log below.',queued:'Queued',
 el:'Elapsed: ',eta:' · ~{} left in this step',min:'{m} min {s} s',sec:'{s} s',
 tip:'Large assemblies (1,000+ parts) may take 5–10 minutes. Feel free to minimize this window.'},
zh:{title:'檢查中…',busy:'正在檢查機構運動...',log:'檢視技術日誌',home:'← 返回首頁（背景繼續運算）',
 done:'完成，正在開啟 3D 檢視畫面…',failed:'檢查失敗，請把下方技術日誌截圖回報。',queued:'排隊中',
 el:'已耗時：',eta:' · 本階段約剩 {}',min:'{m} 分 {s} 秒',sec:'{s} 秒',
 tip:'大型組立件（超過 1,000 個零件）約需 5–10 分鐘，您可先縮小視窗處理其他工作。'}};
const STEPS=["讀取 STEP、網格化","接觸偵測","辨識機構","掃描所有可動部件","產生預覽"];
const fmt=s=>{s=Math.max(0,Math.round(s));const m=Math.floor(s/60),x=s%60;return (m?t('min'):t('sec')).replace('{m}',m).replace('{s}',x)};
let S=null;
function draw(){const s=S;if(!s)return;
 document.getElementById('h').textContent=t('busy');document.title=s.name;
 const k=STEPS.indexOf(s.stage),fin=s.stage==='完成',bad=(s.stage||'').startsWith('失敗');
 const pct=Math.min(100,Math.max(0,s.pct||0));
 document.getElementById('pct').textContent=pct.toFixed(0)+'%';
 const el=Date.now()/1000-(s.t0||Date.now()/1000);let tx=t('el')+fmt(el);
 if(s.eta!=null&&s.eta>0&&!fin&&!bad)tx+=t('eta').replace('{}',fmt(s.eta));document.getElementById('time').textContent=tx;
 document.getElementById('steps').innerHTML=STEPS.map((n,i)=>{const c=fin||i<k?'done':(i==k?'cur':'');
  return `<div class="seg ${c}"><div class="b"><div style="width:${c=='cur'?Math.max(6,Math.min(100,s.stage_pct||0)):0}%"></div></div>${c=='done'?'✔ ':''}${stageText(n)}</div>`}).join('');
 const det=document.getElementById('det');if(bad){det.innerHTML='<span class="err"></span>';det.firstChild.textContent=stageText(s.stage)}else det.innerHTML=trText(s.detail||'');
 document.getElementById('sub').textContent=fin?t('done'):(bad?t('failed'):s.name);
 document.getElementById('tipc').style.display=fin||bad?'none':'';
 if(bad)document.querySelector('details').open=true;
 document.getElementById('log').textContent=(s.log||[]).map(trText).join('\\n');}
const onLang=draw;
async function poll(){try{S=await (await fetch('status.json?'+Date.now())).json()}catch(e){return setTimeout(poll,1000)}
 draw();const fin=S.stage==='完成',bad=(S.stage||'').startsWith('失敗');
 if(fin){setTimeout(()=>location.href='view/',600);return}if(bad)return;setTimeout(poll,1000)}
applyLang();poll();</script></body></html>"""


_COUNTS = {}


def _job_counts(jdir):
    """how many moving parts of a finished job ended in each status (for the home page list); cached by file time"""
    p = os.path.join(jdir, "view", "scene.json")
    try:
        mt = os.path.getmtime(p)
        if _COUNTS.get(p, (None,))[0] != mt:
            c = {}
            for m in _read_json(p).get("markers", []):
                c[m.get("status")] = c.get(m.get("status"), 0) + 1
            _COUNTS[p] = (mt, c)
        return _COUNTS[p][1]
    except Exception:
        return None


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
        st["stage"], st["pct"], st["eta"], st["stage_pct"] = name, float(a), None, 0.0
        log("▶", name)

    def progress(frac, detail="", done=None, total=None):
        frac = min(1.0, max(0.0, frac))
        st["pct"] = cur["a"] + (cur["b"] - cur["a"]) * frac
        st["stage_pct"] = frac * 100                     # how far the current step is (the progress page's step bar)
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
        progress(0.3, "模擬產線上工件的行程（輸送、擋瓶、各工位動作）")
        try:
            import lineflow
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                lineflow.build(wd, log=print)
            for ln in buf.getvalue().splitlines():
                log(ln)
        except Exception:
            log("產線流程模擬略過：" + traceback.format_exc().splitlines()[-1])
        progress(0.4, "整理 3D 模型與動畫")
        view = os.path.join(wd, "view")
        os.makedirs(view, exist_ok=True)
        shutil.copy(os.path.join(RES, "viewer", "index.html"), view)
        shutil.copy(os.path.join(RES, "viewer", "i18n.js"), view)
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
GEOMETRY_VER = "5"          # leaves / meshes / contacts  (3: STEP length unit read, files in m / inch; 4: \X2\ names keep CJK;
                            # 5: CATIA AP203 parts, swept surfaces, solids apart in one part cut apart)
ANALYSIS_VER = "51"         # mechanism recognition and sweeps (46: cam pairs, lead screw R6 / R11; 47: cylinders;
                            # 48: Festo, bottles as workpieces, rod-end parts; 49: rotary actuators, floating
                            # cylinder brackets held by the base; 50: parts fused with the cylinder's own mount
                            # split along the stroke, stroke read from the cylinder's own parts; 51: a rod-end
                            # clevis read as resting faces is its pin, not bolted to what it drives)
GEOMETRY_FILES = ("leaves.pkl", "meshes.pkl", "contacts.pkl")
ANALYSIS_FILES = ("assessment.pkl", "assessment_meta.pkl", "assess_prep.pkl", "splits.pkl")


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

    def send_viewer_file(self, name):
        data = open(os.path.join(RES, "viewer", name), "rb").read()
        if name.endswith(".html"):
            data = data.replace(b'<script src="i18n.js"></script>', lang_tag().encode() + b'<script src="i18n.js"></script>')
        self.send_response(200)
        self.send_header("Content-Type", "text/javascript; charset=utf-8" if name.endswith(".js") else "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_html(self, html):
        b = html.replace('<script src="/i18n.js"></script>', lang_tag() + '<script src="/i18n.js"></script>').encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            return self.send_html(PAGE)
        if path == "/i18n.js":
            return self.send_viewer_file("i18n.js")
        if path == "/jobs":
            out = []
            for j in sorted(os.listdir(JOBS), reverse=True):
                try:
                    s = _read_json(os.path.join(JOBS, j, "status.json"))
                    mb = sum(os.path.getsize(os.path.join(r_, f_)) for r_, _, fs in os.walk(os.path.join(JOBS, j)) for f_ in fs) / 2 ** 20
                    out.append({"id": j, "name": s["name"], "stage": s["stage"], "mb": round(mb), "pct": s.get("pct"),
                                "counts": _job_counts(os.path.join(JOBS, j)) if s["stage"] == "完成" else None})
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
            if rest == ["outdated"]:          # analysed by an older version of the program than this one
                o = _read_json(os.path.join(JOBS, jid, "status.json")) if os.path.exists(os.path.join(JOBS, jid, "status.json")) else {}
                return self.send_json({"outdated": o.get("stage") == "完成" and o.get("analysis_ver") != ANALYSIS_VER,
                                       "ver": o.get("analysis_ver"), "now": ANALYSIS_VER})
            if rest in (["view"], ["view", ""], ["view", "index.html"], ["view", "i18n.js"]):
                return self.send_viewer_file((rest + [""])[1] or "index.html")      # always the current viewer, old jobs too
            fp = os.path.join(JOBS, jid, *rest)
            if rest[-1] == "" or os.path.isdir(fp):
                fp = os.path.join(fp, "index.html")
            if not os.path.realpath(fp).startswith(os.path.realpath(JOBS)) or not os.path.exists(fp):
                return self.send_error(404)
            ctype = {"html": "text/html; charset=utf-8", "json": "application/json; charset=utf-8", "js": "text/javascript; charset=utf-8",
                     "bin": "application/octet-stream"}.get(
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
        if parts == ["settings"]:                       # {"lang": "en" | "zh"}
            n = int(self.headers.get("Content-Length", 0))
            try:
                obj = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}
                if obj.get("lang") in ("en", "zh"):
                    set_setting("lang", obj["lang"])
                return self.send_json({"ok": True})
            except Exception as e:
                return self.send_json({"ok": False, "error": repr(e)[:160]})
        if len(parts) == 3 and parts[0] == "job" and parts[2] == "flowdir":      # line flow: the other entry end
            jid = parts[1]
            wd = os.path.join(JOBS, jid)
            if ".." in jid or "/" in jid or "\\" in jid or not os.path.isdir(wd):
                return self.send_error(404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                obj = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}
                _write_json(os.path.join(wd, "flow_dir.json"), {"reverse": bool(obj.get("reverse"))})
                import lineflow
                import analyze_layout
                lineflow.build(wd, log=lambda *a: None)
                sp = os.path.join(wd, "view", "scene.json")
                sc = json.load(open(sp, encoding="utf-8"))
                sc["flow"] = lineflow.view_data(wd, analyze_layout.load(wd)[0])
                with open(sp, "w", encoding="utf-8") as fh:
                    json.dump(sc, fh, ensure_ascii=False, separators=(",", ":"))
                return self.send_json({"ok": True})
            except Exception as e:
                traceback.print_exc()
                return self.send_json({"ok": False, "error": repr(e)[:200]})
        if len(parts) == 3 and parts[0] == "job" and parts[2] == "showcase":     # presentation page (showcase.py)
            jid = parts[1]
            wd = os.path.join(JOBS, jid)
            if ".." in jid or "/" in jid or "\\" in jid or not os.path.isdir(wd):
                return self.send_error(404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                rec = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}
                import showcase
                out = showcase.build(wd, rec if rec.get("frames") else None, log=lambda *a: None)
                name = re.sub(r'[\\/:*?"<>|]', "_", os.path.splitext(_read_json(os.path.join(wd, "status.json")).get("name", "line"))[0])
                # a copy in the user's Downloads folder, opened in the default browser (the desktop window
                # does not download files)
                dl = os.path.join(os.path.expanduser("~"), "Downloads")
                dst = os.path.join(dl if os.path.isdir(dl) else wd, f"{name}_展示.html")
                if os.environ.get("KINESIM_NO_OPEN"):          # testing: leave it in the job folder
                    dst = out
                else:
                    shutil.copy2(out, dst)
                    try:
                        os.startfile(dst)
                    except Exception:
                        pass
                return self.send_json({"ok": True, "url": f"/job/{jid}/{os.path.basename(out)}", "file": f"{name}_展示.html", "path": dst})
            except Exception as e:
                traceback.print_exc()
                return self.send_json({"ok": False, "error": repr(e)[:200]})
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
                for f in ANALYSIS_FILES + ("cycles.pkl", "lineflow.pkl"):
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
