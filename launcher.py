"""KineSim.exe: a tiny launcher (stdlib only). It starts the bundled, ordinary Python in .\\python with
the app in .\\app, so packages such as CuPy work exactly as after a normal pip install (nothing is frozen)."""
import ctypes
import os
import subprocess
import sys

base = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
py = os.path.join(base, "python", "pythonw.exe")
app = os.path.join(base, "app", "desktop.py")
if not (os.path.exists(py) and os.path.exists(app)):
    ctypes.windll.user32.MessageBoxW(None, "找不到 python 或 app 資料夾。\n請保持 KineSim 資料夾完整，不要只複製 KineSim.exe。",
                                     "KineSim", 0x10)
    sys.exit(1)
env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1")
env.pop("PYTHONPATH", None)
env.pop("PYTHONHOME", None)
subprocess.Popen([py, app], cwd=os.path.join(base, "app"), env=env, creationflags=0x08000000)
