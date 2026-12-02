"""Render the analysis result: detected joints + limit poses with interference highlighted."""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from meshlib import read_stl
from kinesim import Assembly, collide, seg_tri

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f and "Regular" in f:
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

files, rep = sys.argv[1:-1], json.load(open("report.json"))
out = sys.argv[-1]
asm = Assembly(files)
names = asm.names
colors = {0: "#b8bec7", 1: "#4c8bf5", 2: "#f5a524", 3: "#3fb68b", 4: "#a970ff"}


def light(T, base):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    k = 0.45 + 0.55 * np.clip(n @ np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]), 0, 1)
    c = np.array(matplotlib.colors.to_rgb(base))
    return np.clip(c[None] * k[:, None], 0, 1)


def draw(ax, T, color, alpha=1.0, hl=None):
    fc = light(T, color)
    fc = np.hstack([fc, np.full((len(T), 1), alpha)])
    if hl is not None and len(hl):
        fc[hl] = [0.9, 0.1, 0.1, 1.0]
    ax.add_collection3d(Poly3DCollection(T, facecolors=fc, edgecolors="none"))


def subdiv(T, emax=12.0):
    while True:
        e = np.linalg.norm(T[:, [1, 2, 0]] - T, axis=2).max(1)
        big = e > emax
        if not big.any():
            return T
        B = T[big]
        a, b, c = B[:, 0], B[:, 1], B[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        T = np.vstack([T[~big]] + [np.stack(x, 1) for x in
                      ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])


def hit_points(A, B):
    """Approx. intersection points of two triangle soups (edge-triangle piercing points)."""
    i, j = collide(A, B)
    pts = []
    for X, Y in ((A[i], B[j]), (B[j], A[i])):
        for p, q in ((0, 1), (1, 2), (2, 0)):
            h = seg_tri(X[:, p], X[:, q], Y)
            if h.any():
                P0, d = X[h, p], X[h, q] - X[h, p]
                n = np.cross(Y[h, 1] - Y[h, 0], Y[h, 2] - Y[h, 0])
                t = np.einsum("ij,ij->i", Y[h, 0] - P0, n) / np.einsum("ij,ij->i", d, n)
                pts.append(P0 + t[:, None] * d)
    return np.vstack(pts) if pts else np.zeros((0, 3))


def setup(ax, title, lo=None, hi=None, elev=28, azim=-58):
    allv = np.vstack(asm.T).reshape(-1, 3)
    lo = allv.min(0) if lo is None else np.array(lo, float)
    hi = allv.max(0) if hi is None else np.array(hi, float)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=13, pad=0)


def pose_of(j, s):
    p = j["prim"]
    prim = {"type": p["type"]}
    for k in ("axis", "point", "dir"):
        if k in p:
            prim[k] = np.array(p[k])
    prim["pitch"] = p.get("pitch", 0.0)
    return Assembly.pose(prim, s)



RT = [subdiv(T) for T in asm.T]
G = names.index(rep["ground"])
J = {j["type"].split()[1]: j for j in rep["joints"]}
fig = plt.figure(figsize=(11, 10.5), dpi=130)

# --- panel 1: detected joints
ax = fig.add_subplot(2, 1, 1, projection="3d")
setup(ax, "① 自動辨識的關節（完全沒有手動定義）", lo=[0, -60, 0], hi=[300, 160, 110])
for i, T in enumerate(RT):
    draw(ax, T, colors[i % 5], 0.95 if i != G else 0.55)
for j in rep["joints"]:
    p = j["prim"]
    if p["type"] == "rot":
        a, c = np.array(p["axis"]), np.array(p["point"])
        L = np.vstack([c - a * 45, c + a * 45])
        ax.plot(*L.T, color="crimson", lw=3, zorder=10)
        ax.text(*(c + [0, 0, 45]), "旋轉副（自動）", color="crimson", fontsize=12, zorder=11, ha="center")
    else:
        mi = j["moving_idx"][0]
        c = asm.T[mi].reshape(-1, 3).mean(0) + [0, 0, 30]
        d = np.array(p["dir"]) * 35
        ax.quiver(*(c - d), *(2 * d), color="navy", lw=3, arrow_length_ratio=0.25)
        ax.quiver(*(c + d), *(-2 * d), color="navy", lw=3, arrow_length_ratio=0.25)
        ax.text(*(c + [0, 0, 22]), "滑動副（自動）", color="navy", fontsize=12, ha="center")


def limit_panel(pos, j, title, lo, hi, azim):
    ax = fig.add_subplot(2, 2, pos, projection="3d")
    setup(ax, title, lo=lo, hi=hi, azim=azim, elev=22)
    mov = j["moving_idx"]
    static = [i for i in range(len(RT)) if i not in mov]
    pts_all = []
    for k, L in j["limits"].items():
        if L["reason"] not in ("hit", "lost"):
            continue
        s = L["value"]
        R, t = pose_of(j, s + np.sign(s) * (0.4 if L["reason"] == "hit" else 0))
        for i in mov:
            draw(ax, RT[i] @ R.T + t, colors[i % 5], 0.95 if L["reason"] == "hit" else 0.35)
            if L["reason"] == "hit":
                for q in static:
                    pts_all.append(hit_points(asm.T[i] @ R.T + t, asm.T[q]))
        u = "°" if j["unit"] == "°" else " mm"
        Vm = asm.T[mov[0]].reshape(-1, 3) @ R.T + t
        cen = Vm.mean(0) if j["unit"] != "°" else Vm[np.argmax(np.linalg.norm(Vm - np.array(j["prim"]["point"]), axis=1))]
        tag = "撞到" if L["reason"] == "hit" else "滑出導軌"
        ax.text(*(cen + [0, 0, 32]), f"{s:+.1f}{u} {tag}", fontsize=11, ha="center",
                color="firebrick" if L["reason"] == "hit" else "dimgray")
    for q in static:
        draw(ax, RT[q], colors[q % 5], 0.45)
    P = np.vstack(pts_all) if pts_all else np.zeros((0, 3))
    if len(P):
        ax.scatter(*P.T, color="red", s=45, depthshade=False, zorder=20)


limit_panel(3, J["prismatic"], "② 滑塊：行程極限", [-30, 0, 0], [200, 70, 70], -70)
limit_panel(4, J["revolute"], f"③ 手臂：可轉 {J['revolute']['limits']['-']['value']:.0f}°～{J['revolute']['limits']['+']['value']:+.0f}°", [200, -60, 0], [300, 160, 120], -35)
plt.subplots_adjust(hspace=0.02, wspace=0.0, left=0, right=1, top=0.97, bottom=0)
plt.savefig(out, bbox_inches="tight")
print("saved", out)
