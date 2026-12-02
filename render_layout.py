"""Render helpers for the layout: painter's-algorithm projection (fast, matplotlib 2D)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f and "Regular" in f:
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False


def view_basis(az=-50, el=28, up=(0, 1, 0)):
    up = np.array(up, float)
    az, el = np.radians(az), np.radians(el)
    d = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    xa = np.cross(up, d)
    xa /= np.linalg.norm(xa)
    return d, xa, np.cross(d, xa)


def draw_tris(ax, items, view, light=(0.3, 0.8, 0.5), decimate=None):
    """items: list of (T (n,3,3), rgb, alpha). Painter's algorithm across all items."""
    d, xa, ya = view
    Lt = np.array(light) / np.linalg.norm(light)
    P, D, C = [], [], []
    for T, rgb, alpha in items:
        if len(T) == 0:
            continue
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        a = np.linalg.norm(n, axis=1)
        keep = (n @ d > 0) & (a > 1e-9)
        if decimate and keep.sum() > decimate:
            thr = np.quantile(a[keep], 1 - decimate / keep.sum())
            keep &= a >= thr
        T, n = T[keep], n[keep] / a[keep, None]
        P.append(np.stack([T @ xa, T @ ya], -1))
        D.append(T.mean(1) @ d)
        sh = 0.35 + 0.65 * np.clip(n @ Lt, 0, 1)
        c = np.array(rgb)[None] * sh[:, None]
        C.append(np.hstack([np.clip(c, 0, 1), np.full((len(c), 1), alpha)]))
    if not P:
        return
    P, D, C = np.concatenate(P), np.concatenate(D), np.concatenate(C)
    o = np.argsort(D)
    ax.add_collection(PolyCollection(P[o], facecolors=C[o], edgecolors="none"))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
