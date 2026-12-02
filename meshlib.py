"""Minimal mesh utilities: primitives + STL read/write. Only numpy."""
import struct
import numpy as np


def _orient_convex(V, F):
    """Make triangle normals point away from the shell centroid (convex shells only)."""
    c = V.mean(0)
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    flip = np.einsum("ij,ij->i", n, T.mean(1) - c) < 0
    F = F.copy()
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    # vertex index = 4*ix + 2*iy + iz
    F = np.array([
        [0, 1, 3], [0, 3, 2],  # x = lo
        [4, 6, 7], [4, 7, 5],  # x = hi
        [0, 4, 5], [0, 5, 1],  # y = lo
        [2, 3, 7], [2, 7, 6],  # y = hi
        [0, 2, 6], [0, 6, 4],  # z = lo
        [1, 5, 7], [1, 7, 3],  # z = hi
    ])
    return V, _orient_convex(V, F)


def tube(start, axis, length, r_out, r_in=0.0, n=96):
    """Cylinder (r_in=0) or hollow tube along a principal axis 'x'|'y'|'z'."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = lambda r, z: np.stack([r * np.cos(th), r * np.sin(th), np.full(n, z)], 1)
    i = np.arange(n)
    j = (i + 1) % n
    ob, ot = ring(r_out, 0.0), ring(r_out, length)
    V = [ob, ot]
    OB, OT = 0, n
    F = [np.stack([OB + i, OB + j, OT + j], 1), np.stack([OB + i, OT + j, OT + i], 1)]
    if r_in > 0:
        ib, it = ring(r_in, 0.0), ring(r_in, length)
        IB, IT = 2 * n, 3 * n
        V += [ib, it]
        F += [np.stack([IB + i, IT + j, IB + j], 1), np.stack([IB + i, IT + i, IT + j], 1)]  # inner wall
        F += [np.stack([OB + i, IB + i, OB + j], 1), np.stack([IB + i, IB + j, OB + j], 1)]  # bottom
        F += [np.stack([OT + i, OT + j, IT + i], 1), np.stack([IT + i, OT + j, IT + j], 1)]  # top
    else:
        V += [np.array([[0, 0, 0.0]]), np.array([[0, 0, length]])]
        CB, CT = 2 * n, 2 * n + 1
        F += [np.stack([np.full(n, CB), OB + j, OB + i], 1), np.stack([np.full(n, CT), OT + i, OT + j], 1)]
    V = np.vstack(V)
    F = np.vstack(F)
    perm = {"x": [2, 0, 1], "y": [1, 2, 0], "z": [0, 1, 2]}[axis]  # cyclic -> keeps orientation
    V = V[:, perm] + np.asarray(start, float)
    return V, F


def merge(shells):
    Vs, Fs, off = [], [], 0
    for V, F in shells:
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def signed_volume(V, F):
    T = V[F]
    return np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6.0


def write_stl(path, V, F, name="part"):
    T = V[F].astype(np.float32)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b"\0"))
        f.write(struct.pack("<I", len(T)))
        rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = n, T
        f.write(rec.tobytes())


def read_stl(path):
    data = open(path, "rb").read()
    if len(data) >= 84:
        cnt = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * cnt:
            rec = np.frombuffer(data[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            T = rec["v"].astype(float)
            return _weld(T)
    pts = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines()
           if ln.strip().startswith("vertex")]
    return _weld(np.array(pts).reshape(-1, 3, 3))


def _weld(T):
    flat = T.reshape(-1, 3)
    key = np.round(flat, 6)
    V, inv = np.unique(key, axis=0, return_inverse=True)
    return V, inv.reshape(-1, 3)
