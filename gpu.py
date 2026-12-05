"""Optional GPU narrow phase (NVIDIA CUDA through CuPy).

    pip install cupy-cuda12x        (NVIDIA driver 525 or newer)

If CuPy or a CUDA device is missing, everything stays on the CPU. Set KINESIM_GPU=0 to force the CPU.
The broad phase (grid) stays on the CPU; the GPU does the exact triangle-pair tests in large batches.
Coordinates are shifted to the static set's centre and sent as float32 (the local region of one sweep is
a few metres, so the resolution is about 0.0002 mm, far below the 0.3 mm contact tolerance).
"""
import os
import weakref
import numpy as np

MIN_BATCH = 20_000          # smaller batches are faster on the CPU (transfer + launch overhead)
_state = {"xp": None, "name": "CPU", "tried": False, "why": ""}


def _seg_tri(xp, P0, P1, T, eps=1e-6):
    d = P1 - P0
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    p = xp.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = xp.abs(det) > 1e-14
    inv = xp.where(ok, 1.0 / xp.where(ok, det, 1), 0)
    s = P0 - T[:, 0]
    u = (s * p).sum(1) * inv
    q = xp.cross(s, e1)
    v = (d * q).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    return ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t >= 0) & (t <= 1)


def tri_tri_xp(xp, A, B):
    hit = xp.zeros(len(A), dtype=bool)
    for X, Y in ((A, B), (B, A)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            hit |= _seg_tri(xp, X[:, a], X[:, b], Y)
    return hit


class _Backend:
    """thin wrapper so the same code runs on CuPy (GPU) or NumPy (tests)"""
    def __init__(self, xp, to_host):
        self.xp, self.to_host = xp, to_host
        self.dev = {}                                  # id(host array) -> (weak host ref, device array, centre)

    def upload(self, T, centre):
        key = id(T)
        hit = self.dev.get(key)
        if hit is not None and hit[0]() is T and np.array_equal(hit[2], centre):
            return hit[1]
        if len(self.dev) > 6:                          # keep device memory bounded
            self.dev.clear()
        D = self.xp.asarray((T - centre).astype(np.float32))
        self.dev[key] = (weakref.ref(T), D, centre)   # weak: a finished sweep's arrays must be freeable
        return D

    def narrow(self, A, B, a, b):
        centre = B[b[0], 0].astype(np.float64).round(-2)   # stable per region
        Bd = self.upload(B, centre)
        Ad = self.xp.asarray((A - centre).astype(np.float32))   # moving set: new pose every step
        ai = self.xp.asarray(a.astype(np.int32))
        bi = self.xp.asarray(b.astype(np.int32))
        return self.to_host(tri_tri_xp(self.xp, Ad[ai], Bd[bi]))


# Hand-written CUDA kernel. CuPy's own array operations compile small kernels that #include CuPy's headers;
# on some Windows installs NVRTC cannot open those headers ("cannot open source file cupy/complex.cuh").
# This kernel includes nothing, and the backend below only copies memory, so no CuPy header is ever needed.
_KERNEL = r"""
__device__ __forceinline__ void sub3(const float* a, const float* b, float* r) {
    r[0] = a[0] - b[0]; r[1] = a[1] - b[1]; r[2] = a[2] - b[2]; }
__device__ __forceinline__ void cross3(const float* a, const float* b, float* r) {
    r[0] = a[1] * b[2] - a[2] * b[1]; r[1] = a[2] * b[0] - a[0] * b[2]; r[2] = a[0] * b[1] - a[1] * b[0]; }
__device__ __forceinline__ float dot3(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
__device__ bool seg_tri(const float* P0, const float* P1, const float* T) {
    float d[3], e1[3], e2[3], p[3], s[3], q[3];
    sub3(P1, P0, d); sub3(T + 3, T, e1); sub3(T + 6, T, e2);
    cross3(d, e2, p);
    float det = dot3(e1, p);
    if (!(fabsf(det) > 1e-14f)) return false;
    float inv = 1.0f / det;
    sub3(P0, T, s);
    float u = dot3(s, p) * inv;
    cross3(s, e1, q);
    float v = dot3(d, q) * inv;
    float t = dot3(e2, q) * inv;
    const float eps = 1e-6f;
    return u >= -eps && v >= -eps && u + v <= 1.0f + eps && t >= 0.0f && t <= 1.0f;
}
extern "C" __global__ void tritri(const float* A, const float* B, const int* ai, const int* bi,
                                  unsigned char* out, int n) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n) return;
    const float* X = A + 9LL * ai[k];
    const float* Y = B + 9LL * bi[k];
    bool h = seg_tri(X, X + 3, Y) || seg_tri(X + 3, X + 6, Y) || seg_tri(X + 6, X, Y) ||
             seg_tri(Y, Y + 3, X) || seg_tri(Y + 3, Y + 6, X) || seg_tri(Y + 6, Y, X);
    out[k] = h ? 1 : 0;
}
"""


# Broad phase + exact test in one kernel.  The static triangles are hashed into a uniform grid once per sweep
# (on the CPU, as before); each GPU thread takes one moving triangle, visits the grid cells it covers, and
# tests it against the static triangles listed there.  Hits are appended to a pair buffer.
_GRID_KERNEL = _KERNEL.replace('extern "C" __global__ void tritri', 'extern "C" __global__ void tritri_unused') + r"""
extern "C" __global__ void grid_pairs(const float* A, const float* B, const long long* uk, const int* ust,
                                      const int* ucnt, int nU, const int* bidx, float cell,
                                      long long ox, long long oy, long long oz, int nA, int cap,
                                      int* counter, int* outA, int* outB) {
    int a = blockDim.x * blockIdx.x + threadIdx.x;
    if (a >= nA) return;
    const float* X = A + 9LL * a;
    float lo[3], hi[3];
    for (int k = 0; k < 3; k++) {
        lo[k] = fminf(X[k], fminf(X[3 + k], X[6 + k]));
        hi[k] = fmaxf(X[k], fmaxf(X[3 + k], X[6 + k]));
    }
    const float eps = 0.01f;
    long long c0[3], c1[3];
    for (int k = 0; k < 3; k++) {
        c0[k] = (long long)floorf((lo[k] - eps) / cell);
        c1[k] = (long long)floorf((hi[k] + eps) / cell);
        if (c1[k] > c0[k] + 6) c1[k] = c0[k] + 6;
    }
    for (long long cz = c0[2]; cz <= c1[2]; cz++)
    for (long long cy = c0[1]; cy <= c1[1]; cy++)
    for (long long cx = c0[0]; cx <= c1[0]; cx++) {
        long long key = ((cx + ox) * 73856093LL) ^ ((cy + oy) * 19349663LL) ^ ((cz + oz) * 83492791LL);
        int l = 0, r = nU - 1, f = -1;
        while (l <= r) {
            int m = (l + r) >> 1;
            long long v = uk[m];
            if (v == key) { f = m; break; }
            if (v < key) l = m + 1; else r = m - 1;
        }
        if (f < 0) continue;
        int s = ust[f], n = ucnt[f];
        for (int j = 0; j < n; j++) {
            int b = bidx[s + j];
            const float* Y = B + 9LL * b;
            bool ov = true;
            for (int k = 0; k < 3 && ov; k++) {
                float ylo = fminf(Y[k], fminf(Y[3 + k], Y[6 + k]));
                float yhi = fmaxf(Y[k], fmaxf(Y[3 + k], Y[6 + k]));
                if (ylo > hi[k] || yhi < lo[k]) ov = false;
            }
            if (!ov) continue;
            bool h = seg_tri(X, X + 3, Y) || seg_tri(X + 3, X + 6, Y) || seg_tri(X + 6, X, Y) ||
                     seg_tri(Y, Y + 3, X) || seg_tri(Y + 3, Y + 6, X) || seg_tri(Y + 6, Y, X);
            if (h) {
                int k = atomicAdd(counter, 1);
                if (k < cap) { outA[k] = a; outB[k] = b; }
            }
        }
    }
}
"""
GRID_MIN = 2000           # moving triangles below this: the CPU grid is quicker than the transfer
GRID_CAP = 4_000_000


class _RawBackend(_Backend):
    """GPU narrow phase with the raw kernel; only memory copies besides the kernel launch"""
    def __init__(self, cp):
        super().__init__(cp, None)
        self.cp = cp
        self.kern = cp.RawKernel(_KERNEL, "tritri")
        self.gkern = cp.RawKernel(_GRID_KERNEL, "grid_pairs")
        self.gdev = {}                                 # id(StaticSet) -> device copies of its grid
        self.gout = None

    def _launch_grid(self, args, nA):
        th = 128
        self.gkern(((nA + th - 1) // th,), (th,), args)

    def grid_pairs(self, A, stat):
        """all (a, b) with moving triangle A[a] crossing static triangle stat.B[b]; None = use the CPU"""
        cp = self.cp
        if stat.grid is None or len(A) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        hit = self.gdev.get(id(stat))
        if hit is None or hit[0]() is not stat:
            # a weak reference only: holding the StaticSet itself kept every finished sweep's static
            # triangles (a GB on a printer) alive in the worker until it hit its memory ceiling
            for k_ in [k_ for k_, h_ in self.gdev.items() if h_[0]() is None]:
                del self.gdev[k_]
            # several grids stay on the card (the static parts and each moving set in its own frame);
            # the oldest goes first
            while len(self.gdev) > 5:
                self.gdev.pop(next(iter(self.gdev)))
            bi, uk, ust, ucnt = stat.grid
            org = np.round(stat.lo / stat.cell).astype(np.int64)        # whole cells: no rounding in the shift
            centre = org * float(stat.cell)
            hit = (weakref.ref(stat), org, centre,
                   cp.asarray(np.ascontiguousarray(stat.B - centre, dtype=np.float32)),
                   cp.asarray(np.ascontiguousarray(uk, dtype=np.int64)),
                   cp.asarray(np.ascontiguousarray(ust, dtype=np.int32)),
                   cp.asarray(np.ascontiguousarray(ucnt, dtype=np.int32)),
                   cp.asarray(np.ascontiguousarray(bi, dtype=np.int32)), len(uk))
            self.gdev[id(stat)] = hit
        _, org, centre, Bd, ukd, ustd, ucntd, bid, nU = hit
        if self.gout is None:
            self.gout = (cp.zeros(1, dtype=cp.int32), cp.empty(GRID_CAP, dtype=cp.int32), cp.empty(GRID_CAP, dtype=cp.int32))
        cnt, oa, ob = self.gout
        cnt.fill(0)
        Ad = cp.asarray(np.ascontiguousarray(A - centre, dtype=np.float32))
        self._launch_grid((Ad, Bd, ukd, ustd, ucntd, np.int32(nU), bid, np.float32(stat.cell),
                           np.int64(org[0]), np.int64(org[1]), np.int64(org[2]), np.int32(len(A)),
                           np.int32(GRID_CAP), cnt, oa, ob), len(A))
        n = int(cnt.get()[0])
        if n > GRID_CAP:
            return None
        if n == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return oa[:n].get().astype(np.int64), ob[:n].get().astype(np.int64)

    def upload(self, T, centre):
        key = id(T)
        hit = self.dev.get(key)
        if hit is not None and hit[0]() is T and np.array_equal(hit[2], centre):
            return hit[1]
        if len(self.dev) > 6:
            self.dev.clear()
        D = self.cp.asarray(np.ascontiguousarray((T - centre), dtype=np.float32))
        self.dev[key] = (weakref.ref(T), D, centre)   # weak: a finished sweep's arrays must be freeable
        return D

    def narrow(self, A, B, a, b):
        cp = self.cp
        n = len(a)
        if n == 0:
            return np.zeros(0, bool)
        centre = B[b[0], 0].astype(np.float64).round(-2)
        Bd = self.upload(B, centre)
        Ad = cp.asarray(np.ascontiguousarray((A - centre), dtype=np.float32))
        ai = cp.asarray(np.ascontiguousarray(a, dtype=np.int32))
        bi = cp.asarray(np.ascontiguousarray(b, dtype=np.int32))
        out = cp.empty(n, dtype=cp.uint8)
        th = 256
        self.kern(((n + th - 1) // th,), (th,), (Ad, Bd, ai, bi, out, np.int32(n)))
        return out.get().astype(bool)


def _self_test(be):
    rng = np.random.default_rng(0)
    A = rng.random((4000, 3, 3)) * 20
    B = rng.random((4000, 3, 3)) * 20
    a = np.repeat(np.arange(200), 200)
    b = np.tile(np.arange(200), 200)
    from kinesim import tri_tri
    ref = tri_tri(A[a], B[b])
    got = be.narrow(A, B, a, b)
    return (ref != got).mean() <= 1e-3


# ------------------------------------------------------------------ rigid-body dynamics: contact forces
# One thread per candidate contact point: where is it inside the workpiece cylinder, how fast are the two
# surfaces closing, spring + damper + friction.  Sums go into acc[0:3] force, acc[3:6] torque, acc[6] |f|.
_DYN_KERNEL = r"""
extern "C" __global__ void dyn_contacts(const double* P, const double* AX, double* ign, const int* idx,
                                        int m, const double* par, double* acc) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= m) return;
    int i = idx[j];
    const double *Rg = par, *tg = par + 9, *Rn = par + 12, *tn = par + 21, *c = par + 24, *Q = par + 27,
                 *v = par + 36, *w = par + 39;
    const double Rm = par[42], Hm = par[43], kk = par[44], cd = par[45], kt = par[46], mu = par[47],
                 mur = par[48], dt = par[49], is_static = par[50];
    const double* p = P + 3LL * i;
    double pw[3], d[3], loc[3];
    for (int a = 0; a < 3; a++) pw[a] = Rg[3*a] * p[0] + Rg[3*a+1] * p[1] + Rg[3*a+2] * p[2] + tg[a];
    for (int a = 0; a < 3; a++) d[a] = pw[a] - c[a];
    for (int a = 0; a < 3; a++) loc[a] = d[0] * Q[a] + d[1] * Q[3 + a] + d[2] * Q[6 + a];
    double r = sqrt(loc[0] * loc[0] + loc[1] * loc[1]);
    bool inside = (r < Rm) && (fabs(loc[2]) < Hm / 2);
    if (!inside) { ign[i] = 0.0; return; }
    double dr = Rm - r, dtop = Hm / 2 - loc[2], dbot = loc[2] + Hm / 2;
    double depth = fmax(fmin(dr, fmin(dtop, dbot)) - ign[i], 0.0);     // beyond the overlap drawn in the CAD
    double nl[3] = {0.0, 0.0, 0.0};
    if (dr <= dtop && dr <= dbot) { double rr = fmax(r, 1e-9); nl[0] = loc[0] / rr; nl[1] = loc[1] / rr; }
    else if (dtop < dbot) nl[2] = 1.0; else nl[2] = -1.0;
    double n[3];
    for (int a = 0; a < 3; a++) n[a] = nl[0] * Q[3*a] + nl[1] * Q[3*a+1] + nl[2] * Q[3*a+2];
    double venv[3] = {0.0, 0.0, 0.0};
    if (is_static == 0.0)
        for (int a = 0; a < 3; a++) venv[a] = (Rn[3*a] * p[0] + Rn[3*a+1] * p[1] + Rn[3*a+2] * p[2] + tn[a] - pw[a]) / dt;
    double vrel[3] = { v[0] + w[1] * d[2] - w[2] * d[1] - venv[0], v[1] + w[2] * d[0] - w[0] * d[2] - venv[1],
                       v[2] + w[0] * d[1] - w[1] * d[0] - venv[2] };
    double sep = -(vrel[0] * n[0] + vrel[1] * n[1] + vrel[2] * n[2]);
    double f = fmax(0.0, kk * depth - cd * sep);
    double vt[3], va[3], vr[3], Fc[3];
    for (int a = 0; a < 3; a++) vt[a] = vrel[a] + sep * n[a];
    const double* ax = AX + 3LL * i;
    bool isr = (fabs(ax[0]) + fabs(ax[1]) + fabs(ax[2])) > 0.0;
    double s = vt[0] * ax[0] + vt[1] * ax[1] + vt[2] * ax[2];
    for (int a = 0; a < 3; a++) { double along = s * ax[a]; vr[a] = isr ? vt[a] - along : 0.0; va[a] = isr ? along : vt[a]; }
    for (int a = 0; a < 3; a++) Fc[a] = -f * n[a];
    double vn = sqrt(va[0] * va[0] + va[1] * va[1] + va[2] * va[2]);
    double ft = fmin(mu * f, kt * vn) / fmax(vn, 1e-9);
    for (int a = 0; a < 3; a++) Fc[a] -= ft * va[a];
    vn = sqrt(vr[0] * vr[0] + vr[1] * vr[1] + vr[2] * vr[2]);
    ft = fmin(mur * f, kt * vn) / fmax(vn, 1e-9);
    for (int a = 0; a < 3; a++) Fc[a] -= ft * vr[a];
    atomicAdd(acc + 0, Fc[0]); atomicAdd(acc + 1, Fc[1]); atomicAdd(acc + 2, Fc[2]);
    atomicAdd(acc + 3, d[1] * Fc[2] - d[2] * Fc[1]);
    atomicAdd(acc + 4, d[2] * Fc[0] - d[0] * Fc[2]);
    atomicAdd(acc + 5, d[0] * Fc[1] - d[1] * Fc[0]);
    atomicAdd(acc + 6, f);
}
"""


class DynGpu:
    """contact forces of the dynamics step on the GPU (see dynamics.run)"""
    def __init__(self, cp):
        self.cp = cp
        self.kern = cp.RawKernel(_DYN_KERNEL, "dyn_contacts")
        self.par = cp.zeros(64, dtype=cp.float64)
        self.acc = cp.zeros(8, dtype=cp.float64)
        self._zero = np.zeros(8)
        self.cols = {}

    def _launch(self, args, m):
        th = 128
        self.kern(((m + th - 1) // th,), (th,), args)

    def add(self, key, P, ax, ignore):
        cp = self.cp
        ig = np.zeros(len(P), np.float64) if ignore is None else np.ascontiguousarray(ignore, dtype=np.float64)
        self.cols[key] = [cp.asarray(np.ascontiguousarray(P, dtype=np.float64)),
                          cp.asarray(np.ascontiguousarray(ax, dtype=np.float64)), cp.asarray(ig), None, 0]

    def candidates(self, key, idx):
        self.cols[key][3] = self.cp.asarray(np.ascontiguousarray(idx, dtype=np.int32)) if len(idx) else None
        self.cols[key][4] = len(idx)

    def forces(self, key, par):
        """par: the 51 numbers of the kernel.  Returns (F, tau, sum|f|)."""
        P, AX, ig, idx, m = self.cols[key]
        if not m:
            return np.zeros(3), np.zeros(3), 0.0
        host = np.zeros(64)
        host[:len(par)] = par
        self.par.set(host)                              # plain copies only: no CuPy array kernels (see _KERNEL note)
        self.acc.set(self._zero)
        self._launch((P, AX, ig, idx, np.int32(m), self.par, self.acc), m)
        a = self.acc.get()
        return a[:3], a[3:6], float(a[6])


def dyn_backend():
    """a DynGpu when a CUDA card is usable (checked against the CPU formula first), else None"""
    if "dyn" in _state:
        return _state["dyn"]
    _state["dyn"] = None
    try:
        if os.environ.get("KINESIM_GPU", "1") == "0":
            return None
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        d = DynGpu(cp)
        if _dyn_self_test(d):
            _state["dyn"] = d
    except Exception as e:
        _state["dyn_why"] = f"{type(e).__name__}: {str(e)[:160]}"
    return _state["dyn"]


def _dyn_self_test(d):
    """one force evaluation on random points against the NumPy formula used by dynamics.py"""
    import dynamics
    rng = np.random.default_rng(3)
    P = (rng.random((5000, 3)) - 0.5) * 1.4
    ax = np.zeros((5000, 3))
    ax[::3] = [1.0, 0, 0]
    par = dynamics.pack_par(dynamics._rot(np.array([0.2, 0.1, 0.3]), 0.4), np.array([0.01, 0.02, 0.0]),
                            dynamics._rot(np.array([0.2, 0.1, 0.3]), 0.401), np.array([0.0101, 0.02, 0.0]),
                            np.array([0.05, 0.0, 0.02]), dynamics._rot(np.array([1.0, 0.3, 0.0]), 0.3),
                            np.array([0.1, -0.3, 0.05]), np.array([0.2, 0.1, -0.4]), 0.29, 0.9,
                            dict(k=6e4, c=250.0, kt=4e3, mu=0.25, mu_roll=0.02), 5e-4, False)
    idx = np.arange(5000)
    ref = dynamics.forces_numpy(P, ax, None, idx, par)
    d.add("_t", P, ax, None)
    d.candidates("_t", idx)
    F, tau, fs = d.forces("_t", par)
    d.cols.pop("_t", None)
    sc = max(1.0, abs(ref[2]))
    return bool(np.allclose(F, ref[0], atol=1e-6 * sc) and np.allclose(tau, ref[1], atol=1e-6 * sc) and abs(fs - ref[2]) < 1e-6 * sc)


def _grid_self_test(be):
    import mechanism
    rng = np.random.default_rng(1)
    ok = True
    for off in (0.0, 7654.321):
        A = rng.random((6000, 1, 3)) * [500, 500, 80] + (rng.random((6000, 3, 3)) - 0.5) * 25 + off
        B = rng.random((30000, 1, 3)) * [500, 500, 80] + (rng.random((30000, 3, 3)) - 0.5) * 25 + off
        S = mechanism.StaticSet(B)
        hook, mechanism.grid_hook = mechanism.grid_hook, None
        try:
            a0, b0 = mechanism.collide_grid(A, S, first=False)
        finally:
            mechanism.grid_hook = hook
        got = be.grid_pairs(A, S)
        if got is None:
            return False
        k1 = np.unique(got[0] * (len(B) + 1) + got[1])
        k0 = np.unique(a0.astype(np.int64) * (len(B) + 1) + b0)
        ok &= len(np.setxor1d(k0, k1)) <= max(2, len(k0) // 2000)       # float32 vs float64 at grazing contacts
    return bool(ok)


def enable(verbose=None):
    """try to switch mechanism.narrow to the GPU; returns the device name or 'CPU'"""
    if _state["tried"]:
        return _state["name"]
    _state["tried"] = True
    if os.environ.get("KINESIM_GPU", "1") == "0":
        _state["why"] = "KINESIM_GPU=0"
        return "CPU"
    try:
        import cupy as cp
    except Exception as e:
        _state["why"] = f"沒有安裝 CuPy（{type(e).__name__}: {str(e)[:120]}）"
        return "CPU"
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            _state["why"] = "找不到 CUDA 顯示卡"
            return "CPU"
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        # self-test against the CPU result before trusting it; raw kernel first, CuPy array code second
        errs = []
        for make in (lambda: _RawBackend(cp), lambda: _Backend(cp, cp.asnumpy)):
            try:
                be = make()
                if not _self_test(be):
                    errs.append("GPU 自我測試結果與 CPU 不一致")
                    continue
            except Exception as e:
                errs.append(f"{type(e).__name__}: {str(e)[:160]}")
                continue
            _state["grid_ok"] = False
            _state["grid_why"] = "此後端不支援"
            if hasattr(be, "grid_pairs"):
                try:                                   # broad phase on the GPU: must give the CPU's pairs exactly
                    _state["grid_ok"] = _grid_self_test(be)
                    _state["grid_why"] = "" if _state["grid_ok"] else "自我測試結果與 CPU 不一致"
                except Exception as e:
                    _state["grid_why"] = f"{type(e).__name__}: {str(e)[:160]}"
            install(be)
            _state["name"] = name + ("（粗篩＋精確比對）" if _state["grid_ok"] else "（僅精確比對；粗篩停用：" + _state["grid_why"] + "）")
            _state["why"] = ""
            return _state["name"]
        _state["why"] = "CUDA 初始化失敗（" + "；".join(errs) + "）"
        return "CPU"
    except Exception as e:
        _state["why"] = f"CUDA 初始化失敗（{type(e).__name__}: {str(e)[:160]}）"
        return "CPU"


def why():
    """reason the GPU is not used ('' when it is)"""
    return _state["why"]


def install(backend):
    import mechanism
    import threading
    cpu = mechanism.narrow.__wrapped__ if hasattr(mechanism.narrow, "__wrapped__") else mechanism.narrow
    lock = threading.Lock()          # the two travel directions of a sweep may run in two threads; the
                                     # backend reuses its device buffers

    def narrow(A, B, a, b):
        if len(a) < MIN_BATCH:
            return cpu(A, B, a, b)
        with lock:
            return backend.narrow(A, B, a, b)
    narrow.__wrapped__ = cpu
    mechanism.narrow = narrow
    gp = getattr(backend, "grid_pairs", None) if _state.get("grid_ok", True) else None
    if gp is not None:
        def grid_hook(A, stat):
            with lock:
                return gp(A, stat)
        mechanism.grid_hook = grid_hook
    else:
        mechanism.grid_hook = None
