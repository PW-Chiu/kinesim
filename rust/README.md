# KineSim Rust core (`ks_core`)

Most of the time of an analysis goes into a few inner loops. `ks_core` runs them in Rust:

- the sweeps: the collision grid, the exact triangle tests, splitting triangles, moving triangles to a new
  pose and taking their bounds
- mechanism recognition: cutting parts with a plane (cam outlines) and point-to-triangle distances
- the previews: positions along the conveyor route (line flow) and the contact forces of the work-cycle
  simulation

The rules that recognise mechanisms stay in Python.

## Same answers, to the last bit

Every Rust function gives the same result as the NumPy code it replaces, bit for bit:

- **Same formulas, same order of operations.** NumPy's three-term row dot product (`einsum`) adds as
  `(x0 + x2) + x1`, so the Rust code does too. The rigid transform (`T @ R.T`) goes through OpenBLAS,
  which computes `fma(x2, r2, fma(x1, r1, x0 * r0))`, so the Rust code uses the same fused multiply-adds.
  This needs a CPU with hardware FMA: MinGW's software `fma()` rounds twice, and its results differ.
- **Same candidate chunks, in the same order.** The collision grid yields its candidate pairs in exactly
  the chunks the Python generator made. The early exit (`first=True`) therefore stops at the same place,
  and the exclusion rules, which stay in Python, are called with the same pairs.
- **Threads never change a result.** Every parallel loop keeps the sequential output order. A sorted
  grid table sorts on (key, position), which gives the order of a stable sort.

`native.py` loads the module and runs a self-test against NumPy on awkward triangle pairs: coplanar,
grazing, degenerate, exact grid points. If any answer differs, the module is not used and the program
runs the original Python code. This could happen with another NumPy build or another CPU.
`KINESIM_NATIVE=0` turns the module off, and `KINESIM_THREADS=n` fixes the number of threads.

## Build

```
rust\ks_core\build.bat        (or rust/ks_core/build.sh in Git Bash)
```

You need Rust (rustup, toolchain `stable-x86_64-pc-windows-gnu`) and the app's Python in
`dist\KineSim\python`. The script copies the result to `ks_core.pyd`, next to the Python sources.
`build_windows.bat` builds the module when Rust is installed. Otherwise it packages the existing
`ks_core.pyd`.

## Tests

| Script | Compares |
|---|---|
| `tests/test_kernels.py [job]` | triangle-pair tests (`tri_tri`, `penetrating`, `crossing_depth`) on 3.2 M random, borderline and real pairs |
| `tests/test_collide.py` | `collide_grid` in 64 configurations: the pairs found and every call of the exclusion filters |
| `tests/test_xform.py [job]` | `subdivide` and triangle bounds, including all triangles of a real model |
| `tests/test_route.py` | positions along a conveyor route (`lineflow.Route.project`) |
| `tests/test_forces.py [job n]` | work-cycle contact forces; with a job, every call of n stations' simulations |
| `tests/test_section.py [job]` | plane cuts of parts (`cams.section`); with a job, every call of a recognition run |
| `tests/test_pt_tri.py [job]` | point-to-triangle distances (`analyze_layout._pt_tri`), same |
| `tests/sweep_bench.py job ref.pkl 11,1` | the full records of chosen mechanisms against a reference run, with timing |
| `tests/run_pipeline.py` + `tests/compare_jobs.py` | the whole app job (every result file) of two code versions |
