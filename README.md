# KineSim — motion and interference analysis straight from STEP assemblies

**English** | [繁體中文](README.zh-TW.md)

> Work in progress. This repository is also my development log: every release is written up in [docs/DEVLOG.md](docs/DEVLOG.md).

Drop a STEP assembly in. KineSim then:

1. Reads the STEP file and meshes every part, using its own STEP parser and B-Rep tessellator (no CAD kernel).
2. Finds the contacts between parts. Design-intent rules then decide which contacts are fixed and which form revolute, prismatic or cylindrical joints.
3. Assembles the mechanisms, including closed loops and couplings through belts, lead screws and gears, and computes their mobility with screw theory.
4. Works out which motions are actually driven: only parts moved by a motor or a cylinder move.
5. Sweeps every driven motion over its full range, with triangle-level collision checks. It reports interference, mechanical limits and contact with the workpiece.
6. Shows the result in 3D in a desktop window. Click a marker to play that mechanism's motion.

**Everything is computed locally.** No commercial CAD software, no geometry kernel (OpenCASCADE etc.), no external API or cloud service.
It uses only numpy / scipy / matplotlib, plus the optional CuPy (NVIDIA GPU acceleration) and pywebview (desktop window).
Your models and data never leave your computer.

---

## Installation

### Requirements
- Windows 10 / 11 (64-bit).
  - The desktop window is fully tested only on Windows.
  - On macOS and Linux, you can run the engine and the command line from source.
- 8 GB of RAM or more; 16 GB is recommended for large assemblies.
- Optional: an NVIDIA GPU (driver 525 or newer) for GPU collision checks. Without one, everything runs on the CPU with identical results.
- If the window stays blank, install the Microsoft Edge WebView2 Runtime (free from Microsoft).
- A CPU with FMA instructions (Intel / AMD from about 2013 on) for the fast Rust core. Without one, the same Python code runs, slower, with identical results.

### Option 1: portable KineSim.exe (recommended)
You do not need Python installed beforehand, but you need an internet connection.

```powershell
git clone https://github.com/PW-Chiu/kinesim.git
cd kinesim
.\build_windows.bat
```

`build_windows.bat`:
1. Downloads the official portable Python 3.12 from NuGet into `dist\KineSim\python` (nothing is installed system-wide).
2. Installs numpy, scipy, matplotlib and pywebview. If it finds an NVIDIA GPU, it also installs CuPy.
3. Copies the program to `dist\KineSim\app`, together with the Rust core `ks_core.pyd`. If Rust is installed, it builds the core first (see [rust/README.md](rust/README.md)); otherwise it uses the built copy in the repository.
4. Builds the launcher `dist\KineSim\KineSim.exe`.

Then double-click `dist\KineSim\KineSim.exe`. You can copy the whole `dist\KineSim` folder to another Windows PC and run it there.
If nothing happens, run `KineSim_debug.bat` in the same folder to see the error messages.

> Why not freeze everything into one exe with PyInstaller? CuPy compiles GPU code at run time, and a frozen app often misses the DLLs and headers it needs.
> KineSim therefore ships a complete Python plus a tiny launcher, so CuPy behaves exactly as after a normal `pip install`.

### Option 2: run from source
You need Python 3.10 or newer from python.org; tick *Add python.exe to PATH* when installing.

```powershell
.\run_windows.bat
```
On first start it creates `.venv` and installs the packages. To install by hand:

```bash
python -m venv .venv
.venv\Scripts\activate           # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install "cupy-cuda12x[ctk]"  # optional: NVIDIA GPU
python desktop.py                # desktop window
```

---

## Usage

### Desktop app
The interface is in English by default. The **中文 / English** button in the top-right corner switches the language, and the app remembers your choice.

Drop a `.step` / `.stp` assembly onto the home page, or click **Browse File**. The check runs automatically: a five-step progress page shows where it is, then the 3D view opens. Each finished check appears on the home page as a tile with its answer in one number (external collisions, or a green check).

Every moving mechanism gets one of four statuses:

| Colour | Status | Meaning |
|---|---|---|
| Red | External Collision | Hits a fixed frame or another mechanism. Design fix required. |
| Orange | Workpiece Contact | Touches the conveyed or gripped product (normal for grippers and pushers; check the rest). |
| Yellow | Internal Stop | Stops against its own stopper or cylinder end. Verify the stop position. |
| Green | Clear | Moves across the full checked range without hitting anything. |

The 3D view has three columns:
- **Top:** four status tiles with counts. Click a tile to show only that status; click it again to show everything.
- **Left:** the mechanism list, with the items requiring attention first and the clear ones folded away.
- **Middle:** the 3D model, with an X / Y / Z axis widget in the top-right corner.
- **Right:** the details of the selected mechanism (motion type, drive, total travel, collision-free travel, what it collides with).

Both side columns fold away, and **⛶ 3D Only** folds both.

- **Select, then drag:** click a part (or a list item) to select it; only the selected part can be dragged along its motion. Dragging anywhere else turns the view, so an accidental drag never moves a part.
- **Status markers:** by default only the items requiring attention get a dot in 3D. The marker button switches between *issues / all / off*.
- **▶ Cycle All Drives** moves every powered mechanism back and forth. **▶ Simulate Flow** sends a virtual workpiece along the conveyor (rollers, belt or chain). Problems on the way can be skipped, and many come with a suggested fix that can be applied for a new run.
- **🎬 Presentation Page** records the line running and makes one HTML file to show others. It opens in a browser without internet and adjusts itself to slow computers and connections.
- **↻** (re-analyse) runs the check again with the current version of the program; manual corrections are kept.
- If you analyse a new revision of the same file, unchanged parts and mechanisms reuse the earlier results. Parts are matched by a fingerprint of their shape and position.

### Command line
```bash
python run_step.py assembly.step work/                                  # parse -> mesh -> contacts -> mechanisms, results in work/
python run_step.py assembly.step work/ --sweep 5:0 --step 3 --range 150  # sweep joint 0 of mechanism 5
python app.py                                                           # browser version at http://localhost:8080
```

### Manual corrections (overrides.json)
Put an `overrides.json` file in the job folder to tell KineSim design intent it cannot infer, for example:
```json
{
  "workpiece": ["drum"],
  "not_workpiece": ["roller"],
  "ignore_pairs": [[387, 388]]
}
```
`ignore_pairs` lists part pairs whose collisions do not count, for example seals drawn overlapping in CAD.

### Environment variables
| Variable | Effect |
|---|---|
| `KINESIM_WORKERS=6` | Number of worker processes (by default chosen from CPU cores and free memory) |
| `KINESIM_GPU=0` | Force CPU only |
| `KINESIM_JOBS=path` | Folder where analyses are stored |
| `KINESIM_NATIVE=0` | Do not use the Rust core (same results, slower) |
| `KINESIM_THREADS=n` | Number of threads of the Rust core per process |

---

## How it works (in short)

- **Contacts → degrees of freedom.** Every contact point (p, n) gives one constraint, n·(v + ω×p) = 0. Stacking these constraints into a matrix and taking its SVD gives the null space, which is the allowed relative motion: revolute, prismatic, cylindrical, planar, spherical or fixed. This is screw theory, so no training data is needed.
- **Design-intent rules.** These rules handle contacts that could move geometrically but do not move by design. Examples:
  - screws clamp the parts they hold;
  - bearings are press-fitted;
  - a cylinder barrel and its rod form a stroke: known by the model number (AirTAC, CKD, Festo and some SMC series; plain, guided and slide-table cylinders) or, without one, by its shape (a rod in a blind bore). The stroke comes from the model number, else from where the piston can go in the bore, else an estimate marked as one;
  - coaxial holes of the same size mean a pin left out of the CAD model;
  - parts lying flat against each other are bolted together.

  The full list is in [docs/DEVLOG.md](docs/DEVLOG.md).
- **Actuation.** Mobility only says what *can* move. Motion is propagated from motors and cylinders through belts, lead screws, gears and linkages, and only the parts that are actually driven move.
- **Motion solving.**
  - Fixed-ratio mechanisms are solved in closed form with the product of exponentials.
  - Everything else uses midpoint integration with Newton drift correction.
  - Closed loops are solved together.
- **Interference.** Collision checks are triangle-vs-triangle on an acceleration grid. When a hit is found, the limit is bisected down to about 0.01 mm / 0.01°.
  - Bodies in the same pose are queried together.
  - A moving body is queried in its own frame against a cached spatial index of the static ones.
  - The exact test can run on the GPU.
- **Surfaces that touch by design are not hits.** These include faces sliding along a guide, faces turning on a shaft, and carriage seals wrapped around a named linear rail (MGN12, HGR20…).

## Code layout

| File | Contents |
|---|---|
| `step_reader.py` | STEP (ISO 10303-21) parser, assembly tree, placements |
| `step_mesh.py` | B-Rep tessellator: plane / cylinder / cone / sphere / torus / NURBS / surfaces of extrusion and revolution, with trimming |
| `layout.py`, `analyze_layout.py` | Contact detection, design-intent rules, rigid groups, joints |
| `fasteners.py`, `multibody.py`, `workpiece.py` | Screws and nuts, parts made of several solids, workpiece detection |
| `mechanism.py` | Joint constraints, global mobility, grid-accelerated collision |
| `belts.py`, `dragchains.py` | Belt coupling, drag-chain display |
| `actuation.py` | Actuation: which motions are really driven |
| `assess.py` | Overall assessment: choosing drivers, sweeps, result summary |
| `simulate.py` | Motion sweep and interference core |
| `parallel.py`, `gpu.py` | Multi-core and GPU (CuPy) acceleration |
| `native.py`, `rust/ks_core/` | Rust core for the inner loops (collision, plane cuts, distances, line flow, forces), bit for bit the same as the NumPy code |
| `fingerprint.py` | Part fingerprints: reuse unchanged results across revisions |
| `cycle.py`, `dynamics.py` | Work cycles, rigid-body dynamics of the workpiece (gravity, friction) |
| `viewer_export.py`, `viewer/index.html` | 3D preview data and the web viewer |
| `lineflow.py` | Line flow: bottles through the stations of a filling line |
| `showcase.py`, `lod.py`, `viewer/showcase.html` | Presentation page, mesh simplification |
| `app.py`, `desktop.py`, `launcher.py` | Analysis pipeline and pages, desktop window, exe launcher |
| `bench/` | Self-generating, self-grading solver benchmark |
| `kinesim.py`, `keyframes.py`, `reuse.py`, `ai_layer.py`, … | Early prototypes: STL input, multi-pose inference, design reuse, AI hypothesis layer |

## Tests

```bash
python bench/run_bench.py four_bar,slider_crank,hinge_stop,slider_stop,cylinder_lever,lead_screw,cam_follower,cam_roller,cam_profile,cam_profile_roller,cylinder 3
```
Each case works like this:
1. The benchmark generates a mechanism.
2. It writes the mechanism as a real STEP file.
3. The STEP file runs through the full pipeline.
4. The result is compared with the closed-form answer:
   - four-bar: Freudenstein equation;
   - slider-crank: closed-form solution;
   - stop blocks: contact angle;
   - cylinder lever: law of cosines;
   - lead screw table: travel = lead × turns;
   - eccentric cam with flat or roller follower: closed-form lift;
   - free-outline (B-spline) cam with flat or roller follower: lift from the exact B-spline curve;
   - air cylinders (rod, rod drawn without a piston, guided, slide table; AirTAC / CKD model numbers or none): travel window, where the stroke came from, and whether it is seen as driven.

Each run randomizes the size, overall rotation, part origins, clearance, how pins are drawn, and whether part names are meaningful.

The Rust core has its own tests, which compare it with the Python code: see [rust/README.md](rust/README.md).

Current result: **360 / 360 cases pass**. Kinematic error is below 1e-8 (below 1e-4 mm for free-outline cams), and interference-limit error is at most 0.072 mm / °. See [bench/README.md](bench/README.md).

## Current limitations
- KineSim is still in development, and the rules are still being tuned. Treat the results as guidance, and check by hand any joint marked "to be confirmed".
- A contact constrains both ways, so geometry alone cannot tell "resting on" from "clamped". Workpiece names or manual corrections settle that. Parts named as drums, bottles, jars, cans or vials (桶, 瓶, 罐, Turkish şişe) are workpieces; on a line with bottles, caps and lids are too.
- A part of the model drawn floating (a frame with a gap to its base and no contact at all) cannot be placed: KineSim treats it as movable.
- Cams: disk cams turning on a pin are handled, both eccentric (round) and free-outline (B-spline side face), with flat, roller or point followers. Grooved (face) cams, barrel cams and cams drawn as many small faces are not recognised yet. Gears are handled with fixed ratios only.
- The desktop window is fully tested only on Windows.

## License
[Apache License 2.0](LICENSE)
