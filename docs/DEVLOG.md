# Development log

**English** | [繁體中文](DEVLOG.zh-TW.md)

Newest first. Version numbers are the GitHub releases (from v1.0.0); the internal development version is given in brackets.

---

## v1.2.0 (internal v36.9) — 2026-12-04: clearer pages (dashboard layout)

The layout was discussed with Gemini, three directions were mocked up (`docs/design/ui-options.html`), and the dashboard option (B) was chosen.

- **Four statuses, renamed and explained:** External Collision (red), Workpiece Contact (orange), Internal Stop (yellow), Clear (green). Each comes with a one-line definition and what to do about it.
- **3D view:**
  - dark toolbar;
  - four status tiles with counts, which act as filters;
  - mechanism list on the left, with problems first and clear items folded away;
  - details of the selected mechanism on the right, so the pop-up window is now optional;
  - both columns fold away, and **3D Only** shows just the model;
  - the X / Y / Z axis widget stays in the top-right corner;
  - a one-line banner says what to look at first.
- **No accidental moves:** a part must be selected (click) before it can be dragged; dragging anything else turns the view.
- **Markers:** the hand icon is gone, and only the items requiring attention get a dot by default (issues / all / off). Manual mechanisms are labelled "Manual / Free" in the list and details instead.
- **Simulate Flow** only appears when the model has conveyor rollers (for example, it is hidden for a 3D printer).
- **Home page:** two columns. Each finished check is a tile with one big number (external collisions, or a green check), and running checks show their progress.
- **Progress page:** five step segments with a bar for the current step, a large percentage, the elapsed time and the estimated time left.
- **Translation:** the 3D view, the analysis notes and the technical log are now translated into English as well (CAD part names stay as they are).

---

## v1.1.0 (internal v36.8) — 2026-12-04: bilingual

- **GitHub docs** (README, development log, benchmark notes) are now in English and Chinese. English is the default, and a switch link sits at the top of each file.
- **App pages:** the home page and the progress page have a **中文 / English** button.
  - English is the default; the choice is stored in the browser and shared by both pages.
  - Stage names and failure messages are translated as well.
  - The detailed analysis log and the 3D preview are still in Chinese; translating them is the next step.
- **Desktop window:** the title is now simply "KineSim".

---

## v1.0.0 (internal v36.7) — 2026-12-02: first public release

This is the first release on GitHub, with everything built so far.

### Highlights
**Speed**
- **Closed-form motion:** fixed-ratio mechanisms are solved in closed form (product of exponentials) instead of step-by-step integration. Each solution is checked by its loop residual and a twist comparison; if the check fails, KineSim falls back to numerical integration.
- **Vectorised joint-rate rows.**
- **Merged interference queries:**
  - bodies in the same pose share one query;
  - a translation only shifts the bounding boxes;
  - moving-vs-moving checks run in the frame of the larger set, with a cached spatial index.
- **Both directions in parallel:** the + and − directions are swept in two threads. The GPU is locked between them, and up to 6 GPU devices are cached.
- **Smaller contacts.pkl:** stored as float32/int32.
- **Large mechanisms (900 bodies):**
  - the rest null space is cached;
  - only the moving bodies and their boundary are kept (welded with a `W` joint);
  - motion tracks store moving bodies only;
  - per-worker memory is estimated from the largest mechanism.
- **Measured:** a 3D-printer assembly went from 1481 s to about 300–380 s, and a production-line assembly from 501 s to 462 s.

**Correctness**
- **Motion prediction rewritten:** only parts driven by a motor or cylinder move (`actuation.py`).
- **Named linear rails (MGN12 etc.):** some carriage parts sit inside the rail at rest, such as seals and end caps. For these parts, every rail face counts as guide surface except the two end faces, including the walls of the mounting holes in the rail top. One axis used to stop falsely at −80.6 mm against the rail; it now correctly reaches −122.5 mm.

**Verification**
- Benchmark: 156/156 pass, and interference-limit error is at most 0.072.

---

## Earlier history (prototype stage, summary)

### Prototype 1: STL input, automatic joint detection
- **Input:** one STL per part, kept in assembly coordinates.
- **What `kinesim.py` does:**
  - finds the contacts;
  - computes degrees of freedom with screw theory;
  - sweeps step by step to find interference and "sliding off the guide".
- **Limits:**
  - closed loops were detected but not solved;
  - gears and cams were not handled;
  - only one joint was swept at a time.

### Prototype 2: AI hypothesis layer
When the rules cannot resolve a structure:
1. `evidence.py` builds an evidence packet.
2. A hypothesis comes from a built-in strategy or an LLM prompt template (`ai_layer.PROMPT`).
3. The solver verifies the hypothesis, and it is adopted only if it passes.

Built-in strategies:
- Multi-pose inference, for a mechanism drawn twice in two poses in the CAD model: `keyframes.py`
- Design reuse: `reuse.py`
- Rollers inferred from names and rotationally symmetric geometry (an experiment script for one specific model; not included in the repository)

### Direct STEP reading and design-intent rules
KineSim has its own STEP parser and B-Rep tessellator, with no CAD library. Design-intent rules:

- R1 Screws / nuts / retaining rings lock the parts they touch
- R2 A contact with zero degrees of freedom = rigid joint
- R3 Bearing inner/outer ring fits = press fit; the bearing itself provides the rotation
- R4 Cylinder barrel ↔ piston rod = stroke
- R5 A rotation candidate without motion semantics is kept and marked "to be confirmed"
- R6 A cylindrical joint inside a closed loop = actuator / guide rod; only one at the end of a chain is a press fit
- R7 A rotation coaxial with a stroke = rod-end thread
- R8 Machine parts lying flat against each other = bolted (bolts not drawn)
- R9 A rotationally symmetric, small idle part = washer, fixed
- R10 Other contacts between a pair of bearings = incidental contact
- R11 Coaxial holes of the same size = assumed pin, left out of the CAD model; several such holes = bolt holes = fixed
- R12 Coaxial connector: rotationally symmetric and connected to two or more parts
- R13 Duplicate revolute joints are removed

Workpieces (drums etc.) are not part of the mechanism; when clamped, they act as a load.

### Desktop app and acceleration
- **Windows desktop window (WebView2):** a portable Python with a small launcher, so CuPy works normally.
- **Multi-core:** the number of processes is chosen automatically from the CPU and memory.
- **GPU exact collision:** the GPU checks itself at start-up and falls back to the CPU if its results disagree.
- **Part fingerprints:** when a file is revised, unchanged contacts, sweeps and work cycles are reused.

### Solver benchmark
The benchmark generates and grades its own cases: four-bar, slider-crank, hinge with stop, slide with stop, and cylinder lever. The fixes found along the way are listed in [bench/README.md](../bench/README.md).
