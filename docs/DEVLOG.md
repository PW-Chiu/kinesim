# Development log

**English** | [繁體中文](DEVLOG.zh-TW.md)

Newest first. Version numbers are the GitHub releases (from v1.0.0); the internal development version is given in brackets.

---

## v1.6.0 (internal v41.0) — 2026-12-19: Rust core, faster analysis

The inner loops of mechanism recognition, the motion sweeps and the previews now run in Rust. The results are the same as v1.5.0, to the last bit; an analysis takes a third to a half of the time.

- **Rust core (new, `native.py`, `rust/ks_core/`):**
  - sweeps: the collision grid, the exact triangle tests, splitting triangles, moving triangles to a pose and taking their bounds;
  - recognition: cutting parts with a plane (cam outlines) and point-to-triangle distances;
  - previews: positions along the conveyor route (line flow) and the contact forces of the work-cycle simulation;
  - the rules that recognise mechanisms stay in Python.
- **Same answers:** every Rust function uses the same formulas in the same order of operations as the NumPy code, threads never change a result, and a self-test at start-up compares it with NumPy. If anything differs, or the CPU has no FMA instructions, the original Python code runs. `KINESIM_NATIVE=0` turns the core off.
- **Checked against v1.5.0:**
  - five models (public filling lines B and E3, P1, trident, a customer line): all 19 result files of each are the same. The one exception: in E3 the faster code gets further within the 300 s sweep time limit; without the limit both versions give the same 114 records;
  - every call of real runs, computed both ways: 103,443 contact-force calls, 3,524 plane cuts, 13,478 distance queries; none differs;
  - benchmark: 360/360 pass, the same results as the pure Python code.
- **Speed (whole analysis, CPU only):** customer line 710 s → 242 s; E3 1356 s → 697 s (recognition 267 s → 32 s); P1 68 s → 30 s; trident 290 s → 161 s; B 13 s → 8 s; benchmark 423 s → 207 s.
- **Build:** `build_windows.bat` builds the core when Rust is installed, otherwise it packages the built `ks_core.pyd` from the repository.
- **Limits:** the GPU path is unchanged and was not tested again. The core is built for 64-bit Windows only; on other systems the Python code runs.
- Cached analyses stay valid (analysis version unchanged).

---

## v1.5.0 (internal v40.0) — 2026-12-10: presentation page, fix suggestions

KineSim can now make a presentation page of the line running: one HTML file to send to anyone, which also plays on an old computer and over a slow connection. The workpiece simulation goes on past a problem, suggests a fix for it, and can run the line again with the fix in place.

- **Presentation page (new, `showcase.py`, `lod.py`, `viewer/showcase.html`):**
  - "🎬 Presentation Page" records the line running (workpiece simulation, line flow or all drives) and writes one HTML file that opens with a double click, without internet. It can be turned and zoomed, has a timeline, changeable materials, screenshots and video recording;
  - the file arrives in order: a picture, a light model with the motion, then a detailed model. Playback starts once the light model is there, and a broken download after that does no harm;
  - the light model is simplified by edge collapse within a small distance. On large lines, parts that cannot be seen from outside (bearings inside rollers) are left out of it;
  - the page aims at 60 pictures per second and adjusts its own quality; without a usable graphics card it draws on the processor. The control bar shows the current rate;
  - measured on a public filling line (model B), in a desktop browser without graphics acceleration: 0.9 MB, about 60 pictures per second; at 250 kbit/s the picture shows after 1.5 s and playback starts after 14 s.
- **Workpiece simulation:**
  - a problem no longer ends the run: skip it and go on (by hand or automatically), with a list of everything found at the end;
  - fix suggestions: rollers to add in a gap, the shortest move for a part in the way, how far to move a station that sets the workpiece down off the middle (the amount can be edited). They are shown in green and can be applied for a new run; the STEP file is not changed;
  - the workpiece is chosen from what is drawn on the line; a pallet with four drums and a bottle are new types; it can come in from either end;
  - works on belt and chain lines too, not only on rollers;
  - at a tipping station the workpiece slides by gravity and friction; free-turning rollers and wheels do not block it.
- **Re-analyse:** a "↻" button analyses a file again with the current version, and results made by an older version say so. Manual corrections are kept.
- **Line flow:** moves smoothly (it jumped from one stored frame to the next, 0.2 s apart); the entry end can be changed; hidden on roller lines, where the workpiece simulation does the job.
- **Fixes:**
  - a cylinder's rod-end clevis read as two flat faces is now its pin, so lifters driven through one move again;
  - a line drawn with another axis than Y up (model B) is shown upright; left-over caps no longer hang in the air.
- **Benchmark:** 360/360 pass.
- **Limits:** the presentation page's own controls are in Chinese only. It has not been tried on a real phone or with a graphics card yet. It shows the motion, not the findings of the check.
- Cached analyses are redone once after the update (analysis version 51).

---

## v1.4.1 (internal v39.1) — 2026-12-09: line flow, cylinder rods fused into their mount

Bottles can now be run along a filling line: KineSim finds the conveyor route and the stations by itself, runs the bottles through them and checks for collisions on the way. A cylinder whose rod ends inside the same part its body is mounted on is cut free, so it can move.

- **Line flow (new, `lineflow.py`):**
  - the workpiece drawn most often (bottles) gives the route: the drawn bottles joined in order, stretched along the conveyor under them; the flow goes from the bare bottles to the capped ones;
  - stations: every cylinder that reaches into the bottles' path at one end of its stroke and leaves it at the other. Thin ones between two bottles are gates (the downstream one stops the bottles, the upstream one holds the next ones back); the others work on the bottles (clamp, push, press; a rotary unit on a slide turns after the slide is down);
  - the run: bottles fed at the drawn spacing, each station going fill → hold → work → release. Assumed times (conveyor 150 mm/s, 0.5 s per stroke, 1 s per turn, 1 s dwell) are stated with the result;
  - checks: fixed parts reaching into the bottles' path, a cylinder still in the way after it retracts by its whole model stroke, a cylinder closing on a bottle, cylinders of one station hitting each other;
  - 3D view: a "▶ Line Flow" button plays the run; the findings are listed, and clicking a timed one jumps there.
- **Cylinder rod ending inside its own mount:** when the rod tip sits inside the same solid the body is mounted on (a locator fork drawn in one piece with its holder), that solid is cut along the stroke, at a face square to or along the stroke that leaves a piece touching only the rod and the workpieces. The piece then rides on the rod.
- **Fixes:**
  - a cylinder's stroke is read from the cylinder's own parts first (a group holding two cylinders could take the other one's stroke);
  - a rack-and-pinion rotary unit counts as powered;
  - in the viewer, a unit riding on a cylinder (the capper's rotary head on its slide) plays after it: first down, then turning.
- **Model B (public filling line):** 3 stations found (filling with 4 places, cap placing, capping). All six gate cylinders are still 14–18 mm in the bottles' path when fully retracted: their bodies sit 2 mm from the bottle edge.
- **Benchmark:** 360/360 pass; the production-line model gives the same 116 results as before.
- Cached analyses are redone once after the update (analysis version 50).

---

## v1.4.0 (internal v39.0) — 2026-12-09: air cylinders, filling machines

Air cylinders are now known by model number or by shape, with their real stroke. The work was then tested on two public filling-machine models: a CATIA line with Festo cylinders, and a student capping machine.

- **Air cylinders:**
  - model numbers of AirTAC, CKD, Festo and some SMC series, both naming styles (`SC63X300S`, `SCA2-00-63B-300`, `DSBC-50-50-PPSA`); plain, guided (twin rod) and slide-table cylinders;
  - without a model number, a rod in a blind bore that comes out of the body at one end only is a cylinder;
  - the stroke window stands on the piston: back until it meets the rear cover, out until it meets the front cover. With a model number the catalogue stroke is used from there; with neither a name nor a piston it is an estimate, marked as one;
  - a slide table's own end stops are now seen (only round fits of a cylinder are left out of the collision test).
- **Reading STEP files:**
  - CATIA AP203 files (their parts were not read at all);
  - surfaces of linear extrusion and of revolution, written as the exact NURBS surface;
  - solids with voids (their outer shell);
  - in a CATIA file, solids of one part lying 10 mm or more apart are cut into separate bodies (CATIA writes whole sub-assemblies as one part).
- **Filling lines:**
  - bottles, jars, cans and vials (瓶, 罐, Turkish şişe) are workpieces; on a line with bottles, so are caps and lids;
  - parts on a cylinder's rod end that touch only the rod (a lock nut, a push head, a gripper on its adapter plate) ride with the rod;
  - a loose part is never attached to a workpiece, and a floating bracket with a whole cylinder hangs on by the bracket, so the cylinder keeps its stroke;
  - a slide counts as a cylinder stroke only when the cylinder is at that contact, not anywhere in the group;
  - a motor's rotor running through a "board" housing is not soldered to it.
- **Benchmark:** 360/360 pass (312 before, plus 48 cylinder cases: rod, rod drawn without a piston, guided, slide table; AirTAC / CKD model numbers or none). The 2,130-part production-line model gives the same 116 results as before.
- **Limit:** a frame drawn floating (a gap to its base and no contact) cannot be placed; KineSim treats it as movable.
- Cached analyses are redone once after the update (geometry and analysis versions bumped).

---

## v1.3.0 (internal v38.0) — 2026-12-08: cams

A cam turning on a pin and its follower are now recognised as a cam pair. Before, their line contact was read as two parts resting on each other, and R8 bolted the follower to the cam.

- **Cam pairs:**
  - eccentric (round) cams and free-outline cams (a B-spline side face, as CAD writes any non-round cam);
  - flat-faced, roller and point followers;
  - the follower stays in touch along the contact normal; the contact point and normal are recomputed from the shapes at every pose, so the follower follows the real outline, not the mesh facets.
- **B-spline faces (all files, not only cams):**
  - a closed B-spline face whose boundary starts on its seam is no longer collapsed into a sliver;
  - tight bends are cut finer (each facet turns at most 7.5°), so contacts there are found. On a 2,129-part production-line model this adds 19 % triangles and finds no false cam pair.
- **Benchmark:** 312/312 pass (168 before, plus 144 cam cases: eccentric and free-outline, flat and roller followers). Free-outline cam error is below 1e-4 mm.
- Cached analyses are redone once after the update (geometry and analysis versions bumped).

---

## v1.2.2 (internal v37.1) — 2026-12-08: lead screw benchmark, Chinese names in STEP files

The benchmark has a new mechanism, a lead screw table: a screw turning in two end bosses of the frame and a carriage on two guide rods carrying the nut. The reference answer is travel = lead × turns. It found three problems:

- **Part names:** names written as `\X2\` escapes (the way CAD programs write non-ASCII names) lost every Chinese character when the STEP file was read. Rules that rely on Chinese names did not see them in such files.
- **Lead screws:**
  - R6 could fuse a lead screw to the frame: its bosses and the carriage's nut close the loop only together, so the first fit looked like a press fit. The lead screw step now decides both (bosses: revolute, nut: screw pair);
  - when the guide rods are drawn as part of the frame, R11 no longer reads the screw holes of carriage and frame as a missing pin.
- **Benchmark:** 168/168 pass (156 before, plus 12 lead screw cases). The benchmark's STEP writer no longer depends on the computer's locale.

---

## v1.2.1 (internal v37.0) — 2026-12-05: 3D printers, faster sweeps

Tested on two open-source 3D printers (a Voron-style Trident and an Ender 3 NG, about 4,600 parts). The big one took 45 minutes before and about 4–6 minutes now.

- **Speed:**
  - the mobility solve is split into independent chains (one big SVD became many small ones);
  - the interference broad phase only looks at overlapping boxes;
  - a long thin triangle no longer holds up a GPU launch;
  - a curved STEP edge keeps only the points it needs (a 1 mm SMD resistor had 12,000 triangles);
  - finished sweeps release their GPU memory;
  - a sweep that would take very long stops at a time budget and says how far it got.
- **Progress page:** shows what each core is sweeping right now and for how long.
- **Recognition:**
  - a hinge needs a bearing in the stack or two hinge leaves, so a door screwed to the frame by its hinge stays a door;
  - belt clamps, tensioners and belt guards are no longer read as belts;
  - belt paths are sampled over the whole belt surface, not just its vertices;
  - electronic parts on a circuit board (SMD parts, headers, pins) are soldered to the board instead of each becoming a mechanism (335 sweeps down to 120 on the printer);
  - a guide rod held at its ends is part of the frame, so the toolhead no longer rocks about a single rod;
  - a lead-screw nut drives the motion instead of being bolted to the screw;
  - a bearing spinning alone between a pulley and its shaft is not swept as a separate motion;
  - a belt that carries a carriage but whose motor is not in the file is presumed motor-driven (like a lead screw without a motor), so the printer's X / Y run under **Cycle All Drives**.
- **3D view:**
  - **Explode View** works again when the file has manual corrections (it did nothing before) and while picking parts;
  - manual parts (doors, lids) have a hand marker;
  - a door left open stays open while parts are picked behind it;
  - in the flow simulation the workpiece rests on the roller tops and falls when they drop away.
- **App:**
  - the language choice is kept in a settings file, because the desktop window gets a new address at every start;
  - closing the window also stops an analysis still running in the background;
  - the version is shown bottom right.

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
