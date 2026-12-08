# Solver benchmark (self-generating, self-grading)

**English** | [繁體中文](README.zh-TW.md)

```bash
python bench/run_bench.py four_bar,slider_crank,hinge_stop,slider_stop,cylinder_lever,lead_screw,cam_follower,cam_roller,cam_profile,cam_profile_roller 3   # 312 cases
# results go to bench/out/ (set KINESIM_BENCH_DIR to change it)
```
Each case runs end to end:
1. The program generates a mechanism.
2. `stepwriter.py` writes it as a real STEP file.
3. The STEP file goes through the full pipeline: reading, meshing, contacts, rules, mechanisms, simulation.
4. The result is compared with the theoretical answer.

Each case randomizes:
- dimensions and overall placement (any rotation);
- part origins;
- clearance (0 or 0.1 mm);
- how pins are drawn (integrated, a separate part, or left out); for the lead screw table, whether the guide rods are part of the frame or separate parts;
- part names (meaningful or meaningless, such as `part01…`). The lead screw table is only run with names: without one, a lead screw is a plain shaft.

| Mechanism | Reference answer |
|---|---|
| Four-bar | Freudenstein closed form (rocker angle vs crank angle, full 360° turn) |
| Slider-crank | x(θ) = r cosθ + √(l² − (r sinθ − e)²) |
| Hinge + stop | Contact angle with the stop post, φ ± asin((w + r)/R0) (independent geometry, not using the collision code) |
| Slide + stop | Gap distance |
| Cylinder lever | Law of cosines: lever angle vs cylinder length (stroke-driven) |
| Lead screw table | Travel = lead × turns (lead from the name: T8x8, T8x2, Tr12x3, SFU1605), 3 turns each way |
| Eccentric cam, flat follower | Lift = e (sin(θ0 + θ) − sin θ0), one full turn each way |
| Eccentric cam, roller follower | Roller centre y = e sin φ + √((R + r)² − e² cos² φ), one full turn each way |
| Free-outline cam (B-spline side), flat follower | Face height = highest point of the turned outline (exact B-spline curve, 20 000 points), one full turn each way |
| Free-outline cam, roller follower | Roller centre = max over the outline of y + √(r² − x²), one full turn each way |

Result (round 10): 312/312 pass. Kinematic error is below 1e-4 mm (free-outline cams), 1e-7 (eccentric cams) and 1e-8 (the rest), interference-limit error is at most 0.072°/mm, and axis error is at most 0.01°. A cam pair has no fixed axis, so only its presence is checked.

## Round 10 (free-outline cams)
A cam whose side is one B-spline face (as CAD writes any cam that is not a circle) is now a cam pair too. The touching face must run along the pivot axis, the pivot must lie inside the outline, the contact must be a narrow band seen from the pivot, and the follower must lie outside. The outline is the cam's section across the pivot, refined to 0.1 mm steps and projected onto the exact B-spline surface, so the contact point follows the real curve and not the facets. Problems found and fixed:
1. **A periodic B-spline face whose boundary starts on the seam collapsed into a sliver.** The boundary unwrapped to one period past the knots, and the surface was evaluated outside its domain. Closed directions now wrap. This affects any closed B-spline face in a real file, not only cams.
2. **B-spline faces were cut too coarsely at tight bends** (facets up to 25° off the surface): contacts at a cam's nose were not found. A B-spline facet now turns at most 7.5°, never finer than 0.25 mm. On the 2 129-part production-line model this adds 19 % triangles (1.28 M → 1.53 M) and finds no false cam pair.

## Round 9 (cams)
Before this round a cam and its follower touched along a line that the contact analysis read as resting faces, and R8 bolted the follower to the cam. Now such a contact (a round face off the part's own pivot, touching along a line, follower outside it) becomes a cam pair: the two stay in touch along the contact normal, recomputed from the shapes at every pose (`cams.py`). Flat-faced, roller and point followers are handled; the cam profile is the exact circle of an eccentric. (Round 10 adds free outlines.) A roller is an idle spinner and is held to its pin (R9), which changes nothing in the motion.

## Problems found and fixed in round 8 (lead screw table)
1. **Part names written as `\X2\` escapes lost every CJK character** when the STEP file was read (the escapes were decoded, then pushed back through latin-1). CAD programs write non-ASCII names this way, so such files lost their Chinese names. The benchmark's own STEP writer now also writes names this way instead of in the computer's locale encoding.
2. **R6 fused the lead screw to the frame.** The screw sits in the frame's bosses and in the carriage's nut: two cylindrical fits that close the loop only together. Taken one at a time, the first looked like a dead-end press fit. A named lead screw is now left to the lead screw step (bosses: revolute, nut: screw pair).
3. **R11 inferred a pin along the lead screw** when the guide rods are part of the frame (so carriage and frame touch): the screw holes of carriage and frame are coaxial and equal. Holes that a lead screw passes through are no longer read as a missing pin.

## Problems found and fixed in round 7
1. **Solver bug:** a negative-direction rotation was treated as a pure translation (`apply_twist`). This affected every "−" sweep.
2. **R5 relied on Chinese part names**, so mechanisms with meaningless names were all locked. Now the joint is kept and marked "to be confirmed".
3. **R9 took the arm of a two-piece hinge for a washer.** Now a part counts as a washer only if it is rotationally symmetric and small.
4. **R11 (assumed pin) only recognised lug names.** Now it applies to any coaxial holes of the same size on contacting parts; several such holes mean bolt holes, which stay fixed.
5. **The thrust-face exception only looked at bearings.** Now it also looks at assumed pins.
6. **A separate pin gave an idle degree of freedom.** New rule R12: a coaxial connector that is rotationally symmetric and touches two or more parts.
7. **Two problems with contact axes:**
   - the snap tolerance was too small;
   - duplicate revolute joints pulled against each other.

   Fix: snapping now depends on the hole diameter, and rule R13 removes duplicates.
8. **Cylinders were only recognised by their model numbers.** R6 is now general: a cylindrical joint inside a closed loop is an actuator or guide rod, and only one at the end of a chain is a press fit.
9. **Two false-penetration problems:**
   - parts touching at rest were treated as penetrating;
   - whole part pairs were being skipped.

   Fix: only a piercing point inside the other part that crosses at an angle counts as interference. Coaxial cylinder faces of the same diameter do not count.
