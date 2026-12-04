# Solver benchmark (self-generating, self-grading)

**English** | [繁體中文](README.zh-TW.md)

```bash
python bench/run_bench.py four_bar,slider_crank,hinge_stop,slider_stop,cylinder_lever 3   # 156 cases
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
- how pins are drawn (integrated, a separate part, or left out);
- part names (meaningful or meaningless, such as `part01…`).

| Mechanism | Reference answer |
|---|---|
| Four-bar | Freudenstein closed form (rocker angle vs crank angle, full 360° turn) |
| Slider-crank | x(θ) = r cosθ + √(l² − (r sinθ − e)²) |
| Hinge + stop | Contact angle with the stop post, φ ± asin((w + r)/R0) (independent geometry, not using the collision code) |
| Slide + stop | Gap distance |
| Cylinder lever | Law of cosines: lever angle vs cylinder length (stroke-driven) |

Result (round 7): 156/156 pass. Kinematic error is below 1e-8, interference-limit error is at most 0.072°/mm, and axis error is 0.

## Problems found and fixed in that round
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
