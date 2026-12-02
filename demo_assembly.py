"""Build a test assembly (mm) and export one STL per part.

base   : plate + U-rail + end-stop block + two hinge lugs (with holes)
slider : block sitting in the rail (should be detected as PRISMATIC)
arm    : pin + hub + lever, pin runs through the lugs (should be REVOLUTE)
Clearance between mating faces = 0.05 mm.
"""
import os
import sys
from meshlib import box, tube, merge, write_stl, signed_volume

c = 0.05
out = sys.argv[1] if len(sys.argv) > 1 else "demo"
os.makedirs(out, exist_ok=True)

base = merge([
    box([0, 0, 0], [300, 100, 10]),            # plate
    box([10, 10, 10], [190, 20, 40]),          # rail wall 1
    box([10, 50, 10], [190, 60, 40]),          # rail wall 2
    box([150, 30, 10], [160, 40, 25]),         # end-stop inside the rail  (obstacle)
    tube([230, 50, 40], "x", 10, 10, 5 + c),   # hinge lug 1 (hole r=5.05)
    tube([260, 50, 40], "x", 10, 10, 5 + c),   # hinge lug 2
    box([230, 44, 10], [240, 56, 31]),         # lug support 1
    box([260, 44, 10], [270, 56, 31]),         # lug support 2
])
slider = merge([box([20, 20 + c, 10 + c], [60, 50 - c, 35])])
arm = merge([
    tube([225, 50, 40], "x", 50, 5),                     # pin r=5
    tube([240 + c, 50, 40], "x", 20 - 2 * c, 10),        # hub between lugs
    box([242, 50, 35], [258, 150, 45]),                  # lever
])

for name, (V, F) in {"base": base, "slider": slider, "arm": arm}.items():
    write_stl(os.path.join(out, f"{name}.stl"), V, F, name)
    print(f"{name:7s} tris={len(F):5d}  vol={signed_volume(V, F):10.1f}")
