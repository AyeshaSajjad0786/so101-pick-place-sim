import re, sys
import numpy as np
sys.path.insert(0, ".")
from task import CUBE_START

runs = [("eval_wide150_rand4.log", 4000),
        ("eval_wide150_rand4_seed5000.log", 5000),
        ("eval_wide150_rand4_seed6000_n50.log", 6000)]

rows = []
for fn, seed in runs:
    ok = [m.group(1) == "SUCCESS" for m in
          (re.match(r"trial \d+/\d+: (SUCCESS|FAIL)", l) for l in open("../outputs/" + fn)) if m]
    rng = np.random.default_rng(seed)
    for i, o in enumerate(ok, 1):
        p = CUBE_START + rng.uniform(-0.04, 0.04, size=2)
        rows.append((seed, i, p[0]*100, p[1]*100, o))

print("FAILED TRIALS (wide model, +-4 cm)")
for s, i, x, y, o in rows:
    if not o:
        print(f"seed {s} trial {i:2d}  x={x:5.1f} cm  y={y:5.1f} cm")

cx, cy = CUBE_START[0]*100, CUBE_START[1]*100
def region(x, y):
    inside = abs(x-cx) <= 2 and abs(y-cy) <= 2
    if inside: return "inside +-2 cm box"
    return "y < -1.4 cm (neg-y side)" if y < -1.4 else "y >= -1.4 cm (rest)"

from collections import defaultdict
tot, bad = defaultdict(int), defaultdict(int)
for s, i, x, y, o in rows:
    r = region(x, y); tot[r] += 1; bad[r] += (not o)
print("\nREGION TABLE")
for r in tot:
    print(f"{r:28s} trials={tot[r]:3d} fails={bad[r]:2d} success={100*(tot[r]-bad[r])/tot[r]:.0f}%")
print("total", len(rows), "fails", sum(bad.values()))
