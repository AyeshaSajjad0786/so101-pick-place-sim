import sys
import numpy as np
sys.path.insert(0, ".")
from task import CUBE_START
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = "FFSFSFFSFFSFFSFFSSFF"   # trials 1..20 from the RAND=0.04 log, S = success
rng = np.random.default_rng(4000)
pts = np.array([CUBE_START + rng.uniform(-0.04, 0.04, size=2) for _ in range(20)])
for i, (p, r) in enumerate(zip(pts, res), 1):
    print(i, r, round(p[0], 3), round(p[1], 3), "offset_mm", round(1000*(p[0]-CUBE_START[0])), round(1000*(p[1]-CUBE_START[1])))
ok = np.array([r == "S" for r in res])
plt.figure(figsize=(6, 6))
plt.scatter(pts[ok, 1]*100, pts[ok, 0]*100, c="green", label="success")
plt.scatter(pts[~ok, 1]*100, pts[~ok, 0]*100, c="red", marker="x", label="fail")
c = CUBE_START
plt.gca().add_patch(plt.Rectangle((c[1]*100-2, c[0]*100-2), 4, 4, fill=False, ls="--", label="demo range (+-2 cm)"))
plt.xlabel("cube y (cm)"); plt.ylabel("cube x (cm)")
plt.title("act_run3_80k, +-4 cm test, seed 4000")
plt.legend(); plt.axis("equal"); plt.grid(alpha=0.3)
plt.savefig("../outputs/starts_rand4.png", dpi=150)
print("saved")
