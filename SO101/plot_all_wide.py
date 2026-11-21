import re, sys
import numpy as np
sys.path.insert(0, ".")
from task import CUBE_START
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = [("eval_act_run3_80k_rand4.log", 4000, "old"),
        ("eval_run3_rand4_seed5000.log", 5000, "old"),
        ("eval_wide150_rand4.log", 4000, "wide"),
        ("eval_wide150_rand4_seed5000.log", 5000, "wide"),
        ("eval_wide150_rand4_seed6000_n50.log", 6000, "wide")]

def load(fn):
    res = []
    for line in open("../outputs/" + fn):
        m = re.match(r"trial (\d+)/(\d+): (SUCCESS|FAIL)", line)
        if m:
            res.append(m.group(3) == "SUCCESS")
    return np.array(res)

data = {"old": [], "wide": []}
for fn, seed, kind in runs:
    ok = load(fn)
    rng = np.random.default_rng(seed)
    pts = np.array([CUBE_START + rng.uniform(-0.04, 0.04, size=2) for _ in range(len(ok))])
    print(fn, "trials:", len(ok), "successes:", int(ok.sum()), "first start:", pts[0].round(3))
    data[kind].append((pts, ok))

fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
for ax, kind, title in zip(axs, ["old", "wide"],
        ["act_run3_80k (50 demos, +-2 cm)", "act_wide150_80k (150 demos, +-4 cm)"]):
    pts = np.vstack([p for p, _ in data[kind]])
    ok = np.concatenate([o for _, o in data[kind]])
    ax.scatter(pts[ok, 1]*100, pts[ok, 0]*100, c="green", s=25, label="success")
    ax.scatter(pts[~ok, 1]*100, pts[~ok, 0]*100, c="red", marker="x", s=40, label="fail")
    c = CUBE_START
    ax.add_patch(plt.Rectangle((c[1]*100-2, c[0]*100-2), 4, 4, fill=False, ls="--", color="k", label="+-2 cm"))
    ax.set_title(f"{title}\n{int(ok.sum())}/{len(ok)} success at +-4 cm")
    ax.set_xlabel("cube y (cm)"); ax.grid(alpha=0.3); ax.legend(loc="lower right")
axs[0].set_ylabel("cube x (cm)")
plt.tight_layout()
plt.savefig("../outputs/starts_all_rand4.png", dpi=150)
print("saved")
