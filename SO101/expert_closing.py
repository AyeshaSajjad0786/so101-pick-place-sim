import io, contextlib, sys
import numpy as np
import expert
from expert import m, d

# Usage: python expert_closing.py <n trials> <seed>
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 4000

# Same random cube starts as eval_policy.py (same seed, one draw per reset)
orig_reset = expert.reset
rng = np.random.default_rng(SEED)
expert.reset = lambda mm, dd: orig_reset(mm, dd, randomize=float(__import__("os").environ.get("RAND", "0.02")), rng=rng)

wins = 0
for t in range(N):
    S = {}

    def on_step(i):
        if 'start' not in S:
            S['start'] = d.body('cube').xpos.copy()
        g = d.ctrl[5]
        if g > 1.0:
            S['opened'] = True
        if S.get('opened') and g < 0.5 and 'close' not in S:
            S['close'] = True
            R = d.site('gripperframe').xmat.reshape(3, 3)
            cf = R.T @ (d.body('cube').xpos - d.site('gripperframe').xpos) * 1000
            S['line'] = (f"  closing starts t={i*m.opt.timestep:.1f}s: cube in gripper frame (mm) = "
                         f"({cf[0]:.0f}, {cf[1]:.0f}, {cf[2]:.0f}) | aim height = "
                         f"{d.site('gripperframe').xpos[2]*1000:.0f} mm")

    with contextlib.redirect_stdout(io.StringIO()):
        ok = expert.run(view=False, on_step=on_step)
    wins += bool(ok)
    s = S['start']
    print(f"cube start ({s[0]:.3f}, {s[1]:.3f})")
    print(S.get('line', '  no close detected'))
    print(f"trial {t+1}/{N}: {'SUCCESS' if ok else 'FAIL'}", flush=True)
print(f"expert: {wins}/{N} success (seed {SEED})")
