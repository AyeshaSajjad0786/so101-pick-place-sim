import io, contextlib
import numpy as np
import expert
from expert import m, d

orig_reset = expert.reset
rng = np.random.default_rng(0)
expert.reset = lambda mm, dd: orig_reset(mm, dd, randomize=0.02, rng=rng)

N = 50
wins = 0
for k in range(N):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = expert.run(view=False)
    wins += ok
    c = d.body("cube").xpos
    print(f"trial {k+1:2d}: {'SUCCESS' if ok else 'FAIL   '}  final cube=({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})", flush=True)
print(f"\nsuccess rate: {wins}/{N}")
