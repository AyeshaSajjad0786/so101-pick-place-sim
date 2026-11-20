import io, contextlib
import numpy as np
import expert
from expert import d

orig_reset = expert.reset
rng = np.random.default_rng(1)

def my_reset(mm, dd):
    orig_reset(mm, dd, randomize=0.02, rng=rng)
    c = dd.body("cube").xpos
    print(f"start cube: x={c[0]:.3f} y={c[1]:.3f}", flush=True)

expert.reset = my_reset

for k in range(5):
    print(f"--- run {k+1}/5 ---", flush=True)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        pass
    ok = expert.run(view=True)
