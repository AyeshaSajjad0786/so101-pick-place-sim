import time
import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset

site = m.site("gripperframe").id

def advance(end, seconds):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)

def trial(rng):
    reset(m, d, randomize=0.02, rng=rng)
    d.ctrl[:] = 0
    cx, cy = d.body("cube").xpos[:2].copy()
    off, closed, zg = 0.0125, 0.10, 0.009
    q = np.zeros(5)
    q, _, _ = ik(np.array([cx, cy, 0.08]), q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    zdir = d.site_xmat[site].reshape(3, 3)[:, 2].copy()
    tgt = np.array([cx, cy, zg]) - off * zdir
    q, _, _ = ik(tgt, q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    advance(np.concatenate([q, [closed]]), 1.5)
    advance(d.ctrl.copy(), 0.5)
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [closed]]), 2.0)
    advance(d.ctrl.copy(), 0.5)
    return d.body("cube").xpos[2]

m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
m.opt.noslip_iterations = 0

for imp in (10, 5, 20):
    m.opt.impratio = imp
    rng = np.random.default_rng(0)
    n = 0
    for k in range(5):
        t0 = time.time()
        z = trial(rng)
        n += z > 0.03
        print(f"impratio={imp} trial {k+1}/5: final z={z*1000:.0f} mm, {time.time()-t0:.0f}s", flush=True)
    print(f"==> imprm -f robust_test.py
cat > robust_test.py << 'EOF'
import time
import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset

site = m.site("gripperframe").id

def advance(end, seconds):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)

def trial(rng):
    reset(m, d, randomize=0.02, rng=rng)
    d.ctrl[:] = 0
    cx, cy = d.body("cube").xpos[:2].copy()
    off, closed, zg = 0.0125, 0.10, 0.009
    q = np.zeros(5)
    q, _, _ = ik(np.array([cx, cy, 0.08]), q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    zdir = d.site_xmat[site].reshape(3, 3)[:, 2].copy()
    tgt = np.array([cx, cy, zg]) - off * zdir
    q, _, _ = ik(tgt, q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    advance(np.concatenate([q, [closed]]), 1.5)
    advance(d.ctrl.copy(), 0.5)
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [closed]]), 2.0)
    advance(d.ctrl.copy(), 0.5)
    return d.body("cube").xpos[2]

m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
m.opt.noslip_iterations = 0

for imp in (10, 5, 20):
    m.opt.impratio = imp
    rng = np.random.default_rng(0)
    n = 0
    for k in range(5):
        t0 = time.time()
        z = trial(rng)
        n += z > 0.03
        print(f"impratio={imp} trial {k+1}/5: final z={z*1000:.0f} mm, {time.time()-t0:.0f}s", flush=True)
    print(f"==> impratio={imp}: lifted {n}/5\n", flush=True)
