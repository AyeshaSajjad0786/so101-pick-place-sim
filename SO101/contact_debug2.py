import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset, CUBE_START

site = m.site("gripperframe").id

def advance(end, seconds):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)

def cube_in_frame():
    R = d.site_xmat[site].reshape(3, 3)
    return np.round(R.T @ (d.body("cube").xpos - d.site_xpos[site]) * 1000, 1)

def trial(off, closed):
    reset(m, d)
    d.ctrl[:] = 0
    cx, cy = CUBE_START
    q = np.zeros(5)
    q, _, _ = ik(np.array([cx, cy, 0.08]), q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    zdir = d.site_xmat[site].reshape(3, 3)[:, 2].copy()
    tgt = np.array([cx, cy, 0.012]) - off * zdir
    q, _, _ = ik(tgt, q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    before = cube_in_frame()
    advance(np.concatenate([q, [closed]]), 1.0)
    after = cube_in_frame()
    grip = d.qpos[5]
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [closed]]), 1.5)
    advance(d.ctrl.copy(), 0.5)
    z = d.body("cube").xpos[2]
    res = "LIFTED" if z > 0.03 else "no"
    print(f"off={off*1000:4.1f}mm closed={closed:+.2f} | cube(z) before={before[2]:5.1f} "
          f"after={after[2]:5.1f} | grip={grip:+.3f} | final z={z:.3f} {res}")

for off in (0.002, 0.004, 0.006):
    for closed in (0.15, 0.08, 0.0):
        trial(off, closed)
