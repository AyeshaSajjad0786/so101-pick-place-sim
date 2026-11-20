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

def frame_mm():
    R = d.site_xmat[site].reshape(3, 3)
    return R.T @ (d.body("cube").xpos - d.site_xpos[site]) * 1000

def tilt():
    return np.degrees(np.arccos(np.clip(d.body("cube").xmat[8], -1, 1)))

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
    z_open = frame_mm()[2]
    advance(np.concatenate([q, [closed]]), 1.5)   # slow, gentle close
    advance(d.ctrl.copy(), 0.5)                   # hold still
    c = frame_mm()
    t = tilt()
    g = d.qpos[5]
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [closed]]), 2.0)  # slow lift
    advance(d.ctrl.copy(), 0.5)
    z = d.body("cube").xpos[2]
    res = "LIFTED" if z > 0.03 else "no"
    print(f"off={off*1000:4.1f}mm closed={closed:+.2f} | open: cube_z={z_open:5.1f} | "
          f"closed: cube=({c[0]:.0f},{c[1]:.0f},{c[2]:.1f}) tilt={t:4.1f} grip={g:+.3f} | "
          f"final z={z:.3f} {res}")

for off in (0.009, 0.0125, 0.016):
    for closed in (0.10, 0.05):
        trial(off, closed)
