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

def frame_x():
    R = d.site_xmat[site].reshape(3, 3)
    return (R.T @ (d.body("cube").xpos - d.site_xpos[site]))[0] * 1000

def trial(name, cone, impratio, noslip):
    m.opt.cone = cone
    m.opt.impratio = impratio
    m.opt.noslip_iterations = noslip
    reset(m, d)
    d.ctrl[:] = 0
    cx, cy = CUBE_START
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
    x0 = frame_x()
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [closed]]), 2.0)
    advance(d.ctrl.copy(), 0.5)
    z = d.body("cube").xpos[2]
    res = "LIFTED" if z > 0.03 else "no"
    print(f"{name:28s} | slide along jaws: {x0:5.1f} -> {frame_x():5.1f} mm | final z={z:.3f} {res}")

P, E = mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC
trial("default (pyramidal, 1)", P, 1.0, 0)
trial("elliptic, impratio 10", E, 10.0, 0)
trial("elliptic, impratio 100", E, 100.0, 0)
trial("elliptic, 10, noslip 5", E, 10.0, 5)
