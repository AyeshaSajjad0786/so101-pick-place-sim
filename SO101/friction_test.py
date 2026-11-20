import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset, CUBE_START

site = m.site("gripperframe").id
cube_b = m.body("cube").id
cube_g = m.body("cube").geomadr[0]
JAWS = (26, 28, 30)

def max_use():
    f = np.zeros(6)
    best = 0.0
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        if cube_b in (b1, b2):
            other = m.body(b2 if b1 == cube_b else b1).name
            if other == "world":
                continue
            mujoco.mj_contactForce(m, d, i, f)
            best = max(best, np.hypot(f[1], f[2]) / max(f[0], 1e-6))
    return best

def advance(end, seconds, watch=0.0):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    worst = 0.0
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)
        if i % 50 == 0 and i * m.opt.timestep < watch:
            worst = max(worst, max_use())
    return worst

def trial(mu):
    for g in (cube_g,) + JAWS:
        m.geom_friction[g, 0] = mu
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
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    use = advance(np.concatenate([q2, [closed]]), 2.0, watch=0.4)
    advance(d.ctrl.copy(), 0.5)
    z = d.body("cube").xpos[2]
    res = "LIFTED" if z > 0.03 else "no"
    print(f"mu={mu:4.1f} | max friction_use in first 0.4s of lift={use:5.2f} | final z={z:.3f} {res}")

for mu in (1.0, 2.0, 4.0, 8.0):
    trial(mu)
