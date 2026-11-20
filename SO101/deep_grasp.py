import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset, CUBE_START

site = m.site("gripperframe").id
cube_b = m.body("cube").id

def advance(end, seconds):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)

def frame_mm():
    R = d.site_xmat[site].reshape(3, 3)
    return R.T @ (d.body("cube").xpos - d.site_xpos[site]) * 1000

def contacts():
    R = d.site_xmat[site].reshape(3, 3)
    f = np.zeros(6)
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        if cube_b in (b1, b2):
            other = m.body(b2 if b1 == cube_b else b1).name
            if other == "world":
                continue
            mujoco.mj_contactForce(m, d, i, f)
            n = R.T @ con.frame[:3]
            if b1 == cube_b:
                n = -n                      # make it point from jaw into cube
            ratio = np.hypot(f[1], f[2]) / max(f[0], 1e-6)
            print(f"      {other[:6]:6s} normal(frame)={np.round(n,2)} "
                  f"N={f[0]:.1f} friction_use={ratio:.2f}")

def trial(zg):
    reset(m, d)
    d.ctrl[:] = 0
    cx, cy = CUBE_START
    off, closed = 0.0125, 0.10
    q = np.zeros(5)
    q, _, _ = ik(np.array([cx, cy, 0.08]), q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    zdir = d.site_xmat[site].reshape(3, 3)[:, 2].copy()
    tgt = np.array([cx, cy, zg]) - off * zdir
    q, _, _ = ik(tgt, q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    before = frame_mm()
    advance(np.concatenate([q, [closed]]), 1.5)
    advance(d.ctrl.copy(), 0.5)
    hold = frame_mm()
    print(f"\n=== aim z={zg*1000:.0f}mm | open: cube=({before[0]:.0f},{before[1]:.0f},{before[2]:.0f}) "
          f"| hold: cube=({hold[0]:.0f},{hold[1]:.0f},{hold[2]:.0f})")
    contacts()
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [closed]]), 2.0)
    advance(d.ctrl.copy(), 0.5)
    z = d.body("cube").xpos[2]
    print(f"  final cube z={z:.3f}  ->", "LIFTED" if z > 0.03 else "no")

for zg in (0.012, 0.009, 0.006, 0.003):
    trial(zg)
