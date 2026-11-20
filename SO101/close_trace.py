import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset, CUBE_START

site = m.site("gripperframe").id
cube_b = m.body("cube").id

def frame_pos(p):
    R = d.site_xmat[site].reshape(3, 3)
    return R.T @ (p - d.site_xpos[site]) * 1000

def info(tag):
    c = np.round(frame_pos(d.body("cube").xpos), 1)
    tilt = np.degrees(np.arccos(np.clip(d.body("cube").xmat[8], -1, 1)))
    f = np.zeros(6)
    parts = []
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        if cube_b in (b1, b2):
            other = m.body(b2 if b1 == cube_b else b1).name
            if other == "world":
                continue
            mujoco.mj_contactForce(m, d, i, f)
            p = frame_pos(con.pos)
            parts.append(f"{other[:6]}@({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) {f[0]:.1f}N")
    print(f"  [{tag}] grip={d.qpos[5]:+.3f} cube_mm={c} tilt={tilt:.1f}deg | " + "; ".join(parts))

def advance(end, seconds, show_from=None):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    k = int(0.02 / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)
        t = (i + 1) * m.opt.timestep
        if show_from is not None and t >= show_from and (i + 1) % k == 0:
            info(f"t={t:.2f}")

off, closed = 0.002, 0.15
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
info("after down")
advance(np.concatenate([q, [closed]]), 1.0, show_from=0.7)
