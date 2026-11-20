import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset, CUBE_START

site = m.site("gripperframe").id
cube_b = m.body("cube").id
print("cube mass (kg):", round(m.body_mass[cube_b], 4))

def info(tag):
    R = d.site_xmat[site].reshape(3, 3)
    c = R.T @ (d.body("cube").xpos - d.site_xpos[site]) * 1000
    f = np.zeros(6)
    fixed = moving = 0.0
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        if cube_b in (b1, b2):
            other = m.body(b2 if b1 == cube_b else b1).name
            mujoco.mj_contactForce(m, d, i, f)
            if other == "gripper": fixed += f[0]
            if other.startswith("moving"): moving += f[0]
    print(f"  [{tag}] aim_z_world={d.site_xpos[site][2]:.3f} cube_z_world={d.body('cube').xpos[2]:.3f} "
          f"cube_in_frame=({c[0]:.0f},{c[1]:.0f},{c[2]:.0f}) "
          f"fixed={fixed:.1f}N moving={moving:.1f}N grip={d.qpos[5]:+.3f}")

def advance(end, seconds, label=None):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    k = int(0.2 / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)
        if label and (i + 1) % k == 0:
            info(f"{label} {(i+1)*m.opt.timestep:.1f}s")

off, closed = 0.0125, 0.10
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
advance(np.concatenate([q, [closed]]), 1.5, "close")
advance(d.ctrl.copy(), 0.5, "hold ")
q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
advance(np.concatenate([q2, [closed]]), 2.0, "lift ")
