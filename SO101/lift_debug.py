import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset, CUBE_START

site = m.site("gripperframe").id
cube_b = m.body("cube").id
cube_g = m.body("cube").geomadr[0]

print("gripper actuator gainprm:", m.actuator_gainprm[5, :3],
      " biasprm:", m.actuator_biasprm[5, :3])
print("gripper forcerange:", m.actuator_forcerange[5],
      " limited:", m.actuator_forcelimited[5])
print("friction cube:", m.geom_friction[cube_g], " condim:", m.geom_condim[cube_g])
for g in (26, 28, 30):
    print(f"friction jaw geom {g}:", m.geom_friction[g], " condim:", m.geom_condim[g])

def info(tag):
    R = d.site_xmat[site].reshape(3, 3)
    c = np.round(R.T @ (d.body("cube").xpos - d.site_xpos[site]) * 1000, 1)
    fixed = moving = 0.0
    f = np.zeros(6)
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        if cube_b in (b1, b2):
            other = m.body(b2 if b1 == cube_b else b1).name
            mujoco.mj_contactForce(m, d, i, f)
            if other == "gripper": fixed += f[0]
            if other.startswith("moving"): moving += f[0]
    print(f"  [{tag}] cube_z={d.body('cube').xpos[2]:.3f} frame_mm={c} "
          f"fixed_force={fixed:.1f}N moving_force={moving:.1f}N grip={d.qpos[5]:+.3f}")

def advance(end, seconds, every=None):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    k = int(every / m.opt.timestep) if every else None
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)
        if k and (i + 1) % k == 0:
            info(f"t={(i+1)*m.opt.timestep:.2f}s")

def trial(off, closed):
    print(f"\n=== off={off*1000:.1f}mm closed={closed:+.2f}")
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
    advance(np.concatenate([q, [closed]]), 1.0)
    info("after close")
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [closed]]), 1.5, every=0.25)

trial(0.002, 0.15)
trial(0.002, 0.08)
