import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset, CUBE_START

site = m.site("gripperframe").id
cube_b = m.body("cube").id
GRIP = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]

def advance(end, seconds, show=False):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    k = int(0.02 / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)
        if show and (i + 1) % k == 0:
            info((i + 1) * m.opt.timestep)

def info(t):
    Rf = d.site_xmat[site].reshape(3, 3)
    Rc = d.body("cube").xmat.reshape(3, 3)
    c = Rf.T @ (d.body("cube").xpos - d.site_xpos[site]) * 1000
    rel = Rf.T @ Rc
    turn = np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1)))
    arm_tilt = np.degrees(np.arccos(np.clip(-Rf[2, 0], -1, 1)))   # how far the jaw axis is from pointing down
    f = np.zeros(6)
    fixed = moving = world = 0.0
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        if cube_b in (b1, b2):
            other = m.body(b2 if b1 == cube_b else b1).name
            mujoco.mj_contactForce(m, d, i, f)
            if other == "gripper": fixed += f[0]
            elif other.startswith("moving"): moving += f[0]
            else: world += f[0]
    print(f"t={t:.2f} aim_z={d.site_xpos[site][2]*1000:5.1f} cube_z={d.body('cube').xpos[2]*1000:5.1f} "
          f"cube_frame=({c[0]:5.1f},{c[1]:5.1f},{c[2]:5.1f}) cube_turn={turn:4.1f} jaw_tilt={arm_tilt:4.1f} "
          f"grip={d.qpos[GRIP]:+.3f} fixed={fixed:.1f} moving={moving:.1f} floor={world:.1f}")

off, closed, zg = 0.0125, 0.10, 0.009
reset(m, d)
d.ctrl[:] = 0
cx, cy = CUBE_START
q = np.zeros(5)
q, _, _ = ik(np.array([cx, cy, 0.08]), q)
advance(np.concatenate([q, [OPEN]]), 1.5)
zdir = d.site_xmat[site].reshape(3, 3)[:, 2].copy()
tgt = np.array([cx, cy, zg]) - off * zdir
q, _, _ = ik(tgt, q)
advance(np.concatenate([q, [OPEN]]), 1.5)
advance(np.concatenate([q, [closed]]), 1.5)
advance(d.ctrl.copy(), 0.5)
info(0.0)
q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
print("joint change for the lift (rad):", np.round(q2 - q, 2))
advance(np.concatenate([q2, [closed]]), 0.8, show=True)
