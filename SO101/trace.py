import numpy as np
import mujoco
from expert import m, d, ik, OPEN, CLOSED
from task import reset, CUBE_START

reset(m, d)
d.ctrl[:] = 0
cube = m.body("cube").id
start = d.body("cube").xpos.copy()
moved = [False]
phase = ["start"]

def contacts():
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if cube in (b1, b2):
            other = b2 if b1 == cube else b1
            out.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other))
    return out

def advance(ctrl_end, seconds):
    ctrl_start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = ctrl_start + (ctrl_end - ctrl_start) * (i + 1) / n
        mujoco.mj_step(m, d)
        if not moved[0] and np.linalg.norm(d.body("cube").xpos[:2] - start[:2]) > 0.002:
            moved[0] = True
            print(f"CUBE FIRST MOVED during '{phase[0]}' at step {i}/{n}, touching:", contacts())

cx, cy = CUBE_START
q = np.zeros(5)
steps = [
    ("above cube", [cx, cy, 0.08], OPEN),
    ("at cube",    [cx, cy, 0.015], OPEN),
    ("grasp",      None, CLOSED),
    ("lift",       [cx, cy, 0.08], CLOSED),
]
for name, pos, grip in steps:
    phase[0] = name
    if pos is not None:
        q, pe, re = ik(np.array(pos), q)
    advance(np.concatenate([q, [grip]]), 1.5 if pos is not None else 1.0)
    print(f"after {name:10s} cube {np.round(d.body('cube').xpos, 3)} gripper {d.qpos[5]:.2f} touching {contacts()}")
