import numpy as np
import mujoco
from expert import m, d, ik, OPEN, CLOSED
from task import reset, CUBE_START

def advance(ctrl_end, seconds):
    ctrl_start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = ctrl_start + (ctrl_end - ctrl_start) * (i + 1) / n
        mujoco.mj_step(m, d)

def trial(dx, zg):
    reset(m, d)
    d.ctrl[:] = 0
    cx, cy = CUBE_START
    cx = cx + dx
    q = np.zeros(5)
    plan = [([cx, cy, 0.08], OPEN, 1.5),
            ([cx, cy, zg], OPEN, 1.5),
            (None, CLOSED, 1.0),
            ([cx, cy, 0.08], CLOSED, 1.5)]
    for pos, grip, t in plan:
        if pos is not None:
            q, _, _ = ik(np.array(pos), q)
        advance(np.concatenate([q, [grip]]), t)
    advance(d.ctrl.copy(), 0.5)
    return d.body("cube").xpos.copy()

print("dx(m)   z_grasp   cube_final_xyz        result")
for zg in (0.015, 0.025):
    for dx in (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03):
        p = trial(dx, zg)
        res = "LIFTED" if p[2] > 0.03 else "no"
        print(f"{dx:+.2f}   {zg:.3f}     {np.round(p, 3)}   {res}")
