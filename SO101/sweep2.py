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
    out = {}
    plan = [("above", [cx, cy, 0.08], OPEN, 1.5),
            ("down", [cx, cy, zg], OPEN, 1.5),
            ("close", None, CLOSED, 1.0),
            ("lift", [cx, cy, 0.08], CLOSED, 1.5)]
    for name, pos, grip, t in plan:
        if pos is not None:
            q, _, _ = ik(np.array(pos), q)
        advance(np.concatenate([q, [grip]]), t)
        if name == "down":
            out["z_down"] = d.body("cube").xpos[2]
        if name == "close":
            out["grip"] = d.qpos[5]
    advance(d.ctrl.copy(), 0.5)
    out["final"] = d.body("cube").xpos.copy()
    return out

print("dx      z_grasp  cube_z_after_down  gripper_after_close  cube_final_xyz       result")
for zg in (0.012, 0.018):
    for dx in (-0.020, -0.0175, -0.015, -0.0125, -0.010, -0.0075, -0.005):
        o = trial(dx, zg)
        res = "LIFTED" if o["final"][2] > 0.03 else "no"
        print(f"{dx:+.4f}  {zg:.3f}    {o['z_down']:.4f}             {o['grip']:+.3f}               {np.round(o['final'], 3)}   {res}")
