import numpy as np
import mujoco
from expert import m, d, ik, OPEN, CLOSED, site
from task import reset, CUBE_START

reset(m, d)
q, pe, re = ik(np.array([CUBE_START[0], CUBE_START[1], 0.015]), np.zeros(5))
d.qpos[:5] = q
cube = m.body("cube").id
gb = m.body("gripper").id
jb = m.body("moving_jaw_so101_v1").id

def report(g):
    d.qpos[5] = g
    mujoco.mj_forward(m, d)
    R = d.site_xmat[site].reshape(3, 3)
    p = d.site_xpos[site]
    print(f"\n--- gripper = {g} (coordinates in gripperframe: x, y, z) ---")
    print("cube center:", np.round(R.T @ (d.xpos[cube] - p), 3))
    for name, b in (("fixed", gb), ("moving", jb)):
        for gi in np.where(m.geom_bodyid == b)[0]:
            if m.geom_contype[gi] == 0 and m.geom_conaffinity[gi] == 0:
                continue
            print(name, "geom", gi, "type", m.geom_type[gi],
                  "size", np.round(m.geom_size[gi], 3),
                  "pos", np.round(R.T @ (d.geom_xpos[gi] - p), 3))

report(OPEN)
report(CLOSED)
