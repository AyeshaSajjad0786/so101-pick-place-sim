import numpy as np
import mujoco
from expert import m, d, ik, OPEN, CLOSED
from task import reset, CUBE_START

reset(m, d)
q, _, _ = ik(np.array([CUBE_START[0], CUBE_START[1], 0.015]), np.zeros(5))
d.qpos[:5] = q
bodies = {"fixed": m.body("gripper").id, "moving": m.body("moving_jaw_so101_v1").id}

def report(g):
    d.qpos[5] = g
    mujoco.mj_forward(m, d)
    print(f"\n=== gripper = {g}  (cube footprint: x 0.2075..0.2325, y -0.0125..0.0125, z 0..0.025) ===")
    for name, b in bodies.items():
        for gi in np.where(m.geom_bodyid == b)[0]:
            if m.geom_type[gi] != 7 or (m.geom_contype[gi] == 0 and m.geom_conaffinity[gi] == 0):
                continue
            mid = m.geom_dataid[gi]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[a:a + n]
            w = d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T
            low = w[w[:, 2] < 0.025]
            print(f"{name} geom {gi}: x {w[:,0].min():.3f}..{w[:,0].max():.3f}  y {w[:,1].min():.3f}..{w[:,1].max():.3f}  z {w[:,2].min():.3f}..{w[:,2].max():.3f}")
            if len(low):
                print(f"    part below z=0.025: x {low[:,0].min():.3f}..{low[:,0].max():.3f}  y {low[:,1].min():.3f}..{low[:,1].max():.3f}")

report(OPEN)
report(CLOSED)
