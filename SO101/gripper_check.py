import mujoco
import numpy as np
from task import reset, CUBE_START

m = mujoco.MjModel.from_xml_path('scene_pickplace.xml')
d = mujoco.MjData(m)
reset(m, d)
site = m.site("gripperframe").id
jaw = m.body("moving_jaw_so101_v1").id
jaw_geoms = np.where(m.geom_bodyid == jaw)[0]
print("jaw geoms found:", len(jaw_geoms))

print("== GRIPPER CHECK (mean jaw-shape distance to gripperframe) ==")
for g in (-0.175, 0.0, 0.5, 1.0, 1.745):
    d.qpos[5] = g
    mujoco.mj_forward(m, d)
    dist = np.mean([np.linalg.norm(d.geom_xpos[i] - d.site_xpos[site]) for i in jaw_geoms])
    print(f"gripper {g:6.3f}  distance {dist:.4f}")

print("\n== ORIENTATION AT CUBE (position-only IK) ==")
lo, hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
target = np.array([CUBE_START[0], CUBE_START[1], 0.015])
q = np.zeros(5)
for _ in range(500):
    d.qpos[:5] = q
    mujoco.mj_forward(m, d)
    err = target - d.site_xpos[site]
    if np.linalg.norm(err) < 1e-3:
        break
    jac = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jac, None, site)
    J = jac[:, :5]
    q = np.clip(q + 0.5 * (J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), err)), lo, hi)
d.qpos[:5] = q
mujoco.mj_forward(m, d)
R = d.site_xmat[site].reshape(3, 3)
print("joint angles:", np.round(q, 3))
print("gripperframe x-axis:", np.round(R[:, 0], 2))
print("gripperframe y-axis:", np.round(R[:, 1], 2))
print("gripperframe z-axis:", np.round(R[:, 2], 2))
