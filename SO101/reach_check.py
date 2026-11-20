import mujoco
import numpy as np
from task import reset, CUBE_START, BOX_CENTER

m = mujoco.MjModel.from_xml_path('scene_pickplace.xml')
d = mujoco.MjData(m)
reset(m, d)
site = m.site("gripperframe").id
jaw = m.body("moving_jaw_so101_v1").id
lo, hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]

def ik(target, q0=None, iters=500):
    q = np.zeros(5) if q0 is None else q0.copy()
    for _ in range(iters):
        d.qpos[:5] = q
        mujoco.mj_forward(m, d)
        err = target - d.site_xpos[site]
        if np.linalg.norm(err) < 1e-3:
            break
        jac = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jac, None, site)
        J = jac[:, :5]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), err)
        q = np.clip(q + 0.5 * dq, lo, hi)
    d.qpos[:5] = q
    mujoco.mj_forward(m, d)
    return q, np.linalg.norm(target - d.site_xpos[site])

print("== REACH CHECK (position error in meters, want < 0.005) ==")
targets = {
    "above cube": [CUBE_START[0], CUBE_START[1], 0.10],
    "at cube":    [CUBE_START[0], CUBE_START[1], 0.015],
    "above box":  [BOX_CENTER[0], BOX_CENTER[1], 0.10],
    "inside box": [BOX_CENTER[0], BOX_CENTER[1], 0.06],
}
q = None
for name, t in targets.items():
    q, e = ik(np.array(t), q)
    print(f"{name:11s} target {np.round(t,3)} error {e:.4f}")

print("\n== GRIPPER CHECK ==")
for g in (-0.175, 0.0, 1.745):
    d.qpos[5] = g
    mujoco.mj_forward(m, d)
    dist = np.linalg.norm(d.xpos[jaw] - d.site_xpos[site])
    print(f"gripper {g:6.3f}  jaw-to-gripperframe distance {dist:.4f}")
