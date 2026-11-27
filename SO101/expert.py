import sys, time
import mujoco
import mujoco.viewer
import numpy as np
from task import reset, is_success, CUBE_START, BOX_CENTER, HoldTracker, SHAPE

# ---- values you can tune ----
OPEN, CLOSED = 1.5, 0.10     # gripper targets (radians). 0.10 holds the cube, -0.1 crushed it
APPROACH_AXIS = 0            # gripperframe axis that points at the cube (x = 0)
SEG_TIME = 1.5               # seconds per move
GRASP_OFFSET = 0.0125        # shift of the aim point along the closing direction (m)
import os as _o
GRASP_Z = float(_o.environ.get("GRASP_Z", "0.009"))
CLOSE_TIME = 1.5             # slow close
LIFT_TIME = 2.0              # slow lift
# -----------------------------

m = mujoco.MjModel.from_xml_path('scene_pickplace.xml' if (SHAPE == 'cube' and not __import__('os').environ.get('MIXED')) else 'scene_shapes.xml')
d = mujoco.MjData(m)
dk = mujoco.MjData(m)        # separate copy, used only for IK
site = m.site("gripperframe").id
lo, hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
DOWN = np.array([0, 0, -1.0])
W = 0.3                      # weight of the orientation error

def ik(target, q0):
    q = q0.copy()
    for _ in range(2000):
        dk.qpos[:5] = q
        mujoco.mj_forward(m, dk)
        pos_err = target - dk.site_xpos[site]
        axis = dk.site_xmat[site].reshape(3, 3)[:, APPROACH_AXIS]
        rot_err = np.cross(axis, DOWN)
        if np.linalg.norm(pos_err) < 1e-3 and np.linalg.norm(rot_err) < 2e-2:
            break
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, dk, jp, jr, site)
        J = np.vstack([jp[:, :5], W * jr[:, :5]])
        err = np.concatenate([pos_err, W * rot_err])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        q = np.clip(q + 0.5 * dq, lo, hi)
    return q, np.linalg.norm(pos_err), np.linalg.norm(rot_err)

def run(view=False, on_step=None):
    reset(m, d)
    d.ctrl[:] = 0
    viewer = None
    if view:
        viewer = mujoco.viewer.launch_passive(m, d)
    step = [0]

    tracker = HoldTracker(m)  # counts steps the cube stays in the box

    def advance(ctrl_end, seconds):
        ctrl_start = d.ctrl.copy()
        n = int(seconds / m.opt.timestep)
        for i in range(n):
            d.ctrl[:] = ctrl_start + (ctrl_end - ctrl_start) * (i + 1) / n
            if on_step is not None:
                on_step(step[0])  # called before the step, so the data is (state, action)
            mujoco.mj_step(m, d)
            tracker.update(m, d)
            step[0] += 1
            if viewer and step[0] % 10 == 0:
                viewer.sync()
                time.sleep(m.opt.timestep * 10)

    cx, cy = d.body(__import__("task").SHAPE).xpos[:2].copy()   # real cube position (works with randomization)
    bx, by = BOX_CENTER

    # 1) move above the cube, then read the closing direction of the jaws
    q = np.zeros(5)
    q, pe, re = ik(np.array([cx, cy, 0.08]), q)
    print(f"{'above cube':11s} ik pos err {pe:.4f} axis err {re:.3f}")
    advance(np.concatenate([q, [OPEN]]), SEG_TIME)
    zdir = d.site_xmat[site].reshape(3, 3)[:, 2].copy()
    gx = cx - GRASP_OFFSET * zdir[0]
    gy = cy - GRASP_OFFSET * zdir[1]
    gz = GRASP_Z - GRASP_OFFSET * zdir[2]

    # 2) the rest of the waypoints: (name, position, gripper, seconds)
    waypoints = [
        ("at cube",   [gx, gy, gz],   OPEN,   SEG_TIME),
        ("grasp",     None,           CLOSED, CLOSE_TIME),
        ("hold",      None,           CLOSED, 0.5),
        ("lift",      [gx, gy, 0.08], CLOSED, LIFT_TIME),
        ("above box", [bx, by, 0.08], CLOSED, SEG_TIME),
        ("lower",     [bx, by, 0.05], CLOSED, SEG_TIME),
        ("release",   None,           OPEN,   1.0),
        ("retreat",   [bx, by, 0.08], OPEN,   SEG_TIME),
    ]
    for name, pos, grip, secs in waypoints:
        if pos is not None:
            q, pe, re = ik(np.array(pos), q)
            print(f"{name:11s} ik pos err {pe:.4f} axis err {re:.3f}")
        advance(np.concatenate([q, [grip]]), secs)
        if name == "lift":
            print(f"  cube z after lift: {d.body(__import__("task").SHAPE).xpos[2]:.3f}")
    advance(d.ctrl.copy(), 1.0)   # settle
    ok = tracker.count >= tracker.needed  # stayed in the box for 1 s in a row
    print(f"steps in box in a row: {tracker.count} (need {tracker.needed})")
    print("cube position:", np.round(d.body(__import__("task").SHAPE).xpos, 3))
    print("SUCCESS" if ok else "FAIL")
    if viewer:
        viewer.close()
    return ok

if __name__ == "__main__":
    run(view=(len(sys.argv) > 1 and sys.argv[1] == "view"))
