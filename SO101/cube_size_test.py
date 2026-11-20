import numpy as np, mujoco
from expert import m, d, ik, OPEN
from task import reset, CUBE_START

site = m.site("gripperframe").id
cube_g = m.body("cube").geomadr[0]
cube_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")]

def advance(end, seconds):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)

def frame_mm():
    R = d.site_xmat[site].reshape(3, 3)
    return R.T @ (d.body("cube").xpos - d.site_xpos[site]) * 1000

def trial(width):
    hs = width / 2
    m.geom_size[cube_g] = [hs, hs, hs]
    reset(m, d)
    d.qpos[cube_adr + 2] = hs
    mujoco.mj_forward(m, d)
    closed = 0.10 - (23.3 - (width * 1000 - 1.5)) / 76
    off, zg = hs, hs - 0.003
    cx, cy = CUBE_START
    d.ctrl[:] = 0
    q = np.zeros(5)
    q, _, _ = ik(np.array([cx, cy, 0.08]), q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    zdir = d.site_xmat[site].reshape(3, 3)[:, 2].copy()
    tgt = np.array([cx, cy, zg]) - off * zdir
    q, _, _ = ik(tgt, q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    advance(np.concatenate([q, [closed]]), 1.5)
    advance(d.ctrl.copy(), 0.5)
    c = frame_mm()
    g = d.qpos[5]
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [closed]]), 2.0)
    advance(d.ctrl.copy(), 0.5)
    z = d.body("cube").xpos[2]
    res = "LIFTED" if z > 0.03 else "no"
    print(f"width={width*1000:4.1f}mm closed={closed:+.3f} | hold: cube=({c[0]:.0f},{c[1]:.0f},{c[2]:.1f}) "
          f"grip={g:+.3f} | final z={z:.3f} {res}")

for width in (0.025, 0.022, 0.020, 0.018):
    trial(width)
