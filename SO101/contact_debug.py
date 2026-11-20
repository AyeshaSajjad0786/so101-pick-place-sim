import numpy as np, mujoco
from expert import m, d, ik, OPEN, CLOSED
from task import reset, CUBE_START

site = m.site("gripperframe").id
cube_b = m.body("cube").id

def show(tag):
    R = d.site_xmat[site].reshape(3, 3)
    c = R.T @ (d.body("cube").xpos - d.site_xpos[site]) * 1000
    print(f"  [{tag}] grip={d.qpos[5]:+.3f}  cube_in_frame_mm=({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})")
    f = np.zeros(6)
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        if cube_b in (b1, b2):
            other = b2 if b1 == cube_b else b1
            mujoco.mj_contactForce(m, d, i, f)
            print(f"      touches {m.body(other).name}  depth={-con.dist*1000:.1f}mm  force={f[0]:.2f}N")

def advance(end, seconds, every=None):
    start = d.ctrl.copy()
    n = int(seconds / m.opt.timestep)
    k = int(every / m.opt.timestep) if every else None
    for i in range(n):
        d.ctrl[:] = start + (end - start) * (i + 1) / n
        mujoco.mj_step(m, d)
        if k and (i + 1) % k == 0:
            show(f"t={(i+1)*m.opt.timestep:.2f}s")

def trial(off):
    reset(m, d)
    d.ctrl[:] = 0
    cx, cy = CUBE_START
    q = np.zeros(5)
    q, _, _ = ik(np.array([cx, cy, 0.08]), q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    zdir = d.site_xmat[site].reshape(3, 3)[:, 2].copy()
    print(f"\n=== off={off*1000:+.1f} mm  closing direction (world)={np.round(zdir,2)}")
    tgt = np.array([cx, cy, 0.012]) - off * zdir
    q, _, _ = ik(tgt, q)
    advance(np.concatenate([q, [OPEN]]), 1.5)
    show("after down")
    advance(np.concatenate([q, [CLOSED]]), 1.0, every=0.25)
    q2, _, _ = ik(np.array([tgt[0], tgt[1], 0.08]), q)
    advance(np.concatenate([q2, [CLOSED]]), 1.5)
    advance(d.ctrl.copy(), 0.5)
    z = d.body("cube").xpos[2]
    print(f"  final cube z={z:.3f}  ->", "LIFTED" if z > 0.03 else "no")

for off in (0.0, 0.0125, -0.0125):
    trial(off)
