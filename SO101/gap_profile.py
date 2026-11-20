import numpy as np, mujoco

m = mujoco.MjModel.from_xml_path("scene_pickplace.xml")
d = mujoco.MjData(m)
site = m.site("gripperframe").id
adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]

def verts(gs):
    R, p = d.site_xmat[site].reshape(3, 3), d.site_xpos[site]
    out = []
    for g in gs:
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        w = d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T
        out.append((w - p) @ R)
    return np.vstack(out) * 1000   # mm, gripperframe axes

for ang in (0.10, 0.30):
    d.qpos[adr] = ang
    mujoco.mj_forward(m, d)
    F, M = verts([26, 28]), verts([30])
    F = F[np.abs(F[:, 1]) < 8]
    M = M[np.abs(M[:, 1]) < 8]
    print(f"\ngripper = {ang}   (x = along the jaws, + is toward the tips)")
    print(" x range (mm)   fixed face z   moving face z   gap")
    for lo in range(-30, 10, 6):
        f = F[(F[:, 0] >= lo) & (F[:, 0] < lo + 6)]
        mv = M[(M[:, 0] >= lo) & (M[:, 0] < lo + 6)]
        if len(f) == 0 or len(mv) == 0:
            print(f" {lo:4d} to {lo+6:3d}        -              -            -")
            continue
        fz, mz = f[:, 2].max(), mv[:, 2].min()
        print(f" {lo:4d} to {lo+6:3d}     {fz:7.1f}       {mz:7.1f}     {mz-fz:6.1f}")
