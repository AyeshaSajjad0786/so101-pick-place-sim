import mujoco, numpy as np

m = mujoco.MjModel.from_xml_path("scene_pickplace.xml")
d = mujoco.MjData(m)

site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
adr = m.jnt_qposadr[jid]
fixed, moving = [26, 28], [30]

def local_verts(gs):
    out = []
    R_s, p_s = d.site_xmat[site].reshape(3, 3), d.site_xpos[site]
    for g in gs:
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[a:a + n]
        w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        out.append((w - p_s) @ R_s)   # coordinates in gripperframe
    return np.vstack(out)

def show(name, v):
    v = v[np.abs(v[:, 0]) < 0.03] * 1000   # only vertices near the aim point
    if len(v) == 0:
        print(f"  {name}: no vertices near aim point"); return
    print(f"  {name}: x[{v[:,0].min():6.1f},{v[:,0].max():6.1f}] "
          f"y[{v[:,1].min():6.1f},{v[:,1].max():6.1f}] "
          f"z[{v[:,2].min():6.1f},{v[:,2].max():6.1f}] mm")

for ang in [1.7, 1.0, 0.5, 0.0, -0.1]:
    d.qpos[adr] = ang
    mujoco.mj_forward(m, d)
    print(f"gripper = {ang}")
    show("fixed ", local_verts(fixed))
    show("moving", local_verts(moving))
