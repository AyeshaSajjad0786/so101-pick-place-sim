import mujoco, numpy as np

m = mujoco.MjModel.from_xml_path("scene_pickplace.xml")
d = mujoco.MjData(m)

def body_id(name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)

def geoms(b):
    return [g for g in range(m.ngeom)
            if m.geom_bodyid[g] == b
            and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)]

gf = geoms(body_id("gripper"))
gm = geoms(body_id("moving_jaw_so101_v1"))
print("fixed jaw geoms:", gf, " moving jaw geoms:", gm)

jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
adr = m.jnt_qposadr[jid]
fromto = np.zeros(6)

for ang in [1.7, 1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, -0.1]:
    d.qpos[adr] = ang
    mujoco.mj_forward(m, d)
    best = 1e9
    for a in gf:
        for b in gm:
            best = min(best, mujoco.mj_geomDistance(m, d, a, b, 0.5, fromto))
    print(f"gripper={ang:5.2f}  closest gap={best*1000:6.1f} mm")
