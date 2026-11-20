import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path('scene_pickplace.xml')
print("== JOINTS ==")
for i in range(m.njnt):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
    print(i, name, "type", m.jnt_type[i], "range", np.round(m.jnt_range[i], 3))
print("\n== ACTUATORS ==")
for i in range(m.nu):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    print(i, name, "ctrlrange", np.round(m.actuator_ctrlrange[i], 3))
print("\n== BODIES ==")
for i in range(m.nbody):
    print(i, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i))
print("\n== SITES ==")
for i in range(m.nsite):
    print(i, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i))
print("\ntimestep:", m.opt.timestep)
