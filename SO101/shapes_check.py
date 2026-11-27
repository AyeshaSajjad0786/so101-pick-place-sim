import mujoco, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
m = mujoco.MjModel.from_xml_path("scene_shapes.xml"); d = mujoco.MjData(m)
SH = ["cube", "sphere", "cylinder", "pyramid"]
Z0 = {"cube": 0.0125, "sphere": 0.0125, "cylinder": 0.0125, "pyramid": 0.0075}
def place(active):
    mujoco.mj_resetData(m, d)
    for i, s in enumerate(SH):
        a = m.joint(s + "_joint").qposadr[0]
        xy = (0.22, 0.0) if s == active else (0.8, -0.8 + 0.2 * i)
        d.qpos[a:a + 3] = [xy[0], xy[1], Z0[s]]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, height=240, width=320)
imgs = []
for s in SH:
    place(s)
    r.update_scene(d, camera="top")
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    imgs.append(r.render().copy())
    for _ in range(500):
        mujoco.mj_step(m, d)
    print(s, "after 1 s:", {k: np.round(d.body(k).xpos, 3).tolist() for k in SH})
plt.imsave("../outputs/shapes_check.png", np.hstack(imgs))
print("saved")
