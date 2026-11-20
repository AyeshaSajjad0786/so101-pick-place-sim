import os, time
import mujoco
from expert import m, d

print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"))
r = mujoco.Renderer(m, height=240, width=320)
mujoco.mj_forward(m, d)

t = time.time()
for _ in range(20):
    r.update_scene(d, camera="top")
    r.render()
print("seconds per render:", round((time.time() - t) / 20, 3))
