import time, io, contextlib
import mujoco
import expert
from expert import m, d

renderer = mujoco.Renderer(m, height=240, width=320)

# A) the expert alone
t = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    expert.run(view=False)
print("A) expert only:          ", round(time.time() - t, 1), "s")

# B) the expert + rendering one picture every 20 steps
frames = []
def on_step(i):
    if i % 20 == 0:
        renderer.update_scene(d, camera="top")
        frames.append(renderer.render().copy())

t = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    expert.run(view=False, on_step=on_step)
print("B) expert + rendering:   ", round(time.time() - t, 1), "s", "| frames:", len(frames))
