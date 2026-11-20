import numpy as np
import mujoco
from PIL import Image
from expert import m, d
from task import reset

# Put the scene in its start state (cube position fixed)
reset(m, d)

# Render the "top" camera at a small size to save memory
renderer = mujoco.Renderer(m, height=240, width=320)
renderer.update_scene(d, camera="top")
img = renderer.render()  # numpy array, shape (240, 320, 3)

print("shape:", img.shape, "dtype:", img.dtype)
print("min/max/mean:", img.min(), img.max(), round(float(img.mean()), 1))
Image.fromarray(img).save("render_test.png")
print("saved render_test.png")
