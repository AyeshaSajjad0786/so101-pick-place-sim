import time
import mujoco
from PIL import Image
from expert import m, d

r = mujoco.Renderer(m, height=240, width=320)
mujoco.mj_forward(m, d)

def bench(name, shadow, reflection, save=None):
    t = time.time()
    for _ in range(10):
        r.update_scene(d, camera="top")
        # flags are set after update_scene so they are not overwritten
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadow
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = reflection
        img = r.render()
    print(f"{name:28s} {round((time.time() - t) / 10, 3)} s per picture")
    if save:
        Image.fromarray(img).save(save)

bench("default (shadow+reflection)", True, True, "bench_default.png")
bench("no shadow", False, True)
bench("no reflection", True, False)
bench("no shadow, no reflection", False, False, "bench_flat.png")
