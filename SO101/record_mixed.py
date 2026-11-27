import sys, io, contextlib
from pathlib import Path
import numpy as np
import mujoco
import expert
from expert import m, d
from lerobot.datasets import LeRobotDataset

# Usage: python record_demos.py <number of demos> <dataset folder name>
N_EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 1
NAME = sys.argv[2] if len(sys.argv) > 2 else "so101_pickplace_test"
ROOT = Path.home() / "projects/digital_twin/datasets" / NAME

FPS = 25
STEPS_PER_FRAME = 20            # 20 steps * 0.002 s = 0.04 s = 25 fps
H, W = 240, 320                 # camera image size
TASK = "pick the object and place it in the green box"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]

# The time step must fit the fps exactly
assert abs(m.opt.timestep * STEPS_PER_FRAME * FPS - 1.0) < 1e-9

# Positions of the 6 robot joints inside d.qpos (the cube has its own joint)
QADR = [m.joint(n).qposadr[0] for n in JOINTS]

# Random cube start (+-2 cm) with a fixed seed, so the demos can be repeated
orig_reset = expert.reset
rng = np.random.default_rng(int(__import__("os").environ.get("DEMO_SEED", "123")))
expert.reset = lambda mm, dd: orig_reset(mm, dd, randomize=float(__import__("os").environ.get("RAND", "0.02")), rng=rng)

renderer = mujoco.Renderer(m, height=H, width=W)

def record_episode():
    """Run the expert once and collect one dict per frame (in memory)."""
    frames = []

    def on_step(i):
        if i % STEPS_PER_FRAME == 0:
            renderer.update_scene(d, camera="top")
            # Flat look: no shadow and no reflection (faster, and no ghost shape)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            frames.append({
                "observation.images.top": renderer.render().copy(),
                "observation.state": d.qpos[QADR].astype(np.float32),
                "action": d.ctrl[:6].astype(np.float32),
                "task": TASK,
            })

    with contextlib.redirect_stdout(io.StringIO()):   # hide the expert's prints
        ok = expert.run(view=False, on_step=on_step)
    return ok, frames

features = {
    "observation.images.top": {"dtype": "video", "shape": (H, W, 3),
                               "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
    "action": {"dtype": "float32", "shape": (6,), "names": JOINTS},
}

if ROOT.exists():
    sys.exit(f"Folder exists: {ROOT}. Choose another name or delete it.")

dataset = LeRobotDataset.create(
    repo_id=f"local/{NAME}", fps=FPS, features=features,
    root=ROOT, robot_type="so101_sim", use_videos=True,
)

saved, tried = 0, 0
while saved < N_EPISODES and tried < 3 * N_EPISODES:
    tried += 1
    __import__("task").SHAPE = ["cube", "sphere", "cylinder", "block"][saved % 4]
    print("shape:", __import__("task").SHAPE, flush=True)
    ok, frames = record_episode()
    if not ok:                  # a failed demo is thrown away
        print(f"try {tried}: FAIL, skipped", flush=True)
        continue
    for fr in frames:
        dataset.add_frame(fr)
    dataset.save_episode()
    saved += 1
    print(f"demo {saved}/{N_EPISODES} saved ({len(frames)} frames)", flush=True)

dataset.finalize()              # must be called, or the files are incomplete
print("done. saved:", saved, "folder:", ROOT)
