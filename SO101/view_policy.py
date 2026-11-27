import sys, time
from pathlib import Path
import numpy as np
import torch
import mujoco
import mujoco.viewer

import expert
from expert import m, d
from task import reset, HoldTracker
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

# Usage: python view_policy.py <model folder name> <seed>
NAME = sys.argv[1]
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
MODEL = Path.home() / "projects/digital_twin/models" / NAME / "pretrained_model"

STEPS_PER_FRAME = 20
H, W = 240, 320
MAX_STEPS = 10000
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]
QADR = [m.joint(n).qposadr[0] for n in JOINTS]

cfg = ACTConfig.from_pretrained(MODEL)
cfg.device = "cpu"
policy = ACTPolicy.from_pretrained(MODEL, config=cfg)
policy.eval()
pre, post = make_pre_post_processors(
    policy_cfg=cfg, pretrained_path=MODEL,
    preprocessor_overrides={"device_processor": {"device": "cpu"}},
)

renderer = mujoco.Renderer(m, height=H, width=W)

def get_obs():
    renderer.update_scene(d, camera="top")
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    img = renderer.render().copy()
    img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    state = torch.from_numpy(d.qpos[QADR].astype(np.float32))
    return {"observation.images.top": img, "observation.state": state}

rng = np.random.default_rng(SEED)
reset(m, d, randomize=0.02, rng=rng)
policy.reset(); pre.reset(); post.reset()
tracker = HoldTracker(m)
result = "FAIL (time out)"

with mujoco.viewer.launch_passive(m, d) as v:
    t_frame = time.time()
    for step in range(MAX_STEPS):
        if not v.is_running():
            result = "window closed"
            break
        if step % STEPS_PER_FRAME == 0:
            with torch.inference_mode():
                if step % (STEPS_PER_FRAME * 100) == 0:
                    obs_cache = pre(get_obs())
                act = post(policy.select_action(obs_cache))
            d.ctrl[:6] = act.detach().cpu().numpy().reshape(-1)[:6]
        mujoco.mj_step(m, d)
        if tracker.update(m, d):
            result = "SUCCESS"
            break
        if step % STEPS_PER_FRAME == STEPS_PER_FRAME - 1:
            v.sync()
            # slow down to real time if the computer is faster than 25 fps
            wait = 0.04 - (time.time() - t_frame)
            if wait > 0:
                time.sleep(wait)
            t_frame = time.time()
    v.sync()
    print("result:", result, "| steps:", step, "| time (s):", round(step * m.opt.timestep, 1))
    print('Trial finished. Window stays open. Close the window to exit.')
    while v.is_running():
        v.sync()
        time.sleep(0.05)
