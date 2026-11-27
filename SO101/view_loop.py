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

import os
RAND = float(os.environ.get("RAND", "0.02"))
rng = np.random.default_rng(SEED)
n_trial = 0
with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
        n_trial += 1
        reset(m, d, randomize=RAND, rng=rng)
        policy.reset(); pre.reset(); post.reset()
        tracker = HoldTracker(m)
        result = "FAIL (time out)"
        t_frame = time.time()
        for step in range(MAX_STEPS):
            if not v.is_running():
                result = "window closed"
                break
            if step % STEPS_PER_FRAME == 0:
                with torch.inference_mode():
                    act = post(policy.select_action(pre(get_obs())))
                d.ctrl[:6] = act.detach().cpu().numpy().reshape(-1)[:6]
            mujoco.mj_step(m, d)
            if tracker.update(m, d):
                result = "SUCCESS"
                break
            if step % STEPS_PER_FRAME == STEPS_PER_FRAME - 1:
                v.sync()
                wait = 0.04 - (time.time() - t_frame)
                if wait > 0:
                    time.sleep(wait)
                t_frame = time.time()
        print("trial", n_trial, "result:", result, flush=True)
        if result == "window closed":
            break
        end = time.time() + 2.0
        while time.time() < end and v.is_running():
            v.sync()
            time.sleep(0.05)
