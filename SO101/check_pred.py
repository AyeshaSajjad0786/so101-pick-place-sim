import sys
from pathlib import Path
import numpy as np, torch
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset

NAME = sys.argv[1]
MODEL = Path.home() / "projects/digital_twin/models" / NAME / "pretrained_model"
ROOT = Path.home() / "projects/digital_twin/datasets/so101_pickplace_50"

cfg = ACTConfig.from_pretrained(MODEL); cfg.device = "cpu"
policy = ACTPolicy.from_pretrained(MODEL, config=cfg); policy.eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
    preprocessor_overrides={"device_processor": {"device": "cpu"}})
ds = LeRobotDataset("local/so101_pickplace_50", root=ROOT)

print("MODEL:", NAME)
rows = []
for i in (0, 1, 5, 10, 25, 50, 75, 100, 125, 150, 200, 250, 300):
    item = ds[i]
    obs = {"observation.images.top": item["observation.images.top"],
           "observation.state": item["observation.state"]}
    policy.reset(); pre.reset(); post.reset()
    with torch.inference_mode():
        act = post(policy.select_action(pre(obs))).detach().cpu().numpy().reshape(-1)[:6]
    s = item["observation.state"].numpy(); a = item["action"].numpy()
    rows.append((act - s, a - s, act - a))
    print(f"f{i:3d} wrist_flex: state {s[3]:6.3f} demo {a[3]:6.3f} model {act[3]:6.3f} | gripper: state {s[5]:5.2f} demo {a[5]:5.2f} model {act[5]:5.2f}")
M, D, E = (np.abs(np.array([r[k] for r in rows])).mean(axis=0) for k in range(3))
print("mean |model - state|:", np.round(M, 3))
print("mean |demo  - state|:", np.round(D, 3))
print("mean |model - demo| :", np.round(E, 3))
