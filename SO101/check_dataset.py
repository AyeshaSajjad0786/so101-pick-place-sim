import sys
from pathlib import Path
import numpy as np
from PIL import Image
from lerobot.datasets import LeRobotDataset

NAME = sys.argv[1] if len(sys.argv) > 1 else "so101_test_1ep"
ROOT = Path.home() / "projects/digital_twin/datasets" / NAME

ds = LeRobotDataset(f"local/{NAME}", root=ROOT)
print("frames:", len(ds), "| episodes:", ds.num_episodes, "| fps:", ds.fps)

item = ds[0]
for k, v in item.items():
    print(f"{k:25s}", getattr(v, "shape", v), getattr(v, "dtype", ""))

# Action range per joint over the whole dataset
acts = np.stack([ds[i]["action"].numpy() for i in range(len(ds))])
print("action min:", np.round(acts.min(0), 2))
print("action max:", np.round(acts.max(0), 2))

# Save the first, middle and last image to look at them
for i in [0, len(ds) // 2, len(ds) - 1]:
    img = ds[i]["observation.images.top"]           # float tensor, (C, H, W), 0..1
    arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(f"check_frame_{i}.png")
    print("saved check_frame_%d.png" % i)
