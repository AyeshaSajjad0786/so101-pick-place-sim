import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from lerobot.datasets import LeRobotDataset

NAME = sys.argv[1] if len(sys.argv) > 1 else "so101_pickplace_50"
ROOT = Path.home() / "projects/digital_twin/datasets" / NAME

# 1) Counts from the metadata file
info = json.load(open(ROOT / "meta/info.json"))
print("info:", {k: info[k] for k in ("total_episodes", "total_frames", "fps") if k in info})

# 2) Read the data tables directly (no video decoding, so it is fast)
files = sorted((ROOT / "data").glob("chunk-*/file-*.parquet"))
df = pd.concat([pd.read_parquet(f) for f in files])
per_ep = df.groupby("episode_index").size()
print("parquet files:", len(files), "| rows:", len(df))
print("episodes:", per_ep.shape[0], "| frames per episode min/max:", per_ep.min(), per_ep.max())

act = np.stack(df["action"].to_numpy())
st = np.stack(df["observation.state"].to_numpy())
print("NaN in action / state:", bool(np.isnan(act).any()), bool(np.isnan(st).any()))
print("action min:", np.round(act.min(0), 2))
print("action max:", np.round(act.max(0), 2))

# 3) First picture of 4 different demos, side by side
ds = LeRobotDataset(f"local/{NAME}", root=ROOT)
starts = df.groupby("episode_index")["index"].min().to_numpy()
tiles = []
for e in [0, 1, 2, 3]:
    img = ds[int(starts[e])]["observation.images.top"]   # float tensor (C, H, W)
    tiles.append((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
Image.fromarray(np.hstack(tiles)).save("check_starts.png")
print("saved check_starts.png")
