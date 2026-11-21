import sys
import numpy as np
sys.path.insert(0, ".")
from task import CUBE_START

rng = np.random.default_rng(777)
pts = np.array([CUBE_START + rng.uniform(-0.04, 0.04, size=2) for _ in range(150)]) * 100
cx, cy = CUBE_START[0]*100, CUBE_START[1]*100
neg = pts[:, 1] < -1.4
inside = (abs(pts[:, 0]-cx) <= 2) & (abs(pts[:, 1]-cy) <= 2)
print("demos:", len(pts))
print("first start (cm):", pts[0].round(1))
print("y < -1.4 cm:", int(neg.sum()))
print("y >= -1.4 cm:", int((~neg).sum()))
print("inside +-2 cm box:", int(inside.sum()))
print("neg-y AND x between 21 and 25:", int((neg & (pts[:, 0] >= 21) & (pts[:, 0] <= 25)).sum()))
