import mujoco
import numpy as np
import os
SHAPE = os.environ.get("SHAPE", "cube")
SHAPES = ["cube", "sphere", "cylinder", "block"]
Z0 = {"cube": 0.0125, "sphere": 0.0125, "cylinder": 0.0125, "block": 0.0125}

BOX_CENTER = np.array([0.15, 0.2])   # same as target_box in scene_pickplace.xml
INNER_HALF = 0.06                    # inside size of the box walls
MAX_CUBE_Z = 0.04                    # cube resting in the box is about 0.0225
CUBE_START = np.array([0.22, 0.0])   # same as cube in the scene file

def reset(m, d, randomize=0.0, rng=None):
    """Put everything back to the start. randomize = max offset in meters."""
    mujoco.mj_resetData(m, d)
    xy = CUBE_START.copy()
    if randomize > 0:
        rng = rng or np.random.default_rng()
        xy = xy + rng.uniform(-randomize, randomize, size=2)
    for i, s in enumerate(SHAPES):
        try:
            adr = m.joint(s + "_joint").qposadr[0]
        except Exception:
            continue
        p = xy if s == SHAPE else (0.8, -0.8 + 0.2 * i)
        d.qpos[adr:adr + 3] = [p[0], p[1], Z0[s]]
        d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)

def is_success(m, d):
    x, y, z = d.body(SHAPE).xpos
    inside = abs(x - BOX_CENTER[0]) < INNER_HALF and abs(y - BOX_CENTER[1]) < INNER_HALF
    return bool(inside and z < MAX_CUBE_Z)


HOLD_TIME = 1.0  # seconds the cube must stay in the box


class HoldTracker:
    """Counts how long the cube has stayed in the box in a row."""

    def __init__(self, m, hold_time=HOLD_TIME):
        # Number of simulation steps needed (1.0 s / 0.002 s = 500)
        self.needed = int(round(hold_time / m.opt.timestep))
        self.count = 0

    def update(self, m, d):
        """Call once after every mj_step. Returns True when the hold is complete."""
        if is_success(m, d):
            self.count += 1
        else:
            self.count = 0  # the cube left the box, so start again
        return self.count >= self.needed
