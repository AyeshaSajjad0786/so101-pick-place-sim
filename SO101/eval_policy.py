import sys, time
from pathlib import Path
import numpy as np
import torch
import mujoco

import expert                      # loads the scene (m, d) like record_demos.py
from expert import m, d
from task import reset, HoldTracker
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

# Usage: python eval_policy.py <model folder name> <n trials> <seed>
NAME = sys.argv[1]                         # act_run1 or bc_run1
N_TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1000   # must not be 123 or 0
RAND = float(__import__("os").environ.get("RAND", "0.02"))
MODEL = Path.home() / "projects/digital_twin/models" / NAME / "pretrained_model"

# Same settings as record_demos.py
STEPS_PER_FRAME = 20            # 25 fps
H, W = 240, 320
MAX_STEPS = 10000               # 20 s (the expert needs about 13.5 s)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]
QADR = [m.joint(n).qposadr[0] for n in JOINTS]

# Load the policy on CPU
cfg = ACTConfig.from_pretrained(MODEL)
cfg.device = "cpu"
import os
if os.environ.get("NAS"):
    cfg.n_action_steps = int(os.environ["NAS"])
    print("n_action_steps =", cfg.n_action_steps, flush=True)
policy = ACTPolicy.from_pretrained(MODEL, config=cfg)
policy.eval()
pre, post = make_pre_post_processors(
    policy_cfg=cfg, pretrained_path=MODEL,
    preprocessor_overrides={"device_processor": {"device": "cpu"}},
)

renderer = mujoco.Renderer(m, height=H, width=W)
DIAG = {}

import atexit, os as _os
VIDEO = _os.environ.get("VIDEO", "")
FRAMES = []
def _save_video():
    if not VIDEO or not FRAMES:
        return
    import av
    h, w = FRAMES[0].shape[:2]
    c = av.open(VIDEO, "w")
    try:
        st = c.add_stream("libx264", rate=25)
    except Exception:
        st = c.add_stream("mpeg4", rate=25)
    st.width, st.height, st.pix_fmt = w, h, "yuv420p"
    for f in FRAMES:
        for pkt in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            c.mux(pkt)
    for pkt in st.encode():
        c.mux(pkt)
    c.close()
    print("video saved:", VIDEO, len(FRAMES), "frames")
atexit.register(_save_video)

def get_obs():
    renderer.update_scene(d, camera="top")
    # Flat look, the same as in the recording
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    img = renderer.render().copy()                       # (H, W, 3) uint8
    if VIDEO:
        FRAMES.append(np.repeat(np.repeat(img, 2, axis=0), 2, axis=1))
    img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0   # (3, H, W) in 0..1
    _mod = __import__("os").environ.get("IMGMOD", "")
    if _mod:
        kind, val = _mod.split(":")
        val = float(val)
        if kind == "bright":
            img = (img * val).clamp(0, 1)
        elif kind == "noise":
            img = (img + torch.randn_like(img) * val).clamp(0, 1)
        elif kind == "shift":
            img = torch.roll(img, shifts=(int(val), int(val)), dims=(1, 2))
    state = torch.from_numpy(d.qpos[QADR].astype(np.float32))      # (6,)
    return {"observation.images.top": img, "observation.state": state}

def run_trial(rng, first=False):
    reset(m, d, randomize=RAND, rng=rng)
    policy.reset(); pre.reset(); post.reset()
    tracker = HoldTracker(m)
    DIAG['best'] = 9.0; DIAG['gmax'] = -9.0
    DIAG.pop('close', None); DIAG.pop('opened', None)
    for step in range(MAX_STEPS):
        if step % STEPS_PER_FRAME == 0:
            obs = pre(get_obs())
            if first and step == 0:
                for k, v in obs.items():
                    print("input", k, tuple(v.shape) if hasattr(v, "shape") else v, getattr(v, "dtype", ""))
            with torch.inference_mode():
                act = post(policy.select_action(obs))
            act = act.detach().cpu().numpy().reshape(-1)[:6]
            if first and step == 0:
                print("first action:", np.round(act, 3))
            d.ctrl[:6] = act
            if act[5] > 1.0:
                DIAG['opened'] = True
            if DIAG.get('opened') and act[5] < 0.5 and 'close' not in DIAG:
                DIAG['close'] = True
                R = d.site('gripperframe').xmat.reshape(3, 3)
                cf = R.T @ (d.body(__import__("task").SHAPE).xpos - d.site('gripperframe').xpos) * 1000
                print(f"  closing starts t={step*m.opt.timestep:.1f}s: cube in gripper frame (mm) = ({cf[0]:.0f}, {cf[1]:.0f}, {cf[2]:.0f}) | aim height = {d.site('gripperframe').xpos[2]*1000:.0f} mm", flush=True)
            DIAG['best'] = min(DIAG['best'], float(np.linalg.norm(d.site('gripperframe').xpos - d.body(__import__("task").SHAPE).xpos)))
            DIAG['gmax'] = max(DIAG['gmax'], float(act[5]))
            if first and (step // STEPS_PER_FRAME) % 25 == 0:
                g = d.site('gripperframe').xpos; c = d.body(__import__("task").SHAPE).xpos
                print(f't={step*m.opt.timestep:5.1f}s dist={np.linalg.norm(g-c):.3f} '
                      f'grip_act={act[5]:.2f} grip_real={d.qpos[QADR[5]]:.2f} '
                      f'cube=({c[0]:.3f},{c[1]:.3f},{c[2]:.3f})')
        mujoco.mj_step(m, d)
        if tracker.update(m, d):
            return True, step, tracker.count
    return False, MAX_STEPS, tracker.count

rng = np.random.default_rng(SEED)
wins = 0
t0 = time.time()
for i in range(N_TRIALS):
    ok, steps, held = run_trial(rng, first=(i == 0))
    wins += ok
    print('closest gripper-cube distance (m):', round(DIAG['best'], 3), '| max gripper action:', round(DIAG['gmax'], 2))
    cx, cy, cz = d.body(__import__("task").SHAPE).xpos
    print(f"trial {i+1}/{N_TRIALS}: {'SUCCESS' if ok else 'FAIL'} | steps {steps} | "
          f"cube end ({cx:.3f}, {cy:.3f}, {cz:.3f}) | {time.time()-t0:.0f}s", flush=True)
print(f"{NAME}: {wins}/{N_TRIALS} success = {100*wins/N_TRIALS:.0f}%  (seed {SEED})")
