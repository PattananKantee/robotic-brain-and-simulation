"""รัน 1 episode: scripted policy เช็ดน้ำ แล้วบันทึกวิดีโอ (top + side) และเส้นความแห้ง

    python run_wipe_demo.py --seed 3 --out wipe_demo.mp4
"""
import argparse, numpy as np, imageio
from wipe_env import WipeEnv
from wipe_policy import ScriptedWiper

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="wipe_demo.mp4")
ap.add_argument("--speed", type=float, default=0.10)
a = ap.parse_args()

env = WipeEnv(img_hw=(432, 640))
obs, info = env.reset(seed=a.seed, render=True)
pol = ScriptedWiper(env, speed=a.speed)
frames = [np.hstack([obs["images"]["top"], obs["images"]["side"]])]; curve = [info["wet_fraction"]]
while True:
    obs, r, term, trunc, info = env.step(pol.act(), render=True)
    frames.append(np.hstack([obs["images"]["top"], obs["images"]["side"]])); curve.append(info["wet_fraction"])
    if term or trunc or pol.finished: break
for _ in range(15): frames.append(frames[-1])
imageio.mimsave(a.out, frames, fps=30)
print(f"seed {a.seed}: {info['t']} steps ({info['t']/30:.1f} s)  wet_fraction={info['wet_fraction']:.3f}  dry={info['dry']}")
print("wet_fraction ทุก 1 วินาที:", " ".join(f"{c:.2f}" for c in curve[::30]))
imageio.imwrite(a.out.replace(".mp4", "_first.png"), frames[0]); imageio.imwrite(a.out.replace(".mp4", "_last.png"), frames[-1])
mid = frames[len(frames) // 2]; imageio.imwrite(a.out.replace(".mp4", "_mid.png"), mid)
print("บันทึก", a.out)
