"""รัน 1 episode: scripted policy เช็ดน้ำ แล้วบันทึกวิดีโอ (top + side) และเส้นความแห้ง

    python run_wipe_demo.py --seed 3 --out wipe_demo.mp4
"""
import argparse, numpy as np, imageio
from PIL import Image, ImageDraw
from wipe_env import WipeEnv
from wipe_policy import ScriptedWiper

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="wipe_demo.mp4")
ap.add_argument("--speed", type=float, default=0.10)
a = ap.parse_args()

env = WipeEnv(img_hw=(432, 640))
obs, info = env.reset(seed=a.seed, render=True)
pol = ScriptedWiper(env, speed=a.speed)
def overlay(img, info, stage, confirmed):
    """ตัววัดความแห้งซ้อนบนภาพ: แถบความเปียกที่เหลือ + สถานะ"""
    im = Image.fromarray(img); dr = ImageDraw.Draw(im); w = im.width
    dr.rectangle([0, 0, w, 34], fill=(0, 0, 0))
    frac = info["wet_fraction"]; dr.rectangle([150, 9, 150 + 300, 25], outline=(255, 255, 255))
    dr.rectangle([150, 9, 150 + int(300 * min(1, frac)), 25], fill=(40, 120, 255))
    dr.text((8, 10), "wet remaining", fill=(255, 255, 255)); dr.text((460, 10), f"{100*frac:5.1f}%   max cell {info['max_cell']:.2f}", fill=(255, 255, 255))
    lab, col = (("DRY - CONFIRMED", (60, 230, 90)) if confirmed else ("DRY?" if info["dry"] else "WIPING", (255, 200, 60) if info["dry"] else (255, 120, 90)))
    if stage in ("release", "home") : lab = "DRY - releasing cloth / going home" if stage == "release" else "DRY - returning home"
    dr.text((760, 10), lab + f"   [{stage}]", fill=col)
    return np.array(im)
frames = [overlay(np.hstack([obs["images"]["top"], obs["images"]["side"]]), info, "approach", False)]; curve = [info["wet_fraction"]]
while True:
    obs, r, term, trunc, info = env.step(pol.act(), render=True)
    frames.append(overlay(np.hstack([obs["images"]["top"], obs["images"]["side"]]), info, pol.stage, pol.dry_confirmed)); curve.append(info["wet_fraction"])
    if term or trunc or pol.finished: break
for _ in range(30): frames.append(frames[-1])
imageio.mimsave(a.out, frames, fps=30)
print(f"seed {a.seed}: {info['t']} steps ({info['t']/30:.1f} s)  wet_fraction={info['wet_fraction']:.3f}  dry={info['dry']}")
print("wet_fraction ทุก 1 วินาที:", " ".join(f"{c:.2f}" for c in curve[::30]))
imageio.imwrite(a.out.replace(".mp4", "_first.png"), frames[0]); imageio.imwrite(a.out.replace(".mp4", "_last.png"), frames[-1])
mid = frames[len(frames) // 2]; imageio.imwrite(a.out.replace(".mp4", "_mid.png"), mid)
print("บันทึก", a.out)
