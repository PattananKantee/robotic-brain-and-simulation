"""แปลง demos_raw เป็น LeRobot dataset (รันใน env lerobot / WSL)

    python to_lerobot.py --raw demos_raw --root ~/datasets/wipe_sim --repo-id local/wipe_sim
"""
import argparse, glob, os
import numpy as np, imageio

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

NAMES = [f"{j}.pos" for j in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]]
ap = argparse.ArgumentParser()
ap.add_argument("--raw", nargs="+", default=["demos_raw"], help="โฟลเดอร์ demos_raw หนึ่งหรือหลายอัน"); ap.add_argument("--root", required=True); ap.add_argument("--repo-id", default="local/wipe_sim")
ap.add_argument("--task", default="Wipe the water spill"); ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()

eps = sorted(e for r in a.raw for e in glob.glob(os.path.join(r, "ep_*")))
if os.path.exists(a.root):
    raise SystemExit(f"{a.root} มีอยู่แล้ว: LeRobotDataset.create ต้องการโฟลเดอร์ใหม่ ลบหรือเปลี่ยนชื่อ --root ก่อน")
first = imageio.mimread(os.path.join(eps[0], "top.mp4"), memtest=False)[0]
H, W, _ = first.shape
img = {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]}
features = {"observation.state": {"dtype": "float32", "shape": (6,), "names": NAMES},
            "action": {"dtype": "float32", "shape": (6,), "names": NAMES},
            "observation.images.top": img, "observation.images.side": img}
ds = LeRobotDataset.create(repo_id=a.repo_id, fps=a.fps, features=features, root=a.root, robot_type="so101_follower", use_videos=True)
for k, e in enumerate(eps):
    z = np.load(os.path.join(e, "data.npz"))
    top = imageio.mimread(os.path.join(e, "top.mp4"), memtest=False); side = imageio.mimread(os.path.join(e, "side.mp4"), memtest=False)
    T = min(len(z["action"]), len(top), len(side), len(z["state"]))
    for t in range(T):
        ds.add_frame({"observation.state": z["state"][t], "action": z["action"][t],
                      "observation.images.top": top[t], "observation.images.side": side[t], "task": a.task})
    ds.save_episode()
    if (k + 1) % 20 == 0: print(f"{k+1}/{len(eps)} episodes")
(getattr(ds, "finalize", None) or getattr(ds, "consolidate"))()
print("เสร็จ:", a.root)
