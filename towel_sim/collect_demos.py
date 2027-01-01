"""เก็บ demo จาก scripted policy หลาย episode (เก็บเฉพาะ episode ที่เช็ดแห้งสำเร็จ)

    python collect_demos.py --n 300 --out demos_raw --size 240 320 --seed0 0
ต่อ episode จะได้โฟลเดอร์ demos_raw/ep_00000/ ที่มี top.mp4, side.mp4, data.npz (state, action, สถิติความแห้ง)
เก็บต่อจากเดิมได้: ถ้ามี episode เลขเดิมอยู่แล้วจะข้าม (รันซ้ำด้วยคำสั่งเดิมได้)
สุ่มต่อ episode: รูปร่าง/ตำแหน่งน้ำ, แสง, ตำแหน่ง-มุมกล้อง, สีน้ำ/โต๊ะ, ความเร็วเช็ด (0.07-0.13 ม./วินาที)
"""
import argparse, os, time, numpy as np, imageio
from wipe_env import WipeEnv
from wipe_policy import ScriptedWiper

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300, help="จำนวน episode ที่ต้องการ (นับเฉพาะที่สำเร็จ)")
ap.add_argument("--out", default="demos_raw"); ap.add_argument("--size", type=int, nargs=2, default=[240, 320], metavar=("H", "W"))
ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--no-rand", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
env = WipeEnv(img_hw=tuple(a.size)); env.domain_rand = not a.no_rand
done = len([d for d in os.listdir(a.out) if d.startswith("ep_") and os.path.exists(f"{a.out}/{d}/data.npz")])
seed = a.seed0 + done + 10000 * 0; tried = 0; t0 = time.time()
print(f"มีอยู่แล้ว {done} episode; เป้าหมาย {a.n}")
while done < a.n:
    rng = np.random.default_rng(seed); obs, info = env.reset(seed=seed, render=True)
    pol = ScriptedWiper(env, speed=float(rng.uniform(0.07, 0.13)))
    top, side, st, act = [obs["images"]["top"]], [obs["images"]["side"]], [obs["state"]], []
    while True:
        action = pol.act(); act.append(action)
        obs, r, term, trunc, info = env.step(action, render=True)
        if term or trunc or pol.finished: break
        top.append(obs["images"]["top"]); side.append(obs["images"]["side"]); st.append(obs["state"])
    tried += 1; seed += 1
    if not info["dry"]:
        print(f"  seed {seed-1}: ไม่แห้ง (wet_fraction={info['wet_fraction']:.3f}) ทิ้ง"); continue
    d = f"{a.out}/ep_{done:05d}"; os.makedirs(d, exist_ok=True)
    imageio.mimsave(f"{d}/top.mp4", top, fps=30); imageio.mimsave(f"{d}/side.mp4", side, fps=30)
    np.savez(f"{d}/data.npz", state=np.array(st, np.float32), action=np.array(act, np.float32),
             wet_fraction=info["wet_fraction"], seed=seed - 1)
    done += 1
    if done % 10 == 0 or done == a.n:
        print(f"{done}/{a.n} สำเร็จ (ลอง {tried} ครั้ง)  ใช้เวลา {time.time()-t0:.0f} วินาที")
