"""ทดสอบ scripted policy หลาย seed: อัตราที่เช็ดแห้ง จำนวน step และแรงกด
    python eval_scripted.py --n 20
"""
import argparse, numpy as np
from wipe_env import WipeEnv
from wipe_policy import ScriptedWiper

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=10); ap.add_argument("--speed", type=float, default=0.10)
a = ap.parse_args()
env = WipeEnv(); ok = []; steps = []; fr = []
for seed in range(a.n):
    env.reset(seed=seed); pol = ScriptedWiper(env, speed=a.speed)
    while True:
        o, r, te, tr, i = env.step(pol.act())
        if te or tr or pol.finished: break
    ok.append(i["dry"] and pol.dry_confirmed and np.abs(env.state_deg()-np.array([0,-69,69,52,0,20])).max() < 3); steps.append(i["t"]); fr.append(i["wet_fraction"])
    print(f"seed {seed:3d}: {i['t']:3d} steps ({i['t']/30:4.1f}s)  wet_fraction={i['wet_fraction']:.3f}  dry={i['dry']}  passes={pol.passes}")
print(f"\nแห้งสำเร็จ {sum(ok)}/{a.n}  | เฉลี่ย {np.mean(steps):.0f} steps  | wet_fraction เฉลี่ย {np.mean(fr):.3f}")
