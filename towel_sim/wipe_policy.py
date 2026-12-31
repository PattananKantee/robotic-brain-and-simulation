"""Scripted policy: ลากแผ่นเช็ดซิกแซกทับบริเวณน้ำ โดยปรับความลึกตามแรงกดที่วัดได้ (closed-loop)
ใช้ข้อมูลตำแหน่งน้ำจากซิม (privileged) สร้าง demo ให้โมเดล; โมเดลที่เทรนเห็นแค่ภาพ + state

    pol = ScriptedWiper(env, speed=0.10); a = pol.act()   # เรียกทุก step หลัง env.reset()
action หน่วยเดียวกับ env.step (องศา, gripper 0-100)
"""
import numpy as np, mujoco
from common import to_deg
from wipe_ik import ArmIK
from wipe_env import FPS, HOME_RAD

Z_UP, F_TARGET, KZ_DOWN, KZ_UP = 0.035, 6.0, 0.0003, 0.0012


def plan_waypoints(env, row_gap=0.04):
    xy = env.cell_xy[env.wet > 0.05]
    xmin, ymin = xy.min(0); xmax, ymax = xy.max(0)
    x_lo, x_hi = xmin + 0.01, xmax - 0.01
    if x_hi < x_lo: x_lo = x_hi = 0.5 * (xmin + xmax)
    y_top, y_bot = ymax - 0.015, ymin + 0.015
    if y_top < y_bot: y_top = y_bot = 0.5 * (ymin + ymax)
    rows = list(np.arange(y_top, y_bot - 1e-6, -row_gap))
    if rows[-1] > y_bot + 0.01: rows.append(y_bot)
    pts = [(x_lo, rows[0], Z_UP, False), (x_lo, rows[0], 0.0, True)]
    left = True
    for k, y in enumerate(rows):
        xa, xb = (x_lo, x_hi) if left else (x_hi, x_lo)
        pts.append((xb, y, 0.0, True))
        if k + 1 < len(rows): pts.append((xb, rows[k + 1], 0.0, True))
        left = not left
    pts.append((pts[-1][0], pts[-1][1], Z_UP, False))
    return pts


class ScriptedWiper:
    def __init__(self, env, speed=0.10, f_target=F_TARGET):
        self.env = env; self.ik = ArmIK(env.m, env.p); self.f_target = f_target
        self.q = HOME_RAD.copy(); self.q[5] = env.ctrl[5]
        self.ik.d.qpos[self.ik.qa] = self.q; mujoco.mj_kinematics(env.m, self.ik.d)
        p0 = self.ik.d.site_xpos[self.ik.site].copy()
        self.ds = speed / FPS; self.passes = 0
        self.path = []; self.k = 0; self.dz = 0.0; self.done_hold = 20
        self._extend(p0)
        self.wait_left = 40

    def _extend(self, start):
        """ต่อเส้นทางซิกแซกใหม่จากตำแหน่งปัจจุบันทับบริเวณที่ยังเปียก"""
        prev = start; self.passes += 1
        if not self.path: self.path.append((start, False))
        for x, y, z, wipe in plan_waypoints(self.env):
            b = np.array([x, y, z]); n = max(1, int(np.ceil(np.linalg.norm(b - prev) / self.ds)))
            for k in range(1, n + 1): self.path.append((prev + (b - prev) * k / n, wipe))
            prev = b
        self.wait_left = 40

    @property
    def finished(self): return self.k >= len(self.path) and self.done_hold <= 0

    def act(self):
        env = self.env
        if self.k < len(self.path):
            tgt, wipe = self.path[self.k]
            # ลงแตะโต๊ะก่อนค่อยเริ่มลากแถวแรก: รอที่เดิมจนแรงกดถึงครึ่งเป้า (สูงสุด 40 step)
            if wipe and self.wait_left > 0 and env.pad_force < 0.5 * self.f_target:
                self.wait_left -= 1
            else:
                if wipe: self.wait_left = 0
                self.k += 1
        elif self.env.wet.max() > 0.10 and self.passes < 4:     # ยังมีช่องเปียกเหลือ: เช็ดซ้ำเฉพาะบริเวณที่เหลือ
            self._extend(self.path[-1][0]); return self.act()
        else:
            tgt, wipe = self.path[-1]; self.done_hold -= 1
        tgt = tgt.copy()
        if wipe:      # ปรับความลึกตามแรงกด: ยังไม่แตะ -> ลดลง, กดแรงไป -> ยกขึ้น
            e = (self.f_target - env.pad_force) / self.f_target       # >0: กดน้อยไป -> ลง, <0: กดแรงไป -> ยก
            self.dz = float(np.clip(self.dz - (KZ_DOWN if e > 0 else KZ_UP) * e, -0.010, 0.003))
            tgt[2] += self.dz
        self.q, e, er = self.ik.solve(tgt, self.q, iters=40)
        return np.array([to_deg(env.m, n, v) for n, v in zip(env.names, self.q)])
