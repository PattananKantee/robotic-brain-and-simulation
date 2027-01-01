"""Scripted policy: ปิดกริปเปอร์แล้ว 'กด' ลงบนผ้าที่วางอยู่บนโต๊ะ -> ลากผ้าไปเหนือน้ำ -> ลากซิกแซกเช็ดจนแห้ง
  (ลากด้วยแรงเสียดทานระหว่างปลายนิ้วกับผิวผ้า; ไม่ได้หนีบหรือยกผ้า)
  คุมความลึกด้วยแรงกดผ้ากับโต๊ะ (closed-loop) และแก้ตำแหน่งตามที่ผ้าตามมาจริง
ใช้ตำแหน่งผ้า/น้ำจากซิม (privileged) สร้าง demo ให้โมเดล; โมเดลที่เทรนเห็นแค่ภาพ + state

    pol = ScriptedWiper(env, speed=0.10); a = pol.act()   # เรียกทุก step หลัง env.reset()
"""
import numpy as np, mujoco
from common import to_deg
from wipe_ik import ArmIK
from wipe_env import FPS, HOME_RAD

F_TARGET, KZ_DOWN, KZ_UP = 6.0, 0.0003, 0.0012
Y_CENTER_MAX = 0.115        # ศูนย์กลางผ้าห้ามเกินนี้ ไม่งั้นชนฐานสีน้ำเงิน
MIN_STROKE, X_MIN, X_MAX = 0.10, -0.105, 0.07
MAX_PASSES, DRY_CONFIRM = 14, 15   # เช็ดไปมาได้สูงสุดกี่รอบ / ต้องวัดได้ว่าแห้งต่อเนื่องกี่ step ก่อนปล่อยผ้า
TIP_BELOW = 0.006           # ปลายนิ้วต่ำกว่า site กริปเปอร์เท่านี้ (ม.)
Z_HOVER = 0.05              # ลอยเหนือผิวผ้าเท่านี้ก่อนลงกด


def plan_waypoints(env, row_gap=None):
    """เส้นทางของ 'ศูนย์กลางผ้า' (x, y) เริ่มที่ขอบน้ำแล้วซิกแซกให้ผ้าครอบน้ำทั้งหมด"""
    hx, hy, _ = env.m.geom_size[env.pad]
    if row_gap is None: row_gap = max(0.03, 2 * (hy - 0.02))
    xy = env.cell_xy[env.wet > 0.01]
    xmin, ymin = xy.min(0); xmax, ymax = xy.max(0)
    mx = max(0.0, hx - 0.02)
    x_lo, x_hi = xmin + 0.01 + mx, xmax - 0.01 - mx
    if x_hi - x_lo < MIN_STROKE:                                   # ลากยาวอย่างน้อย 10 ซม. ไปมา
        mid = 0.5 * (x_lo + x_hi) if x_hi >= x_lo else 0.5 * (xmin + xmax)
        x_lo, x_hi = mid - MIN_STROKE / 2, mid + MIN_STROKE / 2
    shift = max(0.0, X_MIN - x_lo) - max(0.0, x_hi - X_MAX); x_lo += shift; x_hi += shift
    my = max(0.0, hy - 0.02)
    y_top, y_bot = min(ymax - 0.015 - my, Y_CENTER_MAX), ymin + 0.015 + my
    if y_top < y_bot: y_top = y_bot = 0.5 * (ymin + ymax)
    y_top = min(y_top, Y_CENTER_MAX); y_bot = min(y_bot, y_top)
    rows = list(np.arange(y_top, y_bot - 1e-6, -row_gap))
    if rows[-1] > y_bot + 0.01: rows.append(y_bot)
    pts = [(x_lo, rows[0])]; left = True
    for k, y in enumerate(rows):
        xb = x_hi if left else x_lo
        pts.append((xb, y))
        if k + 1 < len(rows): pts.append((xb, rows[k + 1]))
        left = not left
    if len(rows) == 1: pts.append((x_lo if pts[-1][0] == x_hi else x_hi, rows[0]))   # แถวเดียว: ไป-กลับ
    return pts


class ScriptedWiper:
    def __init__(self, env, speed=0.10, f_target=F_TARGET):
        self.env = env; self.ik = ArmIK(env.m, env.p); self.f_target = f_target
        self.q = HOME_RAD.copy(); self.q[5] = env.ctrl[5]
        self.ik.d.qpos[self.ik.qa] = self.q; mujoco.mj_kinematics(env.m, self.ik.d)
        f0 = self.ik.d.site_xpos[self.ik.site].copy()
        self.ds = speed / FPS; self.ds_fast = 0.16 / FPS
        self.path = []; self.k = 0; self.dz = 0.0; self.done_hold = 20; self.passes = 0
        self.top = 2 * env.cloth_half[2]; self.zbase = self.top + TIP_BELOW       # z ของ site เมื่อปลายนิ้วแตะผิวผ้า
        c = self._cloth_xy(); self.off = np.zeros(2)
        hv = np.array([c[0], c[1], self.zbase + Z_HOVER])
        p = self._line(f0, f0 + [0, 0, 0.04], fast=True, hold=10)        # ยกขึ้นก่อน
        p = self._line(p, hv, fast=True, hold=5)                          # ไปเหนือกลางผ้า
        self._line(p, [c[0], c[1], self.zbase + 0.008], "move", hold=0)   # ลงเกือบแตะผิวผ้า
        self.path_wipe_start = len(self.path); self.mode = "move"; self.wait_left = 60; self.planned = False
        self.stage = "approach"; self.dry_cnt = 0; self.dry_confirmed = False

    def _cloth_xy(self): return self.env.d.xpos[self.env.cloth_body][:2].copy()

    def _line(self, a, b, mode="move", fast=False, hold=0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / (self.ds_fast if fast else self.ds))))
        for k in range(1, n + 1): self.path.append((a + (b - a) * k / n, mode))
        for _ in range(hold): self.path.append((b.copy(), mode))
        return b

    def _plan_wipe(self):
        """สร้างเส้นทางของ 'ศูนย์กลางผ้า' แล้วแปลงเป็นเป้าหมายของปลายนิ้ว (บวก offset ที่วัดได้)"""
        env = self.env; self.passes += 1
        c = self._cloth_xy(); pts = plan_waypoints(env)
        prev = np.array([c[0], c[1], 0.0]); self.cpath = []          # (cloth xy) เป้าหมายทีละ step
        for x, y in pts:
            b = np.array([x, y, 0.0]); n = max(1, int(np.ceil(np.linalg.norm(b - prev) / self.ds)))
            for k in range(1, n + 1): self.cpath.append((prev + (b - prev) * k / n)[:2])
            prev = b
        self.ci = 0; self.stage = "wipe"; self.planned = True

    @property
    def finished(self): return self.stage == "home" and self.done_hold <= 0

    def _start_release(self):
        """แห้งแล้ว: ยกปลายนิ้วขึ้นจากผ้า (ปล่อยผ้าไว้บนโต๊ะ) แล้วเก็บแขนกลับท่า home"""
        env = self.env; self.dry_confirmed = True
        f = self._frame_xy(); self.ik.d.qpos[self.ik.qa] = env.d.qpos[env.qa]; mujoco.mj_kinematics(env.m, self.ik.d)
        p0 = self.ik.d.site_xpos[self.ik.site].copy(); self.rel = []
        n = 25
        for k in range(1, n + 1): self.rel.append(p0 + [0, 0, 0.07 * k / n])
        self.ri = 0; self.stage = "release"; self.done_hold = 25
        self.q_home = HOME_RAD.copy(); self.q_home[5] = env.m.joint(env.names[5]).range[0] + 0.2 * (env.m.joint(env.names[5]).range[1] - env.m.joint(env.names[5]).range[0])

    def act(self):
        env = self.env
        if self.stage == "approach":
            if self.k < len(self.path):
                tgt, _ = self.path[self.k]; self.k += 1
            else:
                tgt = self.path[-1][0]
                self.dz = float(np.clip(self.dz - KZ_DOWN * 3, -0.02, 0.0)) if env.pad_force < 0.6 * self.f_target else self.dz
                tgt = tgt + [0, 0, self.dz]
                if env.pad_force >= 0.6 * self.f_target or self.wait_left <= 0: self._plan_wipe()
                self.wait_left -= 1
            tgt = np.array(tgt, float)
        if self.stage == "wipe":
            self.dry_cnt = self.dry_cnt + 1 if env._info()["dry"] else 0          # ตัววัดความแห้ง: ต้องแห้งต่อเนื่อง
            if self.dry_cnt >= DRY_CONFIRM or (self.ci >= len(self.cpath) and self.passes >= MAX_PASSES):
                self._start_release()
                return self.act()
            if self.ci >= len(self.cpath):
                if (env.wet > 0.01).sum() == 0: self._start_release(); return self.act()
                self._plan_wipe()                      # ยังไม่แห้ง: เช็ดไปมารอบใหม่เฉพาะที่ยังเปียก
            cxy = self.cpath[min(self.ci, len(self.cpath) - 1)]
            self.ci += 1
            f = self._frame_xy(); c = self._cloth_xy()
            self.off += 0.15 * ((f - c) - self.off)                 # offset ปลายนิ้ว-กลางผ้า (ปรับตามที่ผ้าตามมา)
            e = float(np.clip((self.f_target - env.pad_force) / self.f_target, -1.0, 1.0))
            self.dz = float(np.clip(self.dz - (KZ_DOWN if e > 0 else KZ_UP) * e, -0.02, 0.003))
            tgt = np.array([cxy[0] + self.off[0], cxy[1] + self.off[1], self.zbase + self.dz])
        if self.stage == "release":
            if self.ri < len(self.rel):
                tgt = self.rel[self.ri]; self.ri += 1
                self.q, _, _ = self.ik.solve(tgt, self.q, iters=40, roll=0.0)
            else: self.stage = "home"
        if self.stage == "home":                      # เก็บแขนกลับท่า home (ใน joint space, ค่อยๆ ขยับ)
            dq = self.q_home - self.q; self.q = self.q + np.clip(dq, -0.03, 0.03)
            if np.abs(dq).max() < 0.02: self.done_hold -= 1
        elif self.stage != "release":
            self.q, _, _ = self.ik.solve(tgt, self.q, iters=40, roll=0.0)
        a = np.array([to_deg(env.m, n, v) for n, v in zip(env.names, self.q)])
        a[5] = 0.0 if self.stage in ("approach", "wipe") else to_deg(env.m, env.names[5], self.q_home[5])   # ตอนเช็ดกริปเปอร์ปิด; ตอนปล่อย/เก็บแขนเปิดเล็กน้อย
        return a

    def _frame_xy(self):
        env = self.env; self.ik.d.qpos[self.ik.qa] = env.d.qpos[env.qa]; mujoco.mj_kinematics(env.m, self.ik.d)
        return self.ik.d.site_xpos[self.ik.site][:2].copy()
