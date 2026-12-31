"""WipeEnv: แขน SO-101 เช็ดน้ำบนโต๊ะใน MuJoCo

น้ำ = ตารางช่อง 1x1 ซม. แต่ละช่องมีค่าความเปียก 0..1 (วาดเป็นสีฟ้าโปร่งใส)
เช็ด = แผ่นเช็ดที่ปลายแขนกดสัมผัสโต๊ะ (แรงปกติ > MIN_FORCE) ช่องที่อยู่ใต้แผ่นจะแห้งลงด้วยอัตรา WIPE_RATE ต่อวินาที
ตัววัดความแห้ง (info):
    wet_fraction  = ความเปียกรวมที่เหลือ / ตอนเริ่ม  (0 = แห้งสนิท)
    wet_area_cm2  = พื้นที่ช่องที่ยังเปียก > 0.1
    dry           = wet_fraction < DRY_FRAC และไม่มีช่องไหนเปียก > 0.3
action  = เป้าหมาย joint 6 ค่า ตามหน่วย lerobot (องศา, gripper 0-100)
obs     = {"images": {"top","side"} (ถ้าสั่ง render), "state": 6 ค่าหน่วยเดียวกับ action}
"""
import numpy as np, mujoco
from common import JOINTS, START_DEG, to_rad, to_deg, arm_handles, load_params, apply_params, rate_limit

X0, Y0, CELL, NX, NY = -0.12, 0.02, 0.01, 20, 14
WIPE_RATE, MIN_FORCE, DRY_FRAC, FPS, SUBSTEPS = 4.0, 0.05, 0.03, 30, 16
HOME_RAD = np.array([0, -1.2, 1.2, 0.9, 0, 0.0])


class WipeEnv:
    def __init__(self, scene="wipe_scene.xml", arm="w", params="arm_params.json", img_hw=(480, 640), max_steps=450,
                 servo_kp=300.0):
        self.m = mujoco.MjModel.from_xml_path(scene); self.p = arm + "_"
        self.params = load_params(params); apply_params(self.m, self.p, self.params)
        if not self.params and servo_kp:      # ยังไม่มี arm_params.json (fit จากแขนจริง): ใช้ servo นุ่มกว่าค่า repo
            from common import ARM_JOINTS, set_servo   # kp=998 แข็งเกินไป แผ่นเช็ดกดโต๊ะแรงหลายสิบนิวตัน (ค่าชั่วคราว)
            for j in ARM_JOINTS: set_servo(self.m, self.p, j, kp=servo_kp, kv=2.0 * np.sqrt(servo_kp / 998.0) * 1.3)
        self.d = mujoco.MjData(self.m)
        self.qa, self.da, self.aid = arm_handles(self.m, self.p)
        self.names = [self.p + j for j in JOINTS]
        self.vmax = np.array([self.params.get(j, {}).get("vmax", 6.0) for j in JOINTS]); self.vmax[5] = 6.0
        self.pad = self.m.geom(self.p + "wiper").id; self.table = self.m.geom("table").id
        self.m.geom_priority[self.pad] = 1; self.m.geom_solref[self.pad] = [0.03, 1.0]   # ใช้ค่าสัมผัสของแผ่นเช็ด (นุ่ม)
        self.m.geom_friction[self.pad, 0] = 0.3
        ids = [[self.m.geom(f"wet_{i}_{j}").id for j in range(NY)] for i in range(NX)]
        self.cell_ids = np.array(ids).reshape(-1)
        ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
        self.cell_xy = np.stack([X0 + (ii.reshape(-1) + .5) * CELL, Y0 + (jj.reshape(-1) + .5) * CELL], 1)
        self.cell_xyz = np.c_[self.cell_xy, np.zeros(len(self.cell_xy))]
        self.dt = self.m.opt.timestep; self.max_steps = max_steps
        self.img_hw = img_hw; self._renderer = None
        self.rng = np.random.default_rng(0)

    # ---------- reset ----------
    def reset(self, seed=None, render=False):
        if seed is not None: self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        q0 = HOME_RAD.copy(); q0[5] = to_rad(self.m, self.names[5], START_DEG["gripper"])
        self.d.qpos[self.qa] = q0; self.d.ctrl[self.aid] = q0; self.ctrl = q0.copy()
        self.wet = self._make_puddle()
        self.w0 = self.wet.sum(); self.t = 0; self.prev_sum = self.w0; self.pad_force = 0.0
        for _ in range(60): mujoco.mj_step(self.m, self.d)
        self._paint()
        return self._obs(render), self._info()

    def _make_puddle(self):
        r = self.rng
        a, b = r.uniform(0.03, 0.065), r.uniform(0.025, 0.05); th = r.uniform(0, np.pi)
        ext_x = np.hypot(a * np.cos(th), b * np.sin(th)) + 0.01; ext_y = np.hypot(a * np.sin(th), b * np.cos(th)) + 0.01
        cx = r.uniform(X0 + ext_x, X0 + NX * CELL - ext_x); cy = r.uniform(Y0 + ext_y, Y0 + NY * CELL - ext_y)
        c, s = np.cos(th), np.sin(th); dx, dy = self.cell_xy[:, 0] - cx, self.cell_xy[:, 1] - cy
        u, v = (c * dx + s * dy) / a, (-s * dx + c * dy) / b
        rr = np.sqrt(u ** 2 + v ** 2) * (1 + 0.12 * r.standard_normal(len(u)).clip(-1, 1))
        self.puddle = dict(center=(cx, cy), a=a, b=b, theta=th)
        return r.uniform(0.75, 1.0) * np.clip((1.0 - rr) / 0.12, 0, 1)

    def _paint(self):
        self.m.geom_rgba[self.cell_ids, 3] = 0.8 * np.clip(self.wet, 0, 1)

    # ---------- step ----------
    def step(self, action, render=False):
        goal = np.array([to_rad(self.m, n, v) for n, v in zip(self.names, action)])
        for _ in range(SUBSTEPS):
            self.ctrl = rate_limit(self.ctrl, goal, self.vmax, self.dt)
            self.d.ctrl[self.aid] = self.ctrl
            mujoco.mj_step(self.m, self.d)
            self._wipe()
        self.t += 1; self._paint()
        cur = self.wet.sum(); reward = 10.0 * (self.prev_sum - cur) / self.w0 - 0.001; self.prev_sum = cur
        info = self._info(); terminated = bool(info["dry"]); truncated = self.t >= self.max_steps
        if terminated: reward += 1.0
        return self._obs(render), float(reward), terminated, truncated, info

    def _wipe(self):
        f = np.zeros(6); n = 0.0
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            if {c.geom1, c.geom2} == {self.pad, self.table}:
                mujoco.mj_contactForce(self.m, self.d, k, f); n += f[0]
        self.pad_force = n
        if n < MIN_FORCE: return
        R = self.d.geom_xmat[self.pad].reshape(3, 3); rel = self.cell_xyz - self.d.geom_xpos[self.pad]
        loc = rel @ R                                       # = R.T @ rel สำหรับทุกช่อง
        hx, hy, hz = self.m.geom_size[self.pad]
        inside = (np.abs(loc[:, 0]) < hx) & (np.abs(loc[:, 1]) < hy) & (np.abs(loc[:, 2]) < hz + 0.006)
        self.wet[inside] = np.maximum(0.0, self.wet[inside] - WIPE_RATE * self.dt)

    # ---------- obs / info ----------
    def state_deg(self):
        q = self.d.qpos[self.qa]
        return np.array([to_deg(self.m, n, v) for n, v in zip(self.names, q)])

    def _obs(self, render):
        o = {"state": self.state_deg()}
        if render: o["images"] = {c: self.render(c) for c in ("top", "side")}
        return o

    def render(self, cam="top"):
        if self._renderer is None: self._renderer = mujoco.Renderer(self.m, *self.img_hw)
        self._renderer.update_scene(self.d, camera=cam); return self._renderer.render().copy()

    def _info(self):
        w = self.wet; frac = float(w.sum() / max(self.w0, 1e-9))
        return dict(wet_fraction=frac, wet_area_cm2=float((w > 0.1).sum() * (CELL * 100) ** 2),
                    dry=bool(frac < DRY_FRAC and (w > 0.3).sum() == 0), pad_force=float(self.pad_force), t=self.t)
