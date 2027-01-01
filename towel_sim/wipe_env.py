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
WIPE_PER_M, MIN_FORCE, MIN_SLIDE, DRY_FRAC, FPS, SUBSTEPS = 1.5, 0.05, 0.01, 0.03, 30, 16
HOME_RAD = np.array([0, -1.2, 1.2, 0.9, 0, 0.0])


class WipeEnv:
    def __init__(self, scene="wipe_scene.xml", arm="w", params="arm_params.json", img_hw=(480, 640), max_steps=1100,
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
        self.pad = self.m.geom("cloth").id; self.table = self.m.geom("table").id
        self.cloth_body = self.m.body("cloth").id; self.cloth_qa = int(self.m.joint("cloth_free").qposadr[0])
        self.cloth_half = self.m.geom_size[self.pad].copy()
        ids = [[self.m.geom(f"wet_{i}_{j}").id for j in range(NY)] for i in range(NX)]
        self.cell_ids = np.array(ids).reshape(-1)
        ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
        self.cell_xy = np.stack([X0 + (ii.reshape(-1) + .5) * CELL, Y0 + (jj.reshape(-1) + .5) * CELL], 1)
        self.cell_xyz = np.c_[self.cell_xy, np.zeros(len(self.cell_xy))]
        self.dt = self.m.opt.timestep; self.max_steps = max_steps
        self.img_hw = img_hw; self._renderer = None
        self.rng = np.random.default_rng(0)
        self.domain_rand = False; self.terminate_on_dry = False
        m = self.m   # ค่ากลางสำหรับคืนค่าก่อนสุ่มใหม่ทุก episode
        self._nom = dict(hl_amb=m.vis.headlight.ambient.copy(), hl_dif=m.vis.headlight.diffuse.copy(),
                         l_dif=m.light_diffuse.copy(), l_dir=m.light_dir.copy(), cam_pos=m.cam_pos.copy(),
                         cam_fovy=m.cam_fovy.copy(), cam_quat=m.cam_quat.copy(), table=m.geom_rgba[self.table].copy(),
                         water=m.geom_rgba[self.cell_ids, :3].copy())

    # ---------- reset ----------
    def reset(self, seed=None, render=False):
        if seed is not None: self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        self._randomize() if self.domain_rand else self._restore_nominal()
        q0 = HOME_RAD.copy(); q0[5] = to_rad(self.m, self.names[5], START_DEG["gripper"])
        self.d.qpos[self.qa] = q0; self.d.ctrl[self.aid] = q0; self.ctrl = q0.copy()
        for _ in range(40):                 # สุ่มน้ำใหม่ถ้าไม่เหลือที่ว่างให้วางผ้า
            self.wet = self._make_puddle()
            if self._place_cloth(): break
        else: raise RuntimeError("วางผ้าไม่ได้")
        self.w0 = self.wet.sum(); self.t = 0; self.prev_sum = self.w0; self.pad_force = 0.0
        for _ in range(60): mujoco.mj_step(self.m, self.d)
        self._paint()
        return self._obs(render), self._info()

    def _place_cloth(self):
        """วางผ้าบนโต๊ะในที่ที่แขนเอื้อมถึงและไม่ทับน้ำ: 'ใกล้' (ลากเช็ดได้เลย) หรือ 'ไกล' (ต้องหยิบไปวาง)"""
        r = self.rng; want_far = r.random() < 0.5; best = None
        wetxy = self.cell_xy[self.wet > 0.05]; h = self.cloth_half[0]
        for _ in range(400):
            cx, cy, yaw = r.uniform(-0.11, 0.08), r.uniform(0.03, 0.115), r.uniform(-0.45, 0.45)
            c, s_ = np.cos(yaw), np.sin(yaw); d = wetxy - [cx, cy]
            loc = np.c_[c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1]]
            if (np.abs(loc) < h + 0.012).all(1).any(): continue                 # ห้ามทับน้ำตอนเริ่ม
            dist = np.linalg.norm(d, axis=1).min()
            score = abs(dist - (0.17 if want_far else 0.105))
            if best is None or score < best[0]: best = (score, cx, cy, yaw, dist)
        if best is None: return False
        _, cx, cy, yaw, dist = best
        a = self.cloth_qa; self.d.qpos[a:a + 3] = [cx, cy, 0.0166]
        self.d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.cloth_info = dict(xy=(cx, cy), yaw=yaw, dist_to_water=float(dist), far=bool(dist > 0.13)); return True

    def _restore_nominal(self):
        m, n = self.m, self._nom
        m.vis.headlight.ambient[:] = n["hl_amb"]; m.vis.headlight.diffuse[:] = n["hl_dif"]
        m.light_diffuse[:] = n["l_dif"]; m.light_dir[:] = n["l_dir"]; m.cam_pos[:] = n["cam_pos"]
        m.cam_fovy[:] = n["cam_fovy"]; m.cam_quat[:] = n["cam_quat"]; m.geom_rgba[self.table] = n["table"]
        m.geom_rgba[self.cell_ids, :3] = n["water"]

    def _randomize(self):
        """สุ่มแสง กล้อง สีน้ำ/โต๊ะ เล็กน้อยทุก episode เพื่อให้โมเดลทนต่อความต่างของภาพ (domain randomization)"""
        self._restore_nominal(); m, n, r = self.m, self._nom, self.rng
        k = r.uniform(0.75, 1.25); m.vis.headlight.ambient[:] = n["hl_amb"] * k; m.vis.headlight.diffuse[:] = n["hl_dif"] * r.uniform(0.7, 1.3)
        m.light_diffuse[:] = n["l_dif"] * r.uniform(0.5, 1.5)
        m.light_dir[:] = n["l_dir"] + r.normal(0, 0.15, size=n["l_dir"].shape)
        m.cam_pos[:] = n["cam_pos"] + r.normal(0, 0.008, size=n["cam_pos"].shape)       # ขยับกล้อง ~ 1 ซม.
        for c in range(m.ncam):
            ang = r.normal(0, np.radians(1.2), 3); q = np.zeros(4); mujoco.mju_euler2Quat(q, ang, "xyz")
            out = np.zeros(4); mujoco.mju_mulQuat(out, n["cam_quat"][c], q); m.cam_quat[c] = out
        m.cam_fovy[:] = n["cam_fovy"] + r.normal(0, 1.0, size=n["cam_fovy"].shape)
        m.geom_rgba[self.table, :3] = np.clip(n["table"][:3] * r.uniform(0.9, 1.1, 3), 0, 1)
        m.geom_rgba[self.cell_ids, :3] = np.clip(n["water"] + r.normal(0, 0.06, 3), 0, 1)

    def _make_puddle(self):
        r = self.rng
        a, b = r.uniform(0.03, 0.065), r.uniform(0.025, 0.05); th = r.uniform(0, np.pi)
        ext_x = np.hypot(a * np.cos(th), b * np.sin(th)) + 0.01; ext_y = np.hypot(a * np.sin(th), b * np.cos(th)) + 0.01
        ext_x = min(ext_x, NX * CELL / 2); ext_y = min(ext_y, NY * CELL / 2)   # ถ้าก้อนน้ำใหญ่เกินบริเวณ ให้วางกึ่งกลาง (ขอบถูกตัดที่ขอบตาราง)
        cx = r.uniform(X0 + ext_x, max(X0 + ext_x, X0 + NX * CELL - ext_x)); cy = r.uniform(Y0 + ext_y, max(Y0 + ext_y, Y0 + NY * CELL - ext_y))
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
        info = self._info(); terminated = bool(info["dry"]) and self.terminate_on_dry; truncated = self.t >= self.max_steps
        if info["dry"]: reward += 0.01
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
        # เช็ดได้ต่อเมื่อผ้า 'ไถล' บนโต๊ะ (วางทับเฉยๆ ไม่ทำให้แห้ง): ความเปียกลดตามระยะที่ผ้าไถลผ่านช่องนั้น
        a = self.cloth_qa; v = np.hypot(*self.d.qvel[self.m.joint("cloth_free").dofadr[0]:][:2])
        if v < MIN_SLIDE: return
        self.wet[inside] = np.maximum(0.0, self.wet[inside] - WIPE_PER_M * v * self.dt)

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
                    max_cell=float(w.max()), dry=bool(frac < DRY_FRAC and (w > 0.3).sum() == 0), pad_force=float(self.pad_force), t=self.t)
