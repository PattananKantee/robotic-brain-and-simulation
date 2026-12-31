"""IK แบบ damped least squares: ตำแหน่งปลายแผ่นเช็ด (3) + ให้ปลายนิ้วชี้ลงตรงๆ (2) = 5 สมการ / 5 joint"""
import numpy as np, mujoco
from common import JOINTS, ARM_JOINTS, arm_handles


class ArmIK:
    def __init__(self, model, prefix):
        self.m = model; self.p = prefix
        self.qa, self.da, self.aid = arm_handles(model, prefix)
        self.body = model.body(f"{prefix}gripper").id
        self.site = model.site(f"{prefix}wiper_tip").id
        jid = [model.joint(f"{prefix}{n}").id for n in JOINTS]
        self.lo = model.jnt_range[jid, 0].copy(); self.hi = model.jnt_range[jid, 1].copy()
        self.d = mujoco.MjData(model)

    def solve(self, target, q0, tool_down=True, iters=200, tol=5e-4, roll=0.0):
        """target: ตำแหน่งปลายแผ่นเช็ดในพิกัดโลก (3,). q0: ท่าเริ่ม (6 rad). คืน (q6, error_m)"""
        m, d = self.m, self.d
        q = np.array(q0, float).copy(); q[4] = roll
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[self.qa] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            err_p = target - d.site_xpos[self.site]
            zl = d.xmat[self.body].reshape(3, 3)[:, 2]
            err_r = np.cross(zl, np.array([0, 0, 1.0])) if tool_down else np.zeros(3)
            if np.linalg.norm(err_p) < tol and np.linalg.norm(err_r) < 5e-3:
                break
            mujoco.mj_jacSite(m, d, jp, None, self.site)
            mujoco.mj_jacBody(m, d, None, jr, self.body)
            J = np.vstack([jp[:, self.da][:, :4], 0.35 * jr[:, self.da][:, :4]])
            e = np.concatenate([err_p, 0.35 * err_r])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q[:4] = np.clip(q[:4] + 0.8 * dq, self.lo[:4], self.hi[:4])
        d.qpos[self.qa] = q; mujoco.mj_kinematics(m, d)
        err = np.linalg.norm(target - d.site_xpos[self.site])
        zl = d.xmat[self.body].reshape(3, 3)[:, 2]
        return q, float(err), float(np.linalg.norm(np.cross(zl, [0, 0, 1.0])))
