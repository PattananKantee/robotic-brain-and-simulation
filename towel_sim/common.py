"""ตัวช่วยร่วมสำหรับสคริปต์จูนค่า (แขน SO-101 ใน MuJoCo เทียบกับแขนจริงจาก lerobot)

หน่วย: ฝั่ง lerobot ใช้องศา (use_degrees=True) ส่วน gripper เป็น 0-100
       ฝั่ง MuJoCo ใช้เรเดียน แปลงด้วย to_rad / to_deg ด้านล่าง
"""
import json, os
import numpy as np
import mujoco

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM_JOINTS = JOINTS[:5]

# ท่าเริ่มต้นสำหรับทดสอบ step response (องศา; gripper 0-100) ตรงกับท่า home ในซิม
START_DEG = {"shoulder_pan": 0.0, "shoulder_lift": -69.0, "elbow_flex": 69.0,
             "wrist_flex": 52.0, "wrist_roll": 0.0, "gripper": 20.0}
# ขนาด step (องศา) ต่อ joint: ไป +A แล้ว -A แล้วกลับ
STEP_DEG = {"shoulder_pan": 20.0, "shoulder_lift": 15.0, "elbow_flex": 15.0,
            "wrist_flex": 20.0, "wrist_roll": 30.0}

# ค่าเริ่มต้นของพารามิเตอร์ servo ต่อ joint (มาจาก repo SO-ARM100)
DEFAULT_PARAMS = {"kp": 998.22, "kv": 2.731, "frictionloss": 0.052, "vmax": 6.0, "delay": 0.02}


def to_rad(model, joint_name, v):
    """ค่าจาก lerobot -> ค่า joint ในซิม (เรเดียน). joint_name เป็นชื่อเต็มในโมเดล"""
    if joint_name.endswith("gripper"):
        lo, hi = model.joint(joint_name).range
        return lo + (v / 100.0) * (hi - lo)
    return np.radians(v)


def to_deg(model, joint_name, q):
    if joint_name.endswith("gripper"):
        lo, hi = model.joint(joint_name).range
        return (q - lo) / (hi - lo) * 100.0
    return np.degrees(q)


def arm_handles(model, prefix=""):
    """คืน (qpos_addr, dof_addr, actuator_id) ต่อ joint ตามลำดับ JOINTS"""
    qa, da, aid = [], [], []
    for n in JOINTS:
        name = f"{prefix}{n}"
        j = model.joint(name)
        qa.append(int(j.qposadr[0])); da.append(int(j.dofadr[0]))
        aid.append(model.actuator(name).id)
    return qa, da, aid


def set_servo(model, prefix, joint, kp=None, kv=None, frictionloss=None):
    name = f"{prefix}{joint}"
    a = model.actuator(name).id
    d = int(model.joint(name).dofadr[0])
    if kp is not None:
        model.actuator_gainprm[a, 0] = kp
        model.actuator_biasprm[a, 1] = -kp
    if kv is not None:
        model.actuator_biasprm[a, 2] = -kv
    if frictionloss is not None:
        model.dof_frictionloss[d] = frictionloss


def load_params(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def apply_params(model, prefix, params):
    for j in ARM_JOINTS:
        p = params.get(j)
        if p:
            set_servo(model, prefix, j, p.get("kp"), p.get("kv"), p.get("frictionloss"))


def rate_limit(ctrl, goal, vmax, dt):
    """จำลองความเร็วสูงสุดของ servo: ctrl ขยับเข้าหา goal ได้ไม่เกิน vmax*dt ต่อ step"""
    step = np.clip(goal - ctrl, -vmax * dt, vmax * dt)
    return ctrl + step
