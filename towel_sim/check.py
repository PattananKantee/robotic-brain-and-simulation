import mujoco, numpy as np

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
print("flex verts:", model.nflexvert, "| timestep:", model.opt.timestep)

steps = int(2.0 / model.opt.timestep)
for i in range(steps):
    mujoco.mj_step(model, data)
    z = data.flexvert_xpos[:, 2]
    if not np.isfinite(z).all() or z.max() > 0.5 or data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
        print(f"ไม่เสถียรที่ t={data.time:.4f}s")
        break
else:
    print("เสถียรตลอด 2 วินาที")
    print("z ต่ำสุด/สูงสุดของผ้า:", z.min(), z.max())