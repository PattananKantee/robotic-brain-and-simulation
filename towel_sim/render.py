import mujoco, imageio

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=432, width=896)

fps = 30
every = int(1 / fps / model.opt.timestep)
frames = []
before = None

for i in range(int(4.0 / model.opt.timestep)):          # 4 วินาที
    if data.time > 1.0:
        if before is None:
            before = data.flexvert_xpos.mean(axis=0).copy()   # ตำแหน่งผ้าก่อนเริ่มดัน
        data.mocap_pos[0, 1] += 0.00005                        # ดันไป +y ช้าๆ (~0.1 m/s)
    mujoco.mj_step(model, data)
    if i % every == 0:
        renderer.update_scene(data, camera="top")
        frames.append(renderer.render().copy())

after = data.flexvert_xpos.mean(axis=0)
print("ผ้าก่อนดัน:", before)
print("ผ้าหลังดัน:", after)
print("เลื่อนไป (x,y,z):", after - before)

imageio.mimsave("towel_top.mp4", frames, fps=fps)
imageio.imwrite("towel_top.png", frames[-1])