import re, mujoco

base = open("scene.xml", encoding="utf-8").read()
elast = re.search(r'\s*<elasticity[^>]*/>', base)
edge = re.search(r'<edge[^>]*/>', base)
assert elast and edge, "ไม่พบ <elasticity> หรือ <edge> ใน scene.xml"

no_elast = base.replace(elast.group(0), "")
variants = {
    "A ไม่มี elasticity (เหลือแต่ edge damping)": no_elast,
    "B edge equality แทน elasticity": no_elast.replace(
        edge.group(0), '<edge equality="true" damping="0.1"/>'),
    "C elasticity นิ่มมาก young=1e2": base.replace(
        elast.group(0), '\n      <elasticity young="1e2" poisson="0.2" damping="0.05"/>'),
    "D elasticity เดิม แต่ปิดแรงโน้มถ่วง": base.replace(
        "<option ", '<option gravity="0 0 0" ', 1),
}

def run(xml, seconds=1.0):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(int(seconds / m.opt.timestep)):
        t0 = d.time
        mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return f"ไม่เสถียรที่ t≈{t0 + m.opt.timestep:.4f}s"
    z = d.flexvert_xpos[:, 2]
    return f"เสถียร 1 วินาที | z ต่ำสุด..สูงสุด = {z.min():.4f} .. {z.max():.4f}"

for name, xml in variants.items():
    try:
        print(f"{name}: {run(xml)}")
    except Exception as e:
        print(f"{name}: error -> {e}")