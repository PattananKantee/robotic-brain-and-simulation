"""สร้าง wipe_scene.xml จาก scene.xml: เอาผ้า/probe ออก ใส่ตารางช่องน้ำ (1x1 ซม.) บนโต๊ะ

    python make_wipe_scene.py          # ได้ wipe_scene.xml
ช่องน้ำ (wet_i_j) เป็น geom บางๆ ไม่ชนกับอะไร สีโปร่งใสตามความเปียก WipeEnv ปรับความโปร่งใสตามความเปียกของแต่ละช่อง
"""
import re
X0, X1, Y0, Y1, CELL = -0.12, 0.08, 0.02, 0.16, 0.01     # บริเวณที่น้ำเกิดได้ (เมตร)
DT = 1 / 30 / 16                                          # 16 substep ต่อ 1 control step (30 Hz)

s = open("scene.xml", encoding="utf-8").read()
s = re.sub(r"\s*<!-- ผ้า:.*?-->\s*<flexcomp.*?</flexcomp>", "\n", s, flags=re.S)
s = re.sub(r"\s*<body name=\"probe\".*?</body>", "\n", s, flags=re.S)
s = re.sub(r'<option timestep="[^"]*"', f'<option timestep="{DT:.7f}"', s)
nx, ny = int(round((X1 - X0) / CELL)), int(round((Y1 - Y0) / CELL))
cells = ["    <!-- ช่องน้ำ %dx%d (ขนาดช่อง %.0f มม.) -->" % (nx, ny, CELL * 1000)]
for i in range(nx):
    for j in range(ny):
        x = X0 + (i + 0.5) * CELL; y = Y0 + (j + 0.5) * CELL
        cells.append(f'    <geom name="wet_{i}_{j}" type="box" size="{CELL/2:.4f} {CELL/2:.4f} 0.0003" '
                     f'pos="{x:.4f} {y:.4f} 0.0003" rgba="0.12 0.42 0.95 0" contype="0" conaffinity="0"/>')
s = s.replace("    <!-- ผนังด้านซ้าย", "\n".join(cells) + "\n\n    <!-- ผนังด้านซ้าย", 1)
cloth = """    <!-- ผ้าเช็ดสีชมพู 15x15x3.3 ซม. (อิสระบนโต๊ะ): แขนกดด้านบนแล้วลากไปเช็ด -->
    <body name="cloth" pos="0.0 0.0 0.0166">
      <freejoint name="cloth_free"/>
      <geom name="cloth" type="box" size="0.075 0.075 0.0165" rgba="0.98 0.78 0.74 1" friction="1.2 0.005 0.0001" mass="0.1"/>
    </body>

"""
s = s.replace("    <!-- ผนังด้านซ้าย", cloth + "    <!-- ผนังด้านซ้าย", 1)
contact = """
  <contact>
    <!-- ผ้า-โต๊ะ: ลื่นกว่าผ้า-ปลายนิ้ว (1.2) ไม่งั้นลากผ้าไม่ได้ -->
    <pair geom1="cloth" geom2="table" condim="3" friction="0.4 0.4 0.005 0.0001 0.0001" solref="0.03 1"/>
  </contact>
"""
s = s.replace("</mujoco>", contact + "</mujoco>")
open("wipe_scene.xml", "w", encoding="utf-8").write(s)
print(f"เขียน wipe_scene.xml: {nx}x{ny} ช่อง, timestep={DT:.6f}")
