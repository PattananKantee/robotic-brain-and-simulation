วางไฟล์ทั้งหมดในโฟลเดอร์นี้ลงใน towel_sim (ข้าง scene.xml และ assets)
ยอมให้เขียนทับ so101_white.xml, so101_black.xml, common.py (ของใหม่มีแผ่นเช็ดที่ปลายแขน)

  python make_wipe_scene.py                       # สร้าง wipe_scene.xml (มีอยู่แล้วในแพ็ก ไม่ต้องรันก็ได้)
  python run_wipe_demo.py --seed 3 --out wipe_demo.mp4
  python eval_scripted.py --n 20
