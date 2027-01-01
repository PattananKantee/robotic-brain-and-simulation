ชุดครบ (ผ้าอิสระ + กดลาก + เช็ดไปมาจนแห้ง + กลับ home)
วางทับทุกไฟล์ในโฟลเดอร์ towel_sim ให้ครบ (อย่าวางแค่บางไฟล์):
  so101_white.xml, so101_black.xml, wipe_scene.xml  <- ต้องเป็นตัวใหม่พร้อมกัน ไม่งั้นเจอ KeyError 'cloth'
ทดสอบ: python run_wipe_demo.py --seed 3  /  python eval_scripted.py --n 5
