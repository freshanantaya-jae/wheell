# คู่มือนำไปรันบนเครื่องรถเข็น (`nuc_deploy` → `#NUC 29`)

โฟลเดอร์นี้เตรียมทุกอย่างไว้พร้อมแล้ว เมื่อไปถึงรถเข็นทำตามนี้ได้เลยครับ:

---

## 1. คัดลอกโฟลเดอร์นี้ไปที่ `#NUC 29`
คัดลอกไฟล์ทั้งหมดใน `nuc_deploy` รวมถึงโฟลเดอร์ `sounds/` ไปไว้ที่เช่น `/home/robot/suona_audio` (หรือ `~/suona_audio`) โดยต้องมี `sounds_config.yaml` และไฟล์ WAV อยู่ตามโฟลเดอร์เดิม จากนั้นให้สิทธิ์รัน:
```bash
cd ~/suona_audio
chmod +x run_on_nuc.sh
```

## 2. ทดสอบเสียงและแพ็กเกจบน `#NUC 29` (ครั้งแรก)
```bash
source ~/ros2_ws/install/setup.bash
python3 check_nuc_ready.py
```
`check_nuc_ready.py` plays test tones. Run it only during a stationary maintenance test after stopping the legacy audio renderer; skip it while the existing alert sound is active.
ถ้าขาด `pygame` หรือ `yaml` ให้ลงครั้งเดียวด้วย:
```bash
pip install pygame pyyaml numpy
```

## 3. ลำดับการเปิดระบบรถเข็น (ใช้คู่กับคู่มือเพื่อน)
ในทุก Terminal ที่เปิด ROS 2 ให้ source ROS/workspace รุ่นเดียวกับระบบและตั้ง `ROS_DOMAIN_ID=50` ก่อนเปิด node:
```bash
source /opt/ros/humble/setup.bash  # ใช้ distro ที่ติดตั้งจริง
source ~/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=50
```
1. **#NUC 31 (กล้องซ้าย):**
   ```bash
   ros2 launch orbbec_camera gemini_330_series_low_cpu.launch.py camera_name:=left_camera
   ```
2. **#NUC 29 (กล้องขวา):**
   ```bash
   ros2 launch orbbec_camera gemini_330_series_low_cpu.launch.py camera_name:=right_camera
   ```
3. **#NUC 29 (TF2 + `yolo_merge_node`):**
   ```bash
   ros2 launch point_sound_hrtf suona.launch.py
   ```
4. **#NUC 29 (YOLO):**
   ```bash
   ros2 launch yolo_bringup yolo.launch.py
   ```
5. **#NUC 29 (Python spatial audio bridge — เป็นตัวเลือกแทน audio node เดิม):**
   ```bash
   cd ~/suona_audio
   ./run_on_nuc.sh
   ```
   ค่าเริ่มต้น `audio_enabled: false` ใช้ตรวจ topic/debug ก่อน หากต้องการให้ bridge เล่นเสียง ให้หยุด audio renderer เดิมก่อน แล้วจึงตั้ง `audio_enabled: true` และ restart bridge ห้ามเปิด renderer สองตัวพร้อมกัน

## 4. ปรับค่าหรือชื่อ Topic โดยไม่ต้องแก้โค้ด Python
เปิดแก้ไฟล์ `nuc_config.yaml` ได้เลย ระบบตั้ง `prefer_merged_detection_topic: true` และปิด `allow_raw_detection_fallback` ไว้โดยค่าเริ่มต้น: bridge จะรอ `/yolo/merged/detections_3d` (เฟรม `base_link`) และเตือนครั้งเดียวหากยังไม่พบ เพื่อป้องกันพิกัดกล้องดิบผิด หากยืนยันแล้วว่า raw topic เป็น `base_link` จึงค่อยเปิด fallback เอง ค่า `use_wav_category_sounds: true` ใช้ WAV สำหรับ `Bicycle`, `Vehicle_Car` และ `Obstacle`; เสียงคนยังใช้ตัวสร้างเสียงจาก ML Map ส่วน WAV ที่หายจะ fallback เป็นเสียงสังเคราะห์
และดูผล JSON ที่ระบบคำนวณแบบ Real-time ได้ด้วย:
```bash
ros2 topic echo /suona/audio_debug
```

## 5. เก็บ feedback จากภาพจริงเพื่อปรับ Machine Learning
1. เปิด terminal บน NUC29 และโหลด ROS environment/โดเมนเดียวกับระบบ:
   ```bash
   source /opt/ros/humble/setup.bash  # หรือ jazzy ตาม ROS ที่ติดตั้ง
   source ~/ros2_ws/install/setup.bash
   export ROS_DOMAIN_ID=50
   ```
2. ตั้ง `audio_enabled: false` ใน `nuc_config.yaml` แล้ว restart เฉพาะ bridge เพื่อให้ยังส่งข้อมูล debug แต่ไม่เล่นเสียงเตือนซ้อน
3. รันตัวเก็บ feedback บน NUC 29:
   ```bash
   cd ~/suona_audio
   python3 ml_impression_trainer.py --collect-live
   ```
4. เมื่อมีคนอยู่ในภาพ กด Enter เพื่อฟังเสียง 3 แบบ เลือกเสียงที่สื่อภาพได้ตรงที่สุด และให้คะแนนความตรงกับความสบายหู เก็บอย่างน้อย 5 ตัวอย่าง
5. เทรนจากข้อมูลที่เลือกจริง:
   ```bash
   python3 ml_impression_trainer.py --train
   ```
6. ตั้ง `audio_enabled: true` แล้ว restart bridge เพื่อใช้ weights ใหม่จาก `ml_map_weights.json`

ถ้าต้องการดูผลภาพ/เสียงที่ bridge ส่งออก ใช้ `ros2 topic echo /suona/audio_debug`; ข้อความมี `visual_cues` และ `audio_cues` สำหรับแต่ละ detection ที่กำลังเตือน
