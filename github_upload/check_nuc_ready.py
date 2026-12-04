"""
NUC Preflight Check — รันบน #NUC 29 เพื่อตรวจสอบความพร้อมก่อนใช้งานจริง:
  1) ตรวจสอบแพ็กเกจ Python & ROS 2 (numpy, yaml, rclpy, yolo_msgs/yolov8_msgs, audio)
  2) ตรวจสอบไฟล์ ml_map_weights.json และ nuc_config.yaml
  3) ทดสอบส่งเสียง 3D ออกหูฟัง (ซ้าย -> ขวา -> หลังซ้าย)
"""

import os
import shutil
import time
import numpy as np

from spatial_audio_pipeline import (
    SAMPLE_RATE,
    SpatialHRTFConvolver,
    VisualToAudioMapper,
    play_stereo,
    synthesize_from_spectrum,
)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    print("=" * 60)
    print("  SUONA NUC PREFLIGHT CHECK (#NUC 29)")
    print("=" * 60)

    for pkg in ("numpy", "yaml", "rclpy", "pygame", "sounddevice"):
        try:
            __import__(pkg)
            print(f"[OK] Python package: {pkg}")
        except ImportError:
            print(f"[--] Optional/Missing package: {pkg}")

    has_yolo_msg = False
    for msg_pkg in ("yolo_msgs.msg", "yolov8_msgs.msg"):
        try:
            __import__(msg_pkg)
            print(f"[OK] ROS 2 message package: {msg_pkg}")
            has_yolo_msg = True
        except ImportError:
            pass
    if not has_yolo_msg:
        print("[WARN] ไม่พบ yolo_msgs หรือ yolov8_msgs — กรุณา source ~/ros2_ws/install/setup.bash ก่อนรัน")

    for fname in ("ml_map_weights.json", "nuc_config.yaml", "ros2_spatial_audio_bridge.py"):
        fpath = os.path.join(base_dir, fname)
        print(f"[{'OK' if os.path.isfile(fpath) else 'MISS'}] File: {fname}")

    for bin_name in ("paplay", "aplay"):
        if shutil.which(bin_name):
            print(f"[OK] System audio player: {bin_name}")

    print("\nกำลังทดสอบเสียง 3D ออกหูฟัง (ซ้าย -> ขวา -> ซ้ายหลัง)...")
    try:
        import pygame
        pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
    except Exception:
        pass

    mapper = VisualToAudioMapper()
    conv = SpatialHRTFConvolver()
    ac = mapper.map_to_spectrum(
        {"body_scale": 0.75, "stride_ratio": 0.4, "brightness": 0.5, "warmth": 0.6, "saturation": 0.3, "texture_energy": 0.3},
        1.4,
        0.7,
    )
    mono = synthesize_from_spectrum(ac)
    for label, az in [("หูซ้าย (-85°)", -85.0), ("หูขวา (+85°)", 85.0), ("ซ้ายหลัง (-135°)", -135.0)]:
        print(f"  -> {label}")
        play_stereo(conv.convolve_binaural(mono, az, 1.4, 0.75))
        time.sleep(0.75)

    print("\nเสร็จสิ้นการตรวจสอบครับ! หากได้ยินเสียงครบ 3 ข้าง สามารถรัน ./run_on_nuc.sh ได้เลย")


if __name__ == "__main__":
    main()
