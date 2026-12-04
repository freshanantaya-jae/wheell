"""
Machine Learning Trainer for Auditory Interface Map (Visual Cues -> Audio Spectrum)
ตรงตามลูป Machine Learning ในแผนภาพสถาปัตยกรรม:
  Visual impression (skeleton, texture) <-> Sound impression (age, gender, clothing, behavior)
  -> เก็บข้อมูลคู่ (Visual cues, Chosen/Rated Sound Spectrum)
  -> เทรนโมเดล Map (Ridge Regression ด้วย NumPy ล้วน ไม่ต้องลง sklearn)
  -> ส่งออกไฟล์ ml_map_weights.json เพื่อเสียบใช้ใน spatial_audio_pipeline.py ทันที

วิธีใช้งาน:
  1) สร้างชุดข้อมูลตัวอย่างเริ่มต้น + เทรนทันทีเพื่อทดสอบ:
     python ml_impression_trainer.py --init-sample --train
  2) เก็บข้อมูลประเมินเสียงจริง (Interactive Listening Session) เพื่อปรับให้เข้ากับความชอบ/อาจารย์:
     python ml_impression_trainer.py --collect
  3) เทรนใหม่หลังจากเก็บข้อมูลเพิ่ม:
     python ml_impression_trainer.py --train
  4) เก็บ feedback จากภาพจริงบน ROS 2:
     ตั้ง audio_enabled: false ใน nuc_config.yaml, restart bridge แล้วรัน
     python3 ml_impression_trainer.py --collect-live
"""

import argparse
import json
import os
import random
import threading
import time
import numpy as np

from spatial_audio_pipeline import (
    PERSON_PITCH_FACTORS,
    SpatialHRTFConvolver,
    VisualToAudioMapper,
    play_stereo,
    synthesize_from_spectrum,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "impression_dataset.jsonl")
WEIGHTS_PATH = os.path.join(BASE_DIR, "ml_map_weights.json")

FEATURE_KEYS = VisualToAudioMapper.FEATURE_KEYS


def encode_target(audio_cues: dict) -> list:
    """แปลง Audio cues (f0, spectrum_8band, duration) -> เวกเตอร์เป้าหมาย 10 มิติให้ตรงกับ _predict_ml"""
    pitch_factor = PERSON_PITCH_FACTORS.get(str(audio_cues.get("person_profile", "")).lower(), 1.0)
    base_f0 = float(audio_cues["f0_hz"]) / pitch_factor
    f0_norm = (base_f0 - 150.0) / 450.0
    spec = [float(v) for v in audio_cues["spectrum_8band"]]
    dur_norm = (float(audio_cues["duration_s"]) - 0.25) / 0.5
    return [f0_norm] + spec + [dur_norm]


def make_audio_candidates(base_ac: dict) -> list:
    """Create three safe timbre choices while keeping event direction and distance fixed."""
    cand_a = dict(base_ac, f0_hz=round(base_ac["f0_hz"] * 0.82, 1),
                  duration_s=round(min(0.78, base_ac["duration_s"] * 1.15), 3))
    cand_b = dict(base_ac)
    cand_c = dict(base_ac, f0_hz=round(base_ac["f0_hz"] * 1.18, 1),
                  duration_s=round(max(0.28, base_ac["duration_s"] * 0.85), 3))
    return [("1", "ทุ้มนุ่มกว่า", cand_a), ("2", "สมดุล", cand_b), ("3", "ใสกระชับกว่า", cand_c)]


def append_feedback_row(row: dict):
    with open(DATASET_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_live_collect_session(topic: str = "/suona/audio_debug"):
    """Capture actual bridge visual cues over ROS and collect listener preferences."""
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String

    latest = {"event": None, "received_at": 0.0}
    latest_lock = threading.Lock()

    class FeedbackListener(Node):
        def __init__(self):
            super().__init__("suona_live_impression_feedback")
            self.create_subscription(String, topic, self._on_debug, 10)

        def _on_debug(self, msg):
            try:
                payload = json.loads(msg.data)
                events = payload if isinstance(payload, list) else [payload]
                people = [
                    event for event in events
                    if str(event.get("class", "")).startswith("Person")
                    and isinstance(event.get("visual_cues"), dict)
                ]
                if people:
                    event = min(people, key=lambda item: float(item.get("distance_m", 999.0)))
                    with latest_lock:
                        latest["event"] = event
                        latest["received_at"] = time.time()
            except (ValueError, TypeError, AttributeError) as exc:
                self.get_logger().warning(f"Ignore malformed {topic} message: {exc}")

    rclpy.init()
    node = FeedbackListener()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        import pygame
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        pygame.mixer.set_num_channels(16)
    except Exception as exc:
        print(f"[INFO] ใช้ตัวเล่นเสียงของระบบแทน pygame: {exc}")
    mapper = VisualToAudioMapper()
    conv = SpatialHRTFConvolver()

    print(f"รอ visual cues จาก {topic}")
    print("ระหว่างเก็บ feedback ให้ตั้ง audio_enabled: false ใน nuc_config.yaml แล้ว restart bridge")
    print("เมื่อมีคนในภาพ กด Enter เพื่อฟังตัวเลือก 1/2/3; พิมพ์ q เพื่อออก")
    saved = 0
    try:
        while True:
            command = input("[Enter=เก็บตัวอย่าง / q=จบ] ").strip().lower()
            if command == "q":
                break
            with latest_lock:
                event = dict(latest["event"]) if latest["event"] else None
                received_at = latest["received_at"]
            if event is None or time.time() - received_at > 5.0:
                print("ยังไม่มี person visual cues ที่สดใหม่ รอให้ bridge ตรวจพบคนก่อน")
                continue

            cues = event["visual_cues"]
            distance = max(0.3, float(event.get("distance_m", 1.5)))
            speed = max(0.0, float(event.get("closing_speed_mps", 0.0)))
            azimuth = float(event.get("azimuth_deg", 0.0))
            person_class = str(event.get("class", "Person"))
            base_ac = mapper.map_person_to_spectrum(cues, distance, speed, person_class)
            candidates = make_audio_candidates(base_ac)

            print(
                f"ภาพจริง: {person_class}, สีเสื้อ={cues.get('clothing_color', 'unknown')}, "
                f"ระยะ={distance:.1f} m, มุม={azimuth:+.0f}°"
            )
            for key, label, audio_cues in candidates:
                print(f"  ตัวเลือก {key}: {label}, f0={audio_cues['f0_hz']} Hz")
                mono = synthesize_from_spectrum(audio_cues)
                stereo = conv.convolve_binaural(
                    mono, azimuth, distance, audio_cues["gain"],
                    rear_cue=bool(event.get("rear_cue", True)),
                )
                play_stereo(stereo)
                time.sleep(audio_cues["duration_s"] + 0.25)

            choice = input("เสียงใดสื่อภาพได้ตรงและฟังสบายที่สุด (1/2/3, r=ฟังซ้ำ, q=ข้าม): ").strip().lower()
            while choice == "r":
                for key, label, audio_cues in candidates:
                    print(f"  ฟังตัวเลือก {key}: {label}")
                    stereo = conv.convolve_binaural(
                        synthesize_from_spectrum(audio_cues), azimuth, distance,
                        audio_cues["gain"], rear_cue=bool(event.get("rear_cue", True)),
                    )
                    play_stereo(stereo)
                    time.sleep(audio_cues["duration_s"] + 0.25)
                choice = input("เลือก 1/2/3 หรือ q เพื่อข้าม: ").strip().lower()
            if choice == "q":
                continue
            if choice not in ("1", "2", "3"):
                print("ข้ามตัวอย่างนี้")
                continue

            match_text = input("เสียงสื่อภาพได้ตรงแค่ไหน 1-5 (Enter=4): ").strip()
            visual_match = int(match_text) if match_text.isdigit() and 1 <= int(match_text) <= 5 else 4
            comfort_text = input("ความสบายหู 1-5 (Enter=4): ").strip()
            comfort = int(comfort_text) if comfort_text.isdigit() and 1 <= int(comfort_text) <= 5 else 4
            selected = candidates[int(choice) - 1][2]
            row = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "source": "human_live",
                "label_note": f"{person_class}; clothing={cues.get('clothing_color', 'unknown')}",
                "comfort_rating": comfort,
                "visual_match_rating": visual_match,
                "features": {
                    key: (min(1.0, speed / 2.0) if key == "closing_speed_norm"
                          else float(cues.get(key, 0.0)))
                    for key in FEATURE_KEYS
                },
                "visual_cues": cues,
                "detection": {
                    "class": person_class,
                    "distance_m": distance,
                    "azimuth_deg": azimuth,
                    "source_cam": event.get("source_cam"),
                },
                "audio_cues": selected,
                "target": [round(value, 4) for value in encode_target(selected)],
            }
            append_feedback_row(row)
            saved += 1
            print(f"[บันทึก feedback จริงแล้ว] {DATASET_PATH} (+{saved})")
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


def generate_sample_dataset(n_samples: int = 60, seed: int = 42):
    """สร้างชุดข้อมูลตั้งต้นที่สะท้อนความสัมพันธ์ Visual impression <-> Sound impression"""
    rng = random.Random(seed)
    baseline = VisualToAudioMapper(auto_load=False)
    rows = []

    for i in range(n_samples):
        # สุ่มโปรไฟล์บุคคลที่หลากหลาย (เด็ก/ผู้ใหญ่, เสื้อสีเข้ม/สว่าง, เดินช้า/เดินเร็ว)
        is_child = rng.random() < 0.35
        body_scale = rng.uniform(0.05, 0.30) if is_child else rng.uniform(0.60, 0.98)
        stride_ratio = rng.uniform(0.15, 0.85)
        brightness = rng.uniform(0.15, 0.92)
        warmth = rng.uniform(0.15, 0.90)
        saturation = rng.uniform(0.10, 0.85)
        texture_energy = rng.uniform(0.10, 0.85)
        closing_speed = rng.uniform(0.0, 1.8)
        dist = rng.uniform(0.8, 3.2)

        vcues = {
            "body_scale": round(body_scale, 3),
            "stride_ratio": round(stride_ratio, 3),
            "brightness": round(brightness, 3),
            "warmth": round(warmth, 3),
            "saturation": round(saturation, 3),
            "texture_energy": round(texture_energy, 3),
        }
        acues = baseline.map_to_spectrum(vcues, dist, closing_speed)
        feats = dict(vcues)
        feats["closing_speed_norm"] = round(min(1.0, closing_speed / 2.0), 3)

        rows.append({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": "seed_baseline",
            "label_note": "child" if is_child else "adult",
            "comfort_rating": 4,
            "features": feats,
            "audio_cues": acues,
            "target": [round(v, 4) for v in encode_target(acues)],
        })

    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[OK] สร้างชุดข้อมูลตั้งต้น {len(rows)} ตัวอย่างที่: {DATASET_PATH}")


def run_collect_session():
    """
    โหมดเก็บข้อมูลจากผู้ฟังจริง (A/B/C Choice):
      1. แสดงโปรไฟล์ภาพจำลอง (เช่น เด็กเสื้อสีสว่างเดินเร็ว / ผู้ใหญ่เสื้อเข้มยืนนิ่ง)
      2. สังเคราะห์เสียง 3 แบบให้ฟังเปรียบเทียบ (นุ่มทุ้ม / กลาง / ใสชัด)
      3. ให้ผู้ฟังเลือกเสียงที่ตรงความรู้สึกที่สุด + ให้คะแนนความสบายหู (1-5)
      4. บันทึกลง impression_dataset.jsonl เพื่อใช้เทรน ML
    """
    try:
        import pygame
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    except ImportError:
        pass

    profiles = [
        ("ผู้ใหญ่ ใส่เสื้อสีเข้ม เดินเข้ามาช้า ๆ", {"body_scale": 0.85, "stride_ratio": 0.25, "brightness": 0.22, "warmth": 0.35, "saturation": 0.20, "texture_energy": 0.20, "closing_speed_norm": 0.25}),
        ("เด็ก ใส่เสื้อสีสว่าง วิ่งเข้ามาใกล้", {"body_scale": 0.15, "stride_ratio": 0.80, "brightness": 0.88, "warmth": 0.80, "saturation": 0.75, "texture_energy": 0.55, "closing_speed_norm": 0.85}),
        ("ผู้ใหญ่ ใส่เสื้อสีโทนอุ่น เดินผ่านด้านข้าง", {"body_scale": 0.75, "stride_ratio": 0.50, "brightness": 0.60, "warmth": 0.85, "saturation": 0.60, "texture_energy": 0.35, "closing_speed_norm": 0.30}),
        ("ผู้สูงอายุ เคลื่อนไหวช้า เสื้อผ้าเรียบ", {"body_scale": 0.70, "stride_ratio": 0.15, "brightness": 0.45, "warmth": 0.50, "saturation": 0.20, "texture_energy": 0.15, "closing_speed_norm": 0.15}),
    ]

    mapper = VisualToAudioMapper(auto_load=False)
    conv = SpatialHRTFConvolver()

    print("=== โหมดเก็บข้อมูล Machine Learning (Visual Impression <-> Sound Impression) ===")
    print("ใส่หูฟัง แล้วเลือกเสียงที่ฟังแล้วตรงกับภาพและสบายหูที่สุด (พิมพ์ q เพื่อจบเซสชัน)\n")

    saved = 0
    for idx, (desc, feats) in enumerate(profiles, start=1):
        print(f"\n[{idx}/{len(profiles)}] ภาพเหตุการณ์: {desc}")
        base_ac = mapper.map_to_spectrum(feats, 1.5, feats["closing_speed_norm"] * 2.0)

        # สร้าง 3 ตัวเลือกเสียง (A: ทุ้มนุ่ม, B: ค่ามาตรฐาน, C: สว่างกระชับ)
        candidates = make_audio_candidates(base_ac)

        for key, label, ac in candidates:
            print(f"  กำลังเล่นแบบที่ {key} ({label}) | f0={ac['f0_hz']}Hz dur={ac['duration_s']}s")
            mono = synthesize_from_spectrum(ac)
            stereo = conv.convolve_binaural(mono, 0.0, 1.5, ac["gain"])
            play_stereo(stereo)
            time.sleep(0.35)

        choice = input("  เลือกแบบที่ตรงกับความรู้สึกที่สุด (1 / 2 / 3 / r=ฟังซ้ำ / q=ออก): ").strip().lower()
        while choice == "r":
            for key, label, ac in candidates:
                print(f"  กำลังเล่นแบบที่ {key} ({label})")
                stereo = conv.convolve_binaural(synthesize_from_spectrum(ac), 0.0, 1.5, ac["gain"])
                play_stereo(stereo)
                time.sleep(0.35)
            choice = input("  เลือกแบบที่ตรงกับความรู้สึกที่สุด (1 / 2 / 3 / q=ออก): ").strip().lower()

        if choice == "q":
            break
        if choice not in ("1", "2", "3"):
            print("  ข้ามรายการนี้")
            continue

        chosen_ac = candidates[int(choice) - 1][2]
        rating_str = input("  ให้คะแนนความสบายหู (1-5, Enter=4): ").strip()
        comfort = int(rating_str) if rating_str.isdigit() and 1 <= int(rating_str) <= 5 else 4

        row = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": "human_eval",
            "label_note": desc,
            "comfort_rating": comfort,
            "features": feats,
            "audio_cues": chosen_ac,
            "target": [round(v, 4) for v in encode_target(chosen_ac)],
        }
        append_feedback_row(row)
        saved += 1
        print(f"  [บันทึกแล้ว] รวม {saved} รายการใหม่")

    print(f"\nจบการเก็บข้อมูล (เพิ่ม {saved} รายการลงใน {DATASET_PATH})")


def train_ml_model(l2_reg: float = 0.2):
    """เทรนโมเดล Ridge Regression: X (Visual cues) -> Y (Audio spectrum & f0 & duration)"""
    if not os.path.isfile(DATASET_PATH):
        print(f"[WARN] ยังไม่พบไฟล์ข้อมูล {DATASET_PATH} — กำลังสร้างข้อมูลตัวอย่างให้ก่อน...")
        generate_sample_dataset()

    rows = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if len(rows) < 5:
        print(f"[ERROR] มีข้อมูลเพียง {len(rows)} แถว (ต้องมีอย่างน้อย 5 แถว) — แนะนำให้รัน --init-sample ก่อน")
        return

    # ให้น้ำหนักข้อมูลจากมนุษย์จริง (human_eval) มากกว่าข้อมูลตั้งต้น 3 เท่า
    X_list, Y_list, W_sample = [], [], []
    for r in rows:
        feats = r["features"]
        X_list.append([float(feats.get(k, 0.0)) for k in FEATURE_KEYS])
        Y_list.append([float(v) for v in r["target"]])
        weight = 6.0 if r.get("source") == "human_live" else (3.0 if r.get("source") == "human_eval" else 1.0)
        match_rating = r.get("visual_match_rating", r.get("comfort_rating", 4))
        if match_rating <= 2 or r.get("comfort_rating", 4) <= 2:
            weight *= 0.3
        W_sample.append(weight)

    X = np.array(X_list, dtype=np.float64)
    Y = np.array(Y_list, dtype=np.float64)
    sample_weights = np.array(W_sample, dtype=np.float64)

    # Deterministic held-out validation split; keep at least 3 rows for fitting.
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(rows))
    validation_size = min(len(rows) - 3, max(2, int(np.ceil(len(rows) * 0.2))))
    validation_indices = indices[:validation_size]
    train_indices = indices[validation_size:]

    X_train, Y_train = X[train_indices], Y[train_indices]
    X_val, Y_val = X[validation_indices], Y[validation_indices]
    sw = np.sqrt(sample_weights[train_indices])[:, None]

    # Add a bias column and apply sample weights to the training partition only.
    Xb = np.hstack([X_train, np.ones((X_train.shape[0], 1), dtype=np.float64)])
    Xw = Xb * sw
    Yw = Y_train * sw

    # Closed-form Ridge Regression; do not penalize the bias term.
    reg_mat = np.eye(Xw.shape[1], dtype=np.float64) * l2_reg
    reg_mat[-1, -1] = 0.0
    theta = np.linalg.solve(Xw.T @ Xw + reg_mat, Xw.T @ Yw)

    W = theta[:-1, :]  # shape (7, 10)
    b = theta[-1, :]   # shape (10,)

    preds = X_val @ W + b
    mae = float(np.mean(np.abs(preds - Y_val)))
    ss_res = float(np.sum((Y_val - preds) ** 2))
    ss_tot = float(np.sum((Y_val - np.mean(Y_val, axis=0)) ** 2)) + 1e-9
    r2 = 1.0 - (ss_res / ss_tot)

    payload = {
        "model_type": "ridge_regression_numpy",
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_samples": len(rows),
        "num_train_samples": int(len(train_indices)),
        "num_validation_samples": int(len(validation_indices)),
        "feature_keys": FEATURE_KEYS,
        "metrics": {
            "mae": round(mae, 5),
            "r2": round(r2, 4),
            "validation_samples": int(len(validation_indices)),
        },
        "W": [[round(float(v), 6) for v in row] for row in W],
        "b": [round(float(v), 6) for v in b],
    }

    with open(WEIGHTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[OK] เทรนโมเดล ML Map สำเร็จ!")
    print(f"     Train/validation: {len(train_indices)}/{len(validation_indices)} | Validation MAE = {mae:.4f} | Validation R2 = {r2:.4f}")
    print(f"     บันทึก Weights ไปที่: {WEIGHTS_PATH}")
    print("     ตอนนี้ spatial_audio_pipeline.py จะโหลดโมเดล ML นี้ไปใช้งานอัตโนมัติครับ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-sample", action="store_true", help="สร้างชุดข้อมูลตั้งต้น 60 ตัวอย่าง")
    parser.add_argument("--collect", action="store_true", help="เปิดเซสชันฟังเสียงและให้คะแนนเพื่อเก็บข้อมูลจริง")
    parser.add_argument("--collect-live", action="store_true", help="เก็บ feedback จาก visual cues จริงบน ROS 2 topic")
    parser.add_argument("--topic", default="/suona/audio_debug", help="ROS topic ของข้อมูล detection/audio debug")
    parser.add_argument("--train", action="store_true", help="เทรนโมเดล ML Map และส่งออก ml_map_weights.json")
    parser.add_argument("--selftest", action="store_true", help="ตรวจสอบ candidate และ target encoding โดยไม่ใช้ ROS")
    args = parser.parse_args()

    if args.selftest:
        sample = {
            "f0_hz": 300.0,
            "spectrum_8band": [1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.02],
            "attack_s": 0.05,
            "duration_s": 0.5,
            "interval_s": 0.7,
            "gain": 0.5,
            "risk": 0.4,
            "pulse_count": 2,
            "accent_hz": 392.0,
        }
        candidates = make_audio_candidates(sample)
        assert len(candidates) == 3
        assert all(len(encode_target(candidate)) == 10 for _, _, candidate in candidates)
        assert all(candidate["pulse_count"] == 2 and candidate["accent_hz"] == 392.0
                   for _, _, candidate in candidates)
        child_sample = dict(sample, f0_hz=426.0, person_profile="Person_Child")
        assert abs(encode_target(child_sample)[0] - (300.0 - 150.0) / 450.0) < 1e-6
        print("ML FEEDBACK SELFTEST OK: 3 candidates; target width=10")
    if args.init_sample:
        generate_sample_dataset()
    if args.collect:
        run_collect_session()
    if args.collect_live:
        run_live_collect_session(args.topic)
    if args.train or not (args.init_sample or args.collect or args.collect_live or args.selftest):
        train_ml_model()
