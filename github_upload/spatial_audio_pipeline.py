"""
Spatial Audio Generation System — Full Architecture Prototype
ตรงตามแผนภาพสถาปัตยกรรม:
  Stereo/YOLO-Pose -> Visual Cues (Skeleton + Texture) & Spatial Cues (Position)
  -> Map (Baseline / ML) -> Audio Cues (Spectrum)
  -> Conv (HRTF / Binaural Head-Related Filtering + ITD/ILD)
  -> Headphones (Sound Left, Sound Right)

รันทดสอบบนโน้ตบุ๊ก (ไม่ต้องใช้กล้องก็ได้ด้วย --demo):
  python spatial_audio_pipeline.py --demo
หรือรันกับกล้อง Webcam + YOLO-Pose จริง:
  python spatial_audio_pipeline.py --webcam
"""

import argparse
import json
import math
import os
import sys
import threading
import time
import numpy as np


SAMPLE_RATE = 44100


COLOR_ACCENT_HZ = {
    "red": 261.63,
    "orange": 293.66,
    "yellow": 329.63,
    "green": 349.23,
    "cyan": 369.99,
    "blue": 392.00,
    "purple": 440.00,
    "pink": 493.88,
    "black": 220.00,
    "gray": 246.94,
    "white": 523.25,
}

PERSON_PITCH_FACTORS = {
    "person_adult": 0.90,
    "person_male": 0.78,
    "person_female": 1.12,
    "person_child": 1.42,
}


def classify_clothing_color(roi_bgr):
    """Estimate a dominant torso color from a BGR crop; return unknown when ambiguous."""
    if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
        return "unknown", 0.0

    pixels = roi_bgr.reshape(-1, 3).astype(np.float32) / 255.0
    blue, green, red = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    value = np.maximum(np.maximum(red, green), blue)
    minimum = np.minimum(np.minimum(red, green), blue)
    delta = value - minimum
    saturation = delta / np.maximum(value, 1e-6)
    colored = (saturation >= 0.22) & (value >= 0.10) & (value <= 0.98)

    if np.count_nonzero(colored) < max(8, int(len(pixels) * 0.08)):
        median_value = float(np.median(value))
        if median_value < 0.20:
            return "black", 0.65
        if median_value > 0.78:
            return "white", 0.65
        return "gray", 0.55

    r, g, b = red[colored], green[colored], blue[colored]
    d = delta[colored]
    v_max = value[colored]
    hue = np.zeros_like(v_max)
    red_max = (v_max == r)
    green_max = (v_max == g)
    blue_max = (v_max == b)
    hue[red_max] = ((g[red_max] - b[red_max]) / d[red_max]) % 6.0
    hue[green_max] = ((b[green_max] - r[green_max]) / d[green_max]) + 2.0
    hue[blue_max] = ((r[blue_max] - g[blue_max]) / d[blue_max]) + 4.0
    hue *= 60.0

    bins = {
        "red": (hue < 15.0) | (hue >= 345.0),
        "orange": (hue >= 15.0) & (hue < 40.0),
        "yellow": (hue >= 40.0) & (hue < 70.0),
        "green": (hue >= 70.0) & (hue < 165.0),
        "cyan": (hue >= 165.0) & (hue < 195.0),
        "blue": (hue >= 195.0) & (hue < 255.0),
        "purple": (hue >= 255.0) & (hue < 290.0),
        "pink": (hue >= 290.0) & (hue < 345.0),
    }
    scores = {name: int(np.count_nonzero(mask)) for name, mask in bins.items()}
    color = max(scores, key=scores.get)
    confidence = scores[color] / max(1, int(np.count_nonzero(colored)))
    if confidence < 0.30:
        return "unknown", round(float(confidence), 3)
    return color, round(float(confidence), 3)


# =====================================================================
# 1. VISUAL CUES EXTRACTOR (Skeleton + Texture)
# =====================================================================
def extract_visual_cues(frame_bgr, bbox_xyxy, kpts_xy, kpts_conf):
    """
    ดึงคุณลักษณะ 2 ส่วนจากภาพคน 1 คน:
      - skeleton: ความสูงโครงกระดูก, สัดส่วนไหล่/สูง, การก้าวขา (stride)
      - texture:  สีเสื้อผ้า (warmth, saturation), ความสว่าง (brightness), ความหยาบของลาย (texture_energy)
    คืนค่าเป็น dict ของ visual_vector สำหรับป้อนเข้า Map (ML)
    """
    H, W = frame_bgr.shape[:2]
    if kpts_xy is None or len(kpts_xy) < 17:
        kpts_xy = np.zeros((17, 2), dtype=np.float32)
    if kpts_conf is None or len(kpts_conf) < 17:
        kpts_conf = np.zeros(17, dtype=np.float32)
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    box_h = max(1, y2 - y1)
    box_w = max(1, x2 - x1)

    # --- A. Skeleton cues (COCO 17 keypoints) ---
    head_pts = [kpts_xy[i] for i in (0, 1, 2) if kpts_conf[i] > 0.35]
    ankle_pts = [kpts_xy[i] for i in (15, 16) if kpts_conf[i] > 0.30]
    sh_ok = kpts_conf[5] > 0.35 and kpts_conf[6] > 0.35
    hip_ok = kpts_conf[11] > 0.35 and kpts_conf[12] > 0.35

    if head_pts and ankle_pts:
        skel_h = max(20.0, float(np.mean([p[1] for p in ankle_pts]) - np.mean([p[1] for p in head_pts])))
    elif sh_ok and hip_ok:
        sh_y = 0.5 * (kpts_xy[5][1] + kpts_xy[6][1])
        hip_y = 0.5 * (kpts_xy[11][1] + kpts_xy[12][1])
        skel_h = max(20.0, float(hip_y - sh_y) * 2.8)
    else:
        skel_h = float(box_h)

    shoulder_w = abs(float(kpts_xy[5][0] - kpts_xy[6][0])) if sh_ok else box_w * 0.45
    shoulder_ratio = min(1.0, shoulder_w / max(skel_h, 1.0))

    # ระยะก้าวขา (stride ratio: ระยะห่างข้อเท้าซ้าย-ขวา เทียบความสูง)
    if kpts_conf[15] > 0.30 and kpts_conf[16] > 0.30:
        ankle_dist = math.hypot(
            float(kpts_xy[15][0] - kpts_xy[16][0]),
            float(kpts_xy[15][1] - kpts_xy[16][1]),
        )
        stride_ratio = min(1.0, ankle_dist / max(skel_h * 0.6, 1.0))
    else:
        stride_ratio = 0.2

    # ประมาณระดับสรีระ (0.0 = ตัวเล็ก/เด็ก -> 1.0 = ตัวใหญ่/ผู้ใหญ่)
    body_scale = max(0.0, min(1.0, (shoulder_ratio - 0.14) / 0.16))

    # --- B. Texture cues (บริเวณลำตัว/เสื้อผ้า ROI) ---
    tx1 = x1 + int(box_w * 0.25)
    tx2 = x1 + int(box_w * 0.75)
    ty1 = y1 + int(box_h * 0.22)
    ty2 = y1 + int(box_h * 0.58)
    roi = frame_bgr[max(0, ty1):max(1, ty2), max(0, tx1):max(1, tx2)]

    if roi.size > 0:
        roi_f = roi.astype(np.float32) / 255.0
        b_mean, g_mean, r_mean = roi_f.mean(axis=(0, 1))
        brightness = float(0.299 * r_mean + 0.587 * g_mean + 0.114 * b_mean)
        warmth = float(max(0.0, min(1.0, 0.5 + (r_mean - b_mean))))
        c_max = np.max(roi_f, axis=2)
        c_min = np.min(roi_f, axis=2)
        saturation = float(np.mean(c_max - c_min))
        gray = 0.299 * roi_f[:, :, 2] + 0.587 * roi_f[:, :, 1] + 0.114 * roi_f[:, :, 0]
        texture_energy = float(min(1.0, np.std(gray) * 4.0))
        clothing_color, color_confidence = classify_clothing_color(roi)
    else:
        brightness, warmth, saturation, texture_energy = 0.5, 0.5, 0.3, 0.3
        clothing_color, color_confidence = "unknown", 0.0

    return {
        "skeleton_h_px": round(skel_h, 1),
        "body_scale": round(body_scale, 3),
        "shoulder_ratio": round(shoulder_ratio, 3),
        "stride_ratio": round(stride_ratio, 3),
        "brightness": round(brightness, 3),
        "warmth": round(warmth, 3),
        "saturation": round(saturation, 3),
        "texture_energy": round(texture_energy, 3),
        "clothing_color": clothing_color,
        "color_confidence": color_confidence,
    }


# =====================================================================
# 2. MAP (Visual Cues -> Audio Cues / Spectrum)
#    รองรับทั้ง Baseline Perceptual Mapping และ Weights จาก Machine Learning
# =====================================================================
class VisualToAudioMapper:
    """
    แปลง Visual cues (skeleton + texture + behavior) -> Audio cues (spectrum + temporal)
    สามารถโหลด weights ที่เทรนจาก Machine Learning (JSON) มาแทนที่กฎ Baseline ได้ทันที
    """

    FEATURE_KEYS = [
        "body_scale",
        "stride_ratio",
        "brightness",
        "warmth",
        "saturation",
        "texture_energy",
        "closing_speed_norm",
    ]

    def __init__(self, ml_weights_path=None, auto_load=True):
        self.ml_weights = None
        if ml_weights_path is None and auto_load:
            default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_map_weights.json")
            if os.path.isfile(default_path):
                ml_weights_path = default_path
        if ml_weights_path and os.path.isfile(ml_weights_path):
            with open(ml_weights_path, "r", encoding="utf-8") as f:
                self.ml_weights = json.load(f)
            print(f"[INFO] Loaded ML Map weights: {os.path.basename(ml_weights_path)}")

    def map_to_spectrum(self, visual_cues: dict, distance_m: float, closing_speed: float) -> dict:
        """
        คืนค่าพารามิเตอร์ Audio cues:
          - f0_hz: ความถี่มูลฐาน (สื่ออายุ/เพศ/ขนาดตัว)
          - spectrum_8band: น้ำหนัก 8 ฮาร์มอนิก/แถบความถี่ (ตรงกับกราฟแท่ง Audio cues - spectrum)
          - attack_s, decay_s: ความนุ่ม/ความคม (สื่อ behavior / texture)
          - interval_s: จังหวะเวลาเตือน (สื่อระยะทาง)
          - gain: ความเด่น/ดัง (สื่อ collision risk)
        """
        speed_norm = max(0.0, min(1.0, closing_speed / 2.0))
        feats = dict(visual_cues)
        feats["closing_speed_norm"] = speed_norm

        if self.ml_weights is not None:
            return self._predict_ml(feats, distance_m)

        # --- Baseline Perceptual Mapping (Rule-based ก่อนเทรน ML จริง) ---
        scale = feats["body_scale"]       # 0 (เล็ก/เด็ก) .. 1 (ใหญ่/ผู้ใหญ่)
        warmth = feats["warmth"]          # 0 (สีโทนเย็น) .. 1 (สีโทนอุ่น)
        bright = feats["brightness"]      # 0 (มืด) .. 1 (สว่าง)
        tex = feats["texture_energy"]     # 0 (เรียบ) .. 1 (มีลวดลาย/ซับซ้อน)
        stride = feats["stride_ratio"]    # 0 (ยืนนิ่ง) .. 1 (ก้าวกว้าง/เดินเร็ว)

        # 1) Pitch (f0): ตัวเล็ก/เด็กเสียงใสขึ้น (~360 Hz), ตัวใหญ่/ผู้ใหญ่เสียงทุ้มอุ่น (~200 Hz)
        f0_hz = 380.0 - 180.0 * scale

        # 2) Spectrum 8 bands (กราฟแท่งสเปกตรัม):
        #    - โทนอุ่น/มืด -> เน้น band 1-3 (อุ่น นุ่ม ไม่บาดหู)
        #    - โทนสว่าง/มีลายเยอะ -> เติม upper harmonics band 4-8 แบบนุ่มนวล
        tilt = 0.65 + 1.15 * (1.0 - 0.5 * bright - 0.5 * tex)
        spectrum = []
        for k in range(1, 9):
            amp = math.exp(-tilt * (k - 1) * 0.48)
            if k in (2, 3):
                amp *= (0.85 + 0.45 * warmth)
            if k >= 5:
                amp *= (0.35 + 0.65 * tex)
            spectrum.append(amp)
        max_s = max(spectrum) or 1.0
        spectrum = [round(a / max_s, 3) for a in spectrum]

        # 3) Envelope & Rhythm & Gain (Anti-startle minimum attack 45ms)
        attack_s = max(0.045, 0.105 - 0.05 * speed_norm)
        duration_s = max(0.32, 0.72 - 0.25 * stride)

        if distance_m <= 1.2:
            interval_s = 0.30
        elif distance_m <= 2.5:
            interval_s = 0.70
        else:
            interval_s = 1.50

        dist_score = max(0.0, min(1.0, (3.5 - distance_m) / 3.0))
        risk = 0.65 * dist_score + 0.35 * speed_norm
        gain = 0.25 + 0.75 * risk

        return {
            "f0_hz": round(f0_hz, 1),
            "spectrum_8band": spectrum,
            "attack_s": round(attack_s, 3),
            "duration_s": round(duration_s, 3),
            "interval_s": interval_s,
            "gain": round(gain, 3),
            "risk": round(risk, 3),
        }

    def _predict_ml(self, feats: dict, distance_m: float) -> dict:
        """Linear/MLP weight loader hook สำหรับเสียบโมเดลที่เทรนจากข้อมูลจริง"""
        x = np.array([feats.get(k, 0.0) for k in self.FEATURE_KEYS], dtype=np.float32)
        W = np.array(self.ml_weights["W"], dtype=np.float32)
        b = np.array(self.ml_weights["b"], dtype=np.float32)
        y = x @ W + b  # [f0_norm, band1..band8, duration_norm]
        f0_hz = float(np.clip(150.0 + 450.0 * y[0], 120.0, 750.0))
        spectrum = np.clip(y[1:9], 0.05, 1.0).tolist()
        duration_s = float(np.clip(0.25 + 0.5 * y[9], 0.2, 0.8))
        speed_norm = feats["closing_speed_norm"]
        dist_score = max(0.0, min(1.0, (3.5 - distance_m) / 3.0))
        risk = 0.65 * dist_score + 0.35 * speed_norm
        interval_s = 0.30 if distance_m <= 1.2 else (0.70 if distance_m <= 2.5 else 1.50)
        return {
            "f0_hz": round(f0_hz, 1),
            "spectrum_8band": [round(float(v), 3) for v in spectrum],
            "attack_s": 0.05,
            "duration_s": round(duration_s, 3),
            "interval_s": interval_s,
            "gain": round(0.25 + 0.75 * risk, 3),
            "risk": round(risk, 3),
        }

    def map_class_to_spectrum(self, cls_name: str, distance_m: float, closing_speed: float) -> dict:
        """
        สร้าง Audio cues (spectrum) สำหรับคลาสที่ไม่ใช่คน (Bicycle / Vehicle / Obstacle)
        ตรงตามตาราง Proposed Sound Mapping ในสไลด์:
          - Bicycle:  Low-mid pulse (Rounded · rhythmic)
          - Obstacle: Short electronic texture (Muted · distinct)
          - Vehicle:  Low-mellow synth pulse
        """
        speed_norm = max(0.0, min(1.0, closing_speed / 2.0))
        dist_score = max(0.0, min(1.0, (3.5 - distance_m) / 3.0))
        risk = 0.65 * dist_score + 0.35 * speed_norm
        gain = 0.25 + 0.75 * risk
        interval_s = 0.30 if distance_m <= 1.2 else (0.70 if distance_m <= 2.5 else 1.50)

        key = cls_name.strip().lower().replace(" ", "_")
        if key == "bicycle":
            return {
                "f0_hz": 240.0,
                "spectrum_8band": [1.0, 0.45, 0.25, 0.12, 0.04, 0.02, 0.01, 0.01],
                "attack_s": 0.012,
                "duration_s": 0.28,
                "pulse_count": 2,
                "interval_s": interval_s,
                "gain": round(gain, 3),
                "risk": round(risk, 3),
            }
        vehicle_profiles = {
            "vehicle": (125.0, [1.0, 0.70, 0.35, 0.15, 0.06, 0.03, 0.01, 0.01], 0.55, 1),
            "vehicle_car": (125.0, [1.0, 0.70, 0.35, 0.15, 0.06, 0.03, 0.01, 0.01], 0.55, 1),
            "vehicle_motorcycle": (175.0, [1.0, 0.62, 0.32, 0.18, 0.08, 0.03, 0.01, 0.01], 0.32, 2),
            "vehicle_bus": (105.0, [1.0, 0.82, 0.46, 0.22, 0.10, 0.04, 0.02, 0.01], 0.72, 2),
            "vehicle_truck": (115.0, [1.0, 0.78, 0.42, 0.20, 0.08, 0.04, 0.02, 0.01], 0.62, 3),
            "car": (125.0, [1.0, 0.70, 0.35, 0.15, 0.06, 0.03, 0.01, 0.01], 0.55, 1),
            "motorcycle": (175.0, [1.0, 0.62, 0.32, 0.18, 0.08, 0.03, 0.01, 0.01], 0.32, 2),
            "bus": (105.0, [1.0, 0.82, 0.46, 0.22, 0.10, 0.04, 0.02, 0.01], 0.72, 2),
            "truck": (115.0, [1.0, 0.78, 0.42, 0.20, 0.08, 0.04, 0.02, 0.01], 0.62, 3),
        }
        if key in vehicle_profiles:
            f0, spectrum, duration, pulse_count = vehicle_profiles[key]
            return {
                "f0_hz": f0,
                "spectrum_8band": spectrum,
                "attack_s": 0.05,
                "duration_s": duration,
                "pulse_count": pulse_count,
                "interval_s": interval_s,
                "gain": round(gain, 3),
                "risk": round(risk, 3),
            }
        obstacle_profiles = {
            "obstacle_traffic_light": (520.0, 0.18, 3),
            "obstacle_stop_sign": (440.0, 0.20, 2),
            "obstacle_fire_hydrant": (350.0, 0.22, 2),
            "obstacle_bench": (290.0, 0.25, 1),
            "obstacle_chair": (330.0, 0.20, 1),
            "obstacle_potted_plant": (270.0, 0.22, 1),
            "obstacle_backpack": (390.0, 0.18, 2),
            "obstacle_suitcase": (300.0, 0.28, 2),
            "obstacle_skateboard": (230.0, 0.22, 2),
            "obstacle_cone": (480.0, 0.16, 2),
            "obstacle_bollard": (360.0, 0.20, 1),
            "obstacle_curb": (250.0, 0.16, 1),
        }
        if key in obstacle_profiles:
            f0, duration, pulse_count = obstacle_profiles[key]
            return {
                "f0_hz": f0,
                "spectrum_8band": [0.9, 1.0, 0.45, 0.20, 0.08, 0.03, 0.01, 0.01],
                "attack_s": 0.008,
                "duration_s": duration,
                "pulse_count": pulse_count,
                "interval_s": interval_s,
                "gain": round(gain, 3),
                "risk": round(risk, 3),
            }
        # Default: Obstacle (Muted · distinct short electronic knock)
        return {
            "f0_hz": 310.0,
            "spectrum_8band": [0.9, 1.0, 0.45, 0.20, 0.08, 0.03, 0.01, 0.01],
            "attack_s": 0.008,
            "duration_s": 0.18,
            "pulse_count": 1,
            "interval_s": interval_s,
            "gain": round(gain, 3),
            "risk": round(risk, 3),
        }

    def map_person_to_spectrum(self, visual_cues: dict, distance_m: float, closing_speed: float, person_class: str = "Person") -> dict:
        """Map person appearance labels and shirt color to a distinct generated sound signature."""
        cues = self.map_to_spectrum(visual_cues, distance_m, closing_speed)
        profile_factor = PERSON_PITCH_FACTORS.get(person_class.lower(), 1.0)
        cues["f0_hz"] = round(float(np.clip(cues["f0_hz"] * profile_factor, 120.0, 750.0)), 1)
        if person_class.lower() == "person_child":
            cues["pulse_count"] = 2
        color = str(visual_cues.get("clothing_color", "unknown")).lower()
        if float(visual_cues.get("color_confidence", 0.0)) >= 0.30:
            accent_hz = COLOR_ACCENT_HZ.get(color)
            if accent_hz is not None:
                cues["accent_hz"] = accent_hz
        cues["person_profile"] = person_class
        cues["clothing_color"] = color
        return cues


# =====================================================================
# 3. AUDIO CUES SYNTHESIZER (Spectrum -> Mono Signal)
# =====================================================================
def synthesize_from_spectrum(audio_cues: dict, sr: int = SAMPLE_RATE) -> np.ndarray:
    """สร้างสัญญาณเสียง Mono ที่นุ่มและอุ่นจากพารามิเตอร์ Audio cues (spectrum + envelope)"""
    dur = audio_cues["duration_s"]
    n = int(dur * sr)
    t = np.linspace(0.0, dur, n, endpoint=False)

    f0 = audio_cues["f0_hz"]
    sig = np.zeros(n, dtype=np.float32)
    for k, amp in enumerate(audio_cues["spectrum_8band"], start=1):
        freq = f0 * k
        if freq < sr * 0.45:
            harm_decay = np.exp(-t * (1.8 + 0.75 * k))
            if k <= 2:
                # เพิ่มความอุ่นแบบ Soft Pad ด้วย detune อ่อน ๆ +-0.8 Hz เฉพาะย่านต่ำ
                wave_k = 0.6 * np.sin(2.0 * np.pi * freq * t) + 0.2 * np.sin(2.0 * np.pi * (freq + 0.8) * t) + 0.2 * np.sin(2.0 * np.pi * (freq - 0.8) * t)
            else:
                wave_k = np.sin(2.0 * np.pi * freq * t)
            sig += float(amp) * wave_k * harm_decay

    accent_hz = audio_cues.get("accent_hz")
    if accent_hz:
        sig += 0.18 * np.sin(2.0 * np.pi * float(accent_hz) * t) * np.exp(-t * 5.0)

    # Soft S-curve (Cosine) Attack / Release ป้องกันเสียงกระแทกหู
    atk_n = max(1, min(n // 2, int(audio_cues["attack_s"] * sr)))
    rel_n = max(1, min(n // 2, int(min(0.22, dur * 0.45) * sr)))
    env = np.ones(n, dtype=np.float32)
    env[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, atk_n)))
    env[-rel_n:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel_n)))
    sig *= env

    peak = np.max(np.abs(sig))
    if peak > 0:
        sig = (sig / peak) * 0.85

    # รองรับเสียงหลายจังหวะตามหมวดวัตถุ
    pulse_count = max(1, int(audio_cues.get("pulse_count", 1)))
    if pulse_count > 1:
        gap = int(float(audio_cues.get("pulse_gap_s", 0.09)) * sr)
        out = np.zeros(len(sig) * pulse_count + gap * (pulse_count - 1), dtype=np.float32)
        for pulse in range(pulse_count):
            start = pulse * (len(sig) + gap)
            out[start:start + len(sig)] += sig * (0.88 ** pulse)
        sig = out

    return sig.astype(np.float32)


# =====================================================================
# 4. SPATIAL AUDIO CONV (HRTF Convolution -> Sound Left, Sound Right)
# =====================================================================
class SpatialHRTFConvolver:
    """
    จำลองบล็อก Conv (Spatial audio - head related TF):
      - คำนวณ ITD (เวลาต่างระหว่างหูซ้าย-ขวา จากโมเดลทรงกลมศีรษะ Woodworth)
      - คำนวณ ILD + Head-Shadow FIR Filter (เสียงผ่านศีรษะย่านสูงจะถูกกรองลง)
      - คำนวณ Front-Back Pinna FIR Filter (แยกเสียงหน้า vs หลัง)
    (บนเครื่อง NUC สามารถเปลี่ยนแกนนี้เป็น HRIR จากไฟล์ .sofa ผ่าน libmysofa ได้โดยตรง)
    """

    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr

    @staticmethod
    def _build_lowpass_fir(cutoff_hz: float, num_taps: int = 33, sr: int = SAMPLE_RATE) -> np.ndarray:
        fc = max(0.01, min(0.49, cutoff_hz / sr))
        n = np.arange(num_taps) - (num_taps - 1) / 2.0
        h = np.sinc(2.0 * fc * n) * np.hamming(num_taps)
        h /= np.sum(h)
        return h.astype(np.float32)

    def convolve_binaural(self, mono: np.ndarray, azimuth_deg: float, distance_m: float, gain: float, rear_cue: bool = True) -> np.ndarray:
        """รับเสียง Mono + Spatial cues (position) -> คืนค่า Stereo [N, 2] (sound left, sound right)"""
        rad = math.radians(azimuth_deg)
        sin_a = math.sin(rad)
        is_behind = abs(azimuth_deg) > 90.0

        # 1) ILD (ระดับเสียงซ้าย-ขวา) + แยกซ้าย-ขวาชัดเจน
        pan = max(-1.0, min(1.0, sin_a * 1.45))
        if is_behind and abs(sin_a) > 0.05:
            pan = math.copysign(max(abs(pan), 0.85), pan)
        left_gain = gain * ((1.0 - pan) * 0.5)
        right_gain = gain * ((1.0 + pan) * 0.5)

        # 2) Head Shadow FIR filter: หูฝั่งตรงข้ามวัตถุจะได้ยินย่านแหลมน้อยลง
        if pan < 0:  # วัตถุอยู่ซ้าย -> หูขวาโดนศีรษะบัง
            l_fir = self._build_lowpass_fir(16000.0, sr=self.sr)
            r_fir = self._build_lowpass_fir(2000.0 + 10000.0 * (1.0 + pan), sr=self.sr)
        else:        # วัตถุอยู่ขวา -> หูซ้ายโดนศีรษะบัง
            l_fir = self._build_lowpass_fir(2000.0 + 10000.0 * (1.0 - pan), sr=self.sr)
            r_fir = self._build_lowpass_fir(16000.0, sr=self.sr)

        # 3) Front-Back Pinna cue: ถ้าอยู่ด้านหลัง ลดย่านบนเหลือ ~2200 Hz + เพิ่มเสียงย้ำสั้น 115ms (Rear Double-Tap)
        if is_behind:
            rear_fir = self._build_lowpass_fir(2200.0, sr=self.sr)
            mono_filtered = np.convolve(mono, rear_fir, mode="same")
            if rear_cue:
                tap_delay = int(0.115 * self.sr)
                padded = np.zeros(len(mono_filtered) + tap_delay, dtype=np.float32)
                padded[:len(mono_filtered)] += mono_filtered
                padded[tap_delay:] += mono_filtered * 0.45
                mono = padded
            else:
                mono = mono_filtered

        left_sig = np.convolve(mono, l_fir, mode="same") * left_gain
        right_sig = np.convolve(mono, r_fir, mode="same") * right_gain

        # 4) ITD (Interaural Time Delay) สูงสุด ~0.65 ms (ราว 29 samples @ 44.1kHz)
        head_radius = 0.0875
        c_sound = 343.0
        az_front = abs(math.atan2(abs(sin_a), abs(math.cos(rad))))
        itd_s = (head_radius / c_sound) * (az_front + math.sin(az_front))
        delay_samples = int(round(itd_s * self.sr))

        if delay_samples > 0:
            if sin_a < 0:  # อยู่ซ้าย -> ถึงหูขวาช้ากว่า
                right_sig = np.concatenate([np.zeros(delay_samples, dtype=np.float32), right_sig[:-delay_samples]])
            elif sin_a > 0:  # อยู่ขวา -> ถึงหูซ้ายช้ากว่า
                left_sig = np.concatenate([np.zeros(delay_samples, dtype=np.float32), left_sig[:-delay_samples]])

        # ปรับลดทอนตามระยะทางเล็กน้อย + Soft-Knee Limiter (tanh) กันเสียงกระแทกหู
        dist_atten = 1.0 / max(0.7, 0.6 + 0.3 * distance_m)
        stereo = np.stack([left_sig, right_sig], axis=1) * min(1.0, dist_atten * 1.4)
        stereo = np.tanh(stereo * 1.1) / 1.1
        return np.clip(stereo, -0.95, 0.95).astype(np.float32)


# =====================================================================
# 5. DEMO / WEBCAM RUNNER
# =====================================================================
def stereo_to_wav_bytes(stereo_f32: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """แปลงอาเรย์ Stereo float32 [N, 2] -> ไบต์ไฟล์ WAV (16-bit PCM)"""
    import io
    import wave

    pcm = np.int16(np.clip(stereo_f32, -1.0, 1.0) * 32767)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def play_stereo(stereo_f32: np.ndarray):
    """เล่นเสียง Stereo 3D ข้ามแพลตฟอร์ม: pygame -> sounddevice -> winsound (Win) / aplay,paplay (Ubuntu NUC)"""
    pcm = np.int16(np.clip(stereo_f32, -1.0, 1.0) * 32767)
    try:
        import pygame
        if pygame.mixer.get_init():
            snd = pygame.sndarray.make_sound(pcm)
            ch = pygame.mixer.find_channel(True)
            if ch:
                ch.play(snd)
                return
    except ImportError:
        pass

    try:
        import sounddevice as sd
        sd.play(stereo_f32, SAMPLE_RATE, blocking=False)
        return
    except ImportError:
        pass

    # Fallback: เขียน WAV ชั่วคราวแล้วเล่นผ่าน OS player
    import shutil
    import subprocess
    import tempfile

    wav_bytes = stereo_to_wav_bytes(stereo_f32, SAMPLE_RATE)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.write(wav_bytes)
    tmp.close()
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(tmp_path, winsound.SND_FILENAME)
        else:
            for player in ("paplay", "aplay"):
                if shutil.which(player):
                    subprocess.run([player, tmp_path], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    break
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def run_offline_demo():
    """ทดสอบ Pipeline ทั้งระบบโดยไม่ต้องต่อกล้อง (สร้าง Visual cues จำลอง + เล่นเสียง 3D)"""
    use_pygame = False
    try:
        import pygame
        pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
        use_pygame = True
    except ImportError:
        print("[INFO] ไม่พบ pygame — ใช้โหมดเสียง Windows Built-in (winsound) แทน")

    mapper = VisualToAudioMapper()
    conv = SpatialHRTFConvolver()

    scenarios = [
        ("Person (Adult) เดินมาจากด้านซ้าย", "Person", {"body_scale": 0.85, "stride_ratio": 0.4, "brightness": 0.35, "warmth": 0.55, "saturation": 0.25, "texture_energy": 0.25}, -55.0, 1.8, 0.6),
        ("Person (Child) เสื้อสว่างอยู่ด้านขวาใกล้", "Person", {"body_scale": 0.15, "stride_ratio": 0.6, "brightness": 0.82, "warmth": 0.78, "saturation": 0.65, "texture_energy": 0.55}, 50.0, 1.1, 1.2),
        ("Bicycle กำลังปั่นเข้ามาทางขวา", "Bicycle", None, 40.0, 1.4, 1.4),
        ("Obstacle (สิ่งกีดขวาง) อยู่ด้านหน้าใกล้", "Obstacle", None, 5.0, 1.0, 0.2),
        ("Person (Adult) เดินตามมาจากด้านหลังซ้าย", "Person", {"body_scale": 0.80, "stride_ratio": 0.5, "brightness": 0.40, "warmth": 0.45, "saturation": 0.30, "texture_energy": 0.35}, -135.0, 1.4, 0.9),
    ]

    print("=== ทดสอบสถาปัตยกรรม Spatial Audio Generation System ===")
    for title, cls_name, vcues, az, dist, speed in scenarios:
        if cls_name == "Person" and vcues is not None:
            acues = mapper.map_to_spectrum(vcues, dist, speed)
            v_info = f"scale={vcues['body_scale']}, warmth={vcues['warmth']}, bright={vcues['brightness']}"
        else:
            acues = mapper.map_class_to_spectrum(cls_name, dist, speed)
            v_info = f"class={cls_name}"
        mono = synthesize_from_spectrum(acues)
        stereo = conv.convolve_binaural(mono, az, dist, acues["gain"])
        print(f"\n[Scenario] {title}")
        print(f"  Visual Cues  -> {v_info}")
        print(f"  Audio Cues   -> f0={acues['f0_hz']}Hz, spectrum={acues['spectrum_8band']}")
        print(f"  Spatial Conv -> az={az}deg, dist={dist}m, L_rms={np.sqrt(np.mean(stereo[:,0]**2)):.3f}, R_rms={np.sqrt(np.mean(stereo[:,1]**2)):.3f}")
        play_stereo(stereo)
        if use_pygame:
            time.sleep(acues["duration_s"] + 0.5)
        else:
            time.sleep(0.35)


def run_webcam():
    """รันกับกล้อง Webcam + YOLO-Pose จริง (ครบทั้ง Skeleton, Texture, Map, Spectrum, Conv)"""
    import cv2
    import pygame
    from ultralytics import YOLO

    pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
    pygame.mixer.set_num_channels(16)

    mapper = VisualToAudioMapper()
    conv = SpatialHRTFConvolver()
    model = YOLO("yolov8n-pose.pt")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] เปิดกล้อง Webcam ไม่ได้")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    last_played = {}
    track_hist = {}
    hfov_deg = 70.0

    print("เริ่มระบบ Spatial Audio (YOLO-Pose + Texture + Map + Spectrum + Conv) — กด 'q' เพื่อออก")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        H, W = frame.shape[:2]
        now = time.time()

        res = model.track(frame, persist=True, verbose=False)[0]
        if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
            tids = res.boxes.id.int().cpu().tolist()
            boxes = res.boxes.xyxy.cpu().numpy()
            kpts_all = res.keypoints.xy.cpu().numpy()
            confs_all = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones((len(tids), 17))

            for tid, bbox, kpts, confs in zip(tids, boxes, kpts_all, confs_all):
                # 1) Visual cues (Skeleton + Texture)
                vcues = extract_visual_cues(frame, bbox, kpts, confs)

                # 2) Spatial cues (Azimuth + Distance + Closing Speed)
                cx = (bbox[0] + bbox[2]) * 0.5
                az_deg = ((cx / W) - 0.5) * hfov_deg
                dist = max(0.5, min(4.5, 480.0 / max(vcues["skeleton_h_px"], 30.0)))

                hist = track_hist.get(tid, [])
                hist.append((now, dist))
                hist = [(t, d) for (t, d) in hist if now - t <= 1.0]
                track_hist[tid] = hist
                speed = 0.0
                if len(hist) >= 2 and (hist[-1][0] - hist[0][0]) > 0.1:
                    speed = max(0.0, (hist[0][1] - hist[-1][1]) / (hist[-1][0] - hist[0][0]))

                # 3) Map -> Audio cues (Spectrum)
                acues = mapper.map_to_spectrum(vcues, dist, speed)

                # 4) Rhythm scheduler -> Synthesize -> HRTF Conv
                if now - last_played.get(tid, 0.0) >= acues["interval_s"]:
                    last_played[tid] = now
                    def _worker(a=acues, az=az_deg, d=dist):
                        mono = synthesize_from_spectrum(a)
                        stereo = conv.convolve_binaural(mono, az, d, a["gain"])
                        play_stereo(stereo)
                    threading.Thread(target=_worker, daemon=True).start()

                # วาดผลบนหน้าจอ
                x1, y1, x2, y2 = [int(v) for v in bbox]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 120), 2)
                txt = f"ID:{tid} f0:{acues['f0_hz']:.0f}Hz {dist:.1f}m {az_deg:+.0f}deg"
                cv2.putText(frame, txt, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 120), 2)

        cv2.imshow("Spatial Audio Generation System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_interactive_tuner():
    """โหมดปรับจูนเสียง Spectrum & ทิศทาง 360 องศาบนโน้ตบุ๊ก"""
    try:
        import pygame
        pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
    except ImportError:
        pass

    mapper = VisualToAudioMapper()
    conv = SpatialHRTFConvolver()
    vcues = {"body_scale": 0.8, "stride_ratio": 0.4, "brightness": 0.5, "warmth": 0.6, "saturation": 0.3, "texture_energy": 0.3}
    az, dist, speed = 0.0, 1.5, 0.5

    print("=== โหมดจูนเสียง 3D & Spectrum (--tune) ===")
    print("คำสั่ง: az <องศา -180..180> | dist <ม.> | scale <0..1> | warm <0..1> | bright <0..1> | sweep | play | q")

    while True:
        ac = mapper.map_to_spectrum(vcues, dist, speed)
        cmd = input(f"[az={az:+.0f}° dist={dist:.1f}m f0={ac['f0_hz']}Hz scale={vcues['body_scale']} warm={vcues['warmth']} bright={vcues['brightness']}] > ").strip().lower()
        if not cmd or cmd == "play":
            mono = synthesize_from_spectrum(ac)
            stereo = conv.convolve_binaural(mono, az, dist, ac["gain"])
            play_stereo(stereo)
        elif cmd == "q":
            break
        elif cmd == "sweep":
            for deg, name in [(0, "หน้า"), (45, "หน้าขวา"), (90, "ขวา"), (135, "ขวาหลัง"), (180, "หลัง"), (-135, "ซ้ายหลัง"), (-90, "ซ้าย"), (-45, "หน้าซ้าย")]:
                print(f"  -> {name} ({deg:+}°)")
                mono = synthesize_from_spectrum(ac)
                stereo = conv.convolve_binaural(mono, deg, dist, ac["gain"])
                play_stereo(stereo)
                time.sleep(0.55)
        else:
            parts = cmd.split()
            if len(parts) == 2:
                k, v = parts[0], float(parts[1])
                if k == "az":
                    az = max(-180.0, min(180.0, v))
                elif k == "dist":
                    dist = max(0.4, min(4.5, v))
                elif k == "scale":
                    vcues["body_scale"] = max(0.0, min(1.0, v))
                elif k == "warm":
                    vcues["warmth"] = max(0.0, min(1.0, v))
                elif k == "bright":
                    vcues["brightness"] = max(0.0, min(1.0, v))
                ac = mapper.map_to_spectrum(vcues, dist, speed)
                mono = synthesize_from_spectrum(ac)
                stereo = conv.convolve_binaural(mono, az, dist, ac["gain"])
                play_stereo(stereo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="ทดสอบแบบไม่ต้องต่อกล้อง")
    parser.add_argument("--tune", action="store_true", help="โหมดปรับจูนสเปกตรัมและทิศทาง 360 องศา")
    parser.add_argument("--webcam", action="store_true", help="ทดสอบกับกล้อง Webcam + YOLO-Pose")
    parser.add_argument("--selftest", action="store_true", help="ตรวจสอบฟังก์ชันภายในโดยไม่เปิดเสียง")
    args = parser.parse_args()

    if args.selftest:
        dummy_img = np.full((480, 640, 3), 180, dtype=np.uint8)
        dummy_kpts = np.zeros((17, 2), dtype=np.float32)
        dummy_kpts[0] = [320, 100]
        dummy_kpts[5], dummy_kpts[6] = [290, 160], [350, 160]
        dummy_kpts[11], dummy_kpts[12] = [300, 260], [340, 260]
        dummy_kpts[15], dummy_kpts[16] = [300, 380], [340, 380]
        dummy_confs = np.ones(17, dtype=np.float32)

        vc = extract_visual_cues(dummy_img, [270, 90, 370, 390], dummy_kpts, dummy_confs)
        mapper = VisualToAudioMapper()
        ac = mapper.map_to_spectrum(vc, 1.5, 0.8)
        mono = synthesize_from_spectrum(ac)
        conv = SpatialHRTFConvolver()
        stereo_l = conv.convolve_binaural(mono, -60.0, 1.5, ac["gain"])
        stereo_r = conv.convolve_binaural(mono, 60.0, 1.5, ac["gain"])
        stereo_back_l = conv.convolve_binaural(mono, -135.0, 1.5, ac["gain"])
        assert stereo_l.shape[1] == 2 and np.mean(np.abs(stereo_l[:, 0])) > np.mean(np.abs(stereo_l[:, 1]))
        assert stereo_r.shape[1] == 2 and np.mean(np.abs(stereo_r[:, 1])) > np.mean(np.abs(stereo_r[:, 0]))
        assert stereo_back_l.shape[0] > mono.shape[0] and np.mean(np.abs(stereo_back_l[:, 0])) > np.mean(np.abs(stereo_back_l[:, 1]))
        print("SELFTEST OK:", {"visual_cues": vc, "audio_cues": ac, "stereo_shape": stereo_l.shape, "rear_shape": stereo_back_l.shape})
    elif args.tune:
        run_interactive_tuner()
    elif args.webcam:
        run_webcam()
    else:
        run_offline_demo()
