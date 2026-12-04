"""
ROS 2 Dual-Camera Bridge -> Spatial Audio Generation System (NUC-Ready)
ออกแบบให้เอาไปวางบน #NUC 29 แล้วใช้งานได้เลย:
  - อ่านค่าตั้งค่าจาก nuc_config.yaml
  - Auto-Discover Topics: ค้นหา Topic DetectionArray (/yolo/..., /left_yolo/..., /right_yolo/..., /merge...) อัตโนมัติ
  - รองรับทั้ง yolo_msgs และ yolov8_msgs
  - รวมกล้องซ้าย-ขวาในเฟรม base_link + ตัดตัวซ้ำ + คำนวณ Azimuth/Distance/Closing Speed
  - ใช้ Visual cues (Skeleton + Texture) -> ML Map (ml_map_weights.json) -> Spectrum -> HRTF Conv -> Stereo L/R

ทดสอบบน Windows (ไม่ต้องมี ROS 2):
  python ros2_spatial_audio_bridge.py --selftest

รันจริงบน #NUC 29 (Ubuntu + ROS 2):
  python3 ros2_spatial_audio_bridge.py
"""

import argparse
import json
import math
import os
import re
import threading
import time
import wave
import numpy as np

from spatial_audio_pipeline import (
    SAMPLE_RATE,
    SpatialHRTFConvolver,
    VisualToAudioMapper,
    extract_visual_cues,
    classify_clothing_color,
    play_stereo,
    synthesize_from_spectrum,
)


COCO_PERSON = {"person"}
COCO_BICYCLE = {"bicycle"}
COCO_VEHICLE = {"car", "motorcycle", "bus", "truck"}


def load_nuc_config(config_path: str = None) -> dict:
    defaults = {
        "auto_discover_topics": True,
        "detection_topics": [
            "/yolo/cam0/detections_3d",
            "/yolo/cam1/detections_3d",
            "/yolo/merged/detections_3d",
            "/left_yolo/detections_3d",
            "/right_yolo/detections_3d",
            "/left_yolo_obj/detections_3d",
            "/right_yolo_obj/detections_3d",
            "/yolo/detections_3d",
            "/detections_3d",
        ],
        "image_topics": {
            "left": "/left_camera/color/image_raw",
            "right": "/right_camera/color/image_raw",
        },
        "camera_image_topics": {
            "cam0": "/left_camera/color/image_raw",
            "cam1": "/right_camera/color/image_raw",
        },
        "merge_radius_m": 0.55,
        "stale_timeout_s": 0.45,
        "max_simultaneous_objects": 3,
        "scheduler_hz": 20.0,
        "audio_enabled": False,
        "prefer_merged_detection_topic": True,
        "allow_raw_detection_fallback": False,
        "use_wav_category_sounds": True,
        "sounds_dir": "sounds",
        "sounds_config": "sounds_config.yaml",
        "rear_cue": True,
        "comfort_gain_limit": 0.90,
    }
    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nuc_config.yaml")
    if os.path.isfile(config_path):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            defaults.update(loaded)
        except Exception as e:
            print(f"[WARN] Could not parse {config_path}: {e}")
    return defaults


def load_sound_assets(config: dict, base_dir: str = None) -> dict:
    """Load configured WAV paths; missing/invalid assets fall back to synthesis."""
    if not config.get("use_wav_category_sounds", True):
        return {}
    base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))
    sounds_dir = config.get("sounds_dir", "sounds")
    config_path = config.get("sounds_config", "sounds_config.yaml")
    if not os.path.isabs(sounds_dir):
        sounds_dir = os.path.join(base_dir, sounds_dir)
    if not os.path.isabs(config_path):
        config_path = os.path.join(base_dir, config_path)
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            mappings = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[WARN] Could not load WAV sound map {config_path}: {e}; using synthesized sounds")
        return {}
    assets = {}
    allowed_categories = {
        str(name).strip().lower()
        for name in config.get("wav_sound_categories", [])
    }
    for class_name, filenames in mappings.items():
        if allowed_categories and str(class_name).strip().lower() not in allowed_categories:
            continue
        if isinstance(filenames, str):
            filenames = [filenames]
        paths = [os.path.join(sounds_dir, name) for name in filenames or []]
        valid_paths = [path for path in paths if os.path.isfile(path)]
        if valid_paths:
            assets[str(class_name).strip().lower()] = valid_paths
        elif paths:
            print(f"[WARN] No WAV files found for {class_name}; using synthesized sounds")
    return assets


def load_mono_wav(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read PCM WAV as normalized mono float32 and resample to the HRTF rate."""
    with wave.open(path, "rb") as wf:
        channels, width, rate, frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        if channels < 1 or rate < 1 or frames < 1:
            raise ValueError("WAV has no audio frames")
        raw = wf.readframes(frames)
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        vals = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
        samples = vals.astype(np.float32) / 8388608.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != sample_rate:
        count = max(1, int(round(len(samples) * sample_rate / rate)))
        old_t = np.arange(len(samples), dtype=np.float64) / rate
        new_t = np.arange(count, dtype=np.float64) / sample_rate
        samples = np.interp(new_t, old_t, samples).astype(np.float32)
    return np.clip(samples, -1.0, 1.0).astype(np.float32)


def normalize_class(raw_name: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", str(raw_name).strip().lower()).strip("_")
    tokens = set(name.split("_"))
    if tokens & {"child", "kid", "boy", "girl", "juvenile"}:
        return "Person_Child"
    if tokens & {"female", "woman", "women", "lady"}:
        return "Person_Female"
    if tokens & {"male", "man", "men"}:
        return "Person_Male"
    if tokens & {"adult", "grownup"}:
        return "Person_Adult"
    if name in COCO_PERSON or tokens & {"person", "human"}:
        return "Person"
    if name in COCO_BICYCLE or name in {"bike", "cycle"}:
        return "Bicycle"
    if name in COCO_VEHICLE:
        return "Vehicle_" + name.title()
    obstacle_labels = {
        "traffic_light": "Traffic_Light",
        "stop_sign": "Stop_Sign",
        "fire_hydrant": "Fire_Hydrant",
        "bench": "Bench",
        "chair": "Chair",
        "potted_plant": "Potted_Plant",
        "backpack": "Backpack",
        "suitcase": "Suitcase",
        "skateboard": "Skateboard",
        "cone": "Cone",
        "bollard": "Bollard",
        "curb": "Curb",
    }
    if name in obstacle_labels:
        return "Obstacle_" + obstacle_labels[name]
    return "Obstacle"


def ros_baselink_to_spatial(x_fwd: float, y_left: float):
    """
    แปลงพิกัด ROS 2 base_link (+X=หน้า, +Y=ซ้าย) -> (distance_m, azimuth_deg)
    โดย azimuth_deg: 0=หน้า, ลบ=ซ้าย, บวก=ขวา, +-180=หลัง
    """
    dist = math.hypot(x_fwd, y_left)
    az_deg = -math.degrees(math.atan2(y_left, x_fwd))
    return round(dist, 3), round(az_deg, 1)


def discover_detection_topics(topics_and_types, det_msg_types, configured_topics, auto_discover=True, prefer_merged=True):
    """Discover DetectionArray topics, preferring base_link merged input to avoid duplicate/raw-frame processing."""
    active_map = {topic: types for topic, types in topics_and_types}
    targets = []
    if auto_discover:
        for topic, types in active_map.items():
            if not any(token in topic.lower() for token in ("3d", "merge", "yolo")):
                continue
            targets.extend((topic, det_msg_types[type_name]) for type_name in types if type_name in det_msg_types)
    if not targets:
        for topic in configured_topics:
            targets.extend(
                (topic, det_msg_types[type_name])
                for type_name in active_map.get(topic, [])
                if type_name in det_msg_types
            )
    if prefer_merged:
        merged_targets = [item for item in targets if item[0] == "/yolo/merged/detections_3d"]
        if merged_targets:
            return list(dict.fromkeys(merged_targets))
    return list(dict.fromkeys(targets))


def apply_detection_topic_safety(targets, merged_available, prefer_merged=True, allow_raw_fallback=False):
    """Avoid raw camera detections with unknown frames unless deployment explicitly enables them."""
    merged = [item for item in targets if item[0] == "/yolo/merged/detections_3d"]
    if prefer_merged and merged_available and merged:
        return merged
    if prefer_merged and not merged_available and not allow_raw_fallback:
        return []
    return targets


def resolve_image_key(source_topic: str, detection_id: str, camera_image_topics: dict, image_topics: dict):
    """Choose a configured image by merged detection ID, source topic, or legacy namespace."""
    detection_id = str(detection_id or "").lower()
    source_topic = str(source_topic or "").lower()
    camera_key = None
    if detection_id.startswith("cam0_") or "cam0" in source_topic:
        camera_key = "cam0"
    elif detection_id.startswith("cam1_") or "cam1" in source_topic:
        camera_key = "cam1"
    if camera_key in camera_image_topics:
        return camera_image_topics[camera_key]
    for side in ("left", "right"):
        if side in source_topic:
            return side
    return None


class DualCameraFusionProcessor:
    """รวมผลตรวจจับจากกล้องซ้าย/ขวา (และกล้องรวม) ในเฟรม base_link -> สร้างเสียง 3D"""

    def __init__(self, merge_radius_m: float = 0.55, stale_timeout_s: float = 0.45, max_objects: int = 3, rear_cue: bool = True, gain_limit: float = 0.90, min_global_gap_s: float = 0.22, camera_image_topics: dict = None, sound_assets: dict = None):
        self.merge_radius_m = merge_radius_m
        self.stale_timeout_s = stale_timeout_s
        self.max_objects = max_objects
        self.rear_cue = rear_cue
        self.gain_limit = gain_limit
        self.min_global_gap_s = min_global_gap_s
        self.camera_image_topics = camera_image_topics or {
            "cam0": "/left_camera/color/image_raw",
            "cam1": "/right_camera/color/image_raw",
        }
        self.sound_assets = sound_assets or {}
        self.sound_variant_index = {}
        self.sound_cache = {}

        self.mapper = VisualToAudioMapper()
        self.convolver = SpatialHRTFConvolver()

        self.cam_detections = {}   # {source_key: [det, ...]}
        self.cam_timestamps = {}   # {source_key: timestamp}
        self.cam_frames = {}       # keyed by image topic or legacy camera side
        self.cam_frame_timestamps = {}
        self.track_history = {}
        self.last_played = {}
        self.track_play_counts = {}
        self.last_global_play_time = 0.0
        self.lock = threading.Lock()

    def _get_wav_for_class(self, class_name: str):
        paths = self.sound_assets.get(str(class_name).strip().lower())
        if not paths:
            return None, None
        idx = self.sound_variant_index.get(class_name, 0) % len(paths)
        self.sound_variant_index[class_name] = idx + 1
        path = paths[idx]
        try:
            if path not in self.sound_cache:
                self.sound_cache[path] = load_mono_wav(path)
            return path, self.sound_cache[path]
        except Exception as e:
            print(f"[WARN] Could not load WAV {path}: {e}; using synthesized sound")
            return None, None

    def update_image(self, side: str, frame_bgr: np.ndarray, now: float = None):
        if now is None:
            now = time.time()
        with self.lock:
            self.cam_frames[side] = frame_bgr
            self.cam_frame_timestamps[side] = now

    def update_detections(self, source_key: str, dets: list, now: float = None):
        if now is None:
            now = time.time()
        with self.lock:
            self.cam_detections[source_key] = dets
            self.cam_timestamps[source_key] = now

    def _prune_track_state(self, now: float):
        """Drop state for tracks that have not appeared for several seconds."""
        retention_s = max(5.0, self.stale_timeout_s * 10.0)
        for tid, history in list(self.track_history.items()):
            last_seen = history[-1][0] if history else float("-inf")
            if now - last_seen > retention_s:
                self.track_history.pop(tid, None)
                self.last_played.pop(tid, None)
                self.track_play_counts.pop(tid, None)

    def fuse_and_select(self, now: float = None) -> list:
        """รวมการตรวจจับจากทุกกล้อง/Topic และตัดตัวซ้ำที่อยู่ใกล้กันใน base_link"""
        if now is None:
            now = time.time()

        with self.lock:
            candidates = []
            for src_key, dets in self.cam_detections.items():
                if now - self.cam_timestamps.get(src_key, 0.0) > self.stale_timeout_s:
                    continue
                low_k = src_key.lower()
                cam_side = "right" if ("right" in low_k or "cam1" in low_k) else "left"
                for d in dets:
                    item = dict(d)
                    item["source_key"] = src_key
                    item["side"] = cam_side
                    item["image_key"] = resolve_image_key(
                        src_key, d.get("id"), self.camera_image_topics, {}
                    ) or cam_side
                    item["norm_class"] = normalize_class(d.get("class_name", "obstacle"))
                    candidates.append(item)

        candidates.sort(key=lambda c: float(c.get("score", 0.5)), reverse=True)
        fused = []
        for cand in candidates:
            duplicate = False
            for kept in fused:
                cand_group = cand["norm_class"].split("_", 1)[0]
                kept_group = kept["norm_class"].split("_", 1)[0]
                if cand_group == kept_group and (
                    cand_group in ("Person", "Vehicle") or cand["norm_class"] == kept["norm_class"]
                ):
                    dist_3d = math.hypot(cand["x"] - kept["x"], cand["y"] - kept["y"])
                    if dist_3d <= self.merge_radius_m:
                        duplicate = True
                        break
            if not duplicate:
                fused.append(cand)
        return fused

    def step(self, now: float = None, play_audio: bool = True, return_all: bool = False) -> list:
        """ประมวลผล 1 รอบ -> คืนค่าคำสั่งเสียง 3D (หรือทุกวัตถุที่ฟิวส์ได้ถ้า return_all=True)"""
        if now is None:
            now = time.time()

        objects = self.fuse_and_select(now=now)
        self._prune_track_state(now)
        for obj in objects:
            dist, az = ros_baselink_to_spatial(obj["x"], obj["y"])
            obj["distance_m"] = dist
            obj["azimuth_deg"] = az
        objects.sort(key=lambda o: o["distance_m"])
        objects = objects[:self.max_objects]
        active_count = max(1, len(objects))
        # ลด Gain รวมเมื่อมีหลายคน/หลายวัตถุพร้อมกัน (1/sqrt(N)) ป้องกันล้าหู
        crowd_scale = 1.0 / math.sqrt(active_count)
        rear_count = sum(1 for o in objects if abs(o["azimuth_deg"]) > 90.0)
        # ถ้าด้านหลังมี >= 2 คน ใช้โหมดเสียงอุ่นจังหวะเดียวแทน Double-tap เพื่อไม่ให้รัวเกินไป
        use_rear_double_tap = self.rear_cue and (rear_count <= 1)

        outputs = []
        played_this_tick = False
        for obj in objects:
            dist = max(0.3, obj["distance_m"])
            az = obj["azimuth_deg"]
            cls_name = obj["norm_class"]
            tid = f"{cls_name}_{obj.get('id', obj['source_key'])}"

            hist = self.track_history.get(tid, [])
            hist.append((now, dist))
            hist = [(t, d) for (t, d) in hist if now - t <= 1.0]
            self.track_history[tid] = hist
            speed = 0.0
            if len(hist) >= 2 and (hist[-1][0] - hist[0][0]) > 0.1:
                speed = max(0.0, (hist[0][1] - hist[-1][1]) / (hist[-1][0] - hist[0][0]))

            person_type = cls_name.startswith("Person")
            clothing_color = "unknown"
            color_confidence = 0.0
            visual_cues = None
            if person_type:
                image_key = obj.get("image_key", obj["side"])
                frame = self.cam_frames.get(image_key)
                frame_age = now - self.cam_frame_timestamps.get(image_key, float("inf"))
                if frame is not None and 0.0 <= frame_age <= self.stale_timeout_s and "bbox2d" in obj:
                    vcues = extract_visual_cues(
                        frame, obj["bbox2d"], obj.get("kpts_xy"), obj.get("kpts_conf")
                    )
                    visual_cues = vcues
                    clothing_color = vcues.get("clothing_color", "unknown")
                    color_confidence = float(vcues.get("color_confidence", 0.0))
                elif "vcues" in obj:
                    vcues = obj["vcues"]
                    visual_cues = vcues
                    clothing_color = vcues.get("clothing_color", "unknown")
                    color_confidence = float(vcues.get("color_confidence", 0.0))
                else:
                    vcues = {"body_scale": 0.75, "stride_ratio": 0.4, "brightness": 0.5, "warmth": 0.5, "saturation": 0.3, "texture_energy": 0.3, "clothing_color": "unknown", "color_confidence": 0.0}
                    visual_cues = vcues
                acues = self.mapper.map_person_to_spectrum(vcues, dist, speed, cls_name)
            else:
                acues = self.mapper.map_class_to_spectrum(cls_name, dist, speed)

            # Anti-Startle First-Appearance Ramp: ครั้งแรกที่เจอ ID ใหม่ เริ่มที่ 55% -> 80% -> 100%
            seen_cnt = self.track_play_counts.get(tid, 0)
            first_ramp = 0.55 if seen_cnt == 0 else (0.80 if seen_cnt == 1 else 1.0)
            acues["gain"] = round(min(self.gain_limit, acues["gain"] * crowd_scale * first_ramp), 3)

            # Staggered Queue: ไม่ให้ 2 วัตถุดังชนกันในจังหวะเดียว (เว้นอย่างน้อย min_global_gap_s)
            is_track_due = (now - self.last_played.get(tid, 0.0) >= acues["interval_s"])
            global_ready = (not played_this_tick) and (now - self.last_global_play_time >= self.min_global_gap_s)
            due = is_track_due and global_ready
            if due:
                self.last_played[tid] = now
                self.last_global_play_time = now
                self.track_play_counts[tid] = seen_cnt + 1
                played_this_tick = True

            wav_path, wav_mono = self._get_wav_for_class(cls_name) if due else (None, None)

            if due or return_all:
                outputs.append({
                    "timestamp": now,
                    "track_id": tid,
                    "class": cls_name,
                    "visual_cues": visual_cues,
                    "clothing_color": clothing_color,
                    "color_confidence": round(color_confidence, 2),
                    "source_cam": obj["source_key"],
                    "x_fwd": round(float(obj["x"]), 2),
                    "y_left": round(float(obj["y"]), 2),
                    "distance_m": dist,
                    "azimuth_deg": az,
                    "closing_speed_mps": round(speed, 2),
                    "triggered": due,
                    "crowd_scale": round(crowd_scale, 2),
                    "first_seen_ramp": first_ramp,
                    "rear_cue": use_rear_double_tap,
                    "sound_source": "wav" if wav_path else "synthesized",
                    "sound_asset": os.path.basename(wav_path) if wav_path else None,
                    "audio_cues": acues,
                })

            if due and play_audio:
                def _worker(a=acues, angle=az, d=dist, rc=use_rear_double_tap, wav=wav_mono):
                    mono = wav if wav is not None else synthesize_from_spectrum(a)
                    stereo = self.convolver.convolve_binaural(mono, angle, d, a["gain"], rear_cue=rc)
                    play_stereo(stereo)
                threading.Thread(target=_worker, daemon=True).start()
        return outputs


def run_ros2_node():
    """รันเป็น ROS 2 Node บน #NUC 29 พร้อม Auto-Discover DetectionArray Topics"""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from sensor_msgs.msg import Image

    try:
        import pygame
        pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
        pygame.mixer.set_num_channels(16)
    except Exception as e:
        print(f"[INFO] pygame mixer unavailable ({e}), falling back to OS audio player")

    # รองรับทั้ง yolo_msgs และ yolov8_msgs
    det_msg_types = {}
    try:
        from yolo_msgs.msg import DetectionArray as YoloDetArray
        det_msg_types["yolo_msgs/msg/DetectionArray"] = YoloDetArray
    except ImportError:
        pass
    try:
        from yolov8_msgs.msg import DetectionArray as Yv8DetArray
        det_msg_types["yolov8_msgs/msg/DetectionArray"] = Yv8DetArray
    except ImportError:
        pass

    if not det_msg_types:
        raise RuntimeError("Neither yolo_msgs nor yolov8_msgs is available in this ROS 2 environment.")

    cfg = load_nuc_config()
    sound_assets = load_sound_assets(cfg)

    class SuonaSpatialAudioNode(Node):
        def __init__(self):
            super().__init__("suona_spatial_audio_bridge")
            self.cfg = cfg
            self.processor = DualCameraFusionProcessor(
                merge_radius_m=float(cfg.get("merge_radius_m", 0.55)),
                stale_timeout_s=float(cfg.get("stale_timeout_s", 0.45)),
                max_objects=int(cfg.get("max_simultaneous_objects", 3)),
                rear_cue=bool(cfg.get("rear_cue", True)),
                gain_limit=float(cfg.get("comfort_gain_limit", 0.90)),
                camera_image_topics=cfg.get("camera_image_topics", {}),
                sound_assets=sound_assets,
            )
            self.subscribed_topics = set()
            self.detection_subscriptions = {}
            self.dynamic_subs = []
            self.missing_topic_warnings = set()
            self.camera_image_topics = cfg.get("camera_image_topics", {})

            # Subscribe ภาพกล้องซ้าย/ขวาสำหรับ Texture extraction
            img_topics = cfg.get("image_topics", {})
            image_keys_by_topic = {}
            for side, topic in img_topics.items():
                image_keys_by_topic.setdefault(topic, set()).add(side)
            for camera, topic in self.camera_image_topics.items():
                image_keys_by_topic.setdefault(topic, set()).add(topic)
            for topic, image_keys in image_keys_by_topic.items():
                self.dynamic_subs.append(
                    self.create_subscription(Image, topic, lambda m, keys=tuple(image_keys): self._on_img(keys, m), qos_profile_sensor_data)
                )

            self.debug_pub = self.create_publisher(String, "/suona/audio_debug", 10)
            hz = float(cfg.get("scheduler_hz", 20.0))
            self.create_timer(1.0 / max(1.0, hz), self._on_timer)
            self.create_timer(2.0, self._discover_topics)
            self._discover_topics()
            self.get_logger().info("Suona Spatial Audio Bridge started (Auto-discovering DetectionArray topics...)")

        def _discover_topics(self):
            topics_and_types = self.get_topic_names_and_types()
            active_map = {topic: types for topic, types in topics_and_types}
            configured_topics = self.cfg.get("detection_topics", [])
            merge_topic_active = (
                "/yolo/merged/detections_3d" in active_map
                and any(tname in det_msg_types for tname in active_map["/yolo/merged/detections_3d"])
            )
            prefer_merged_active = merge_topic_active and self.cfg.get("prefer_merged_detection_topic", True)
            if prefer_merged_active:
                for raw_topic in list(self.detection_subscriptions):
                    if raw_topic == "/yolo/merged/detections_3d":
                        continue
                    old_sub = self.detection_subscriptions.pop(raw_topic, None)
                    if old_sub is not None:
                        self.destroy_subscription(old_sub)
                        self.dynamic_subs = [sub for sub in self.dynamic_subs if sub is not old_sub]
                        self.subscribed_topics.discard(raw_topic)
            targets = discover_detection_topics(
                topics_and_types,
                det_msg_types,
                configured_topics,
                self.cfg.get("auto_discover_topics", True),
                self.cfg.get("prefer_merged_detection_topic", True),
            )
            targets = apply_detection_topic_safety(
                targets,
                merge_topic_active,
                self.cfg.get("prefer_merged_detection_topic", True),
                self.cfg.get("allow_raw_detection_fallback", False),
            )
            if (
                self.cfg.get("prefer_merged_detection_topic", True)
                and not merge_topic_active
                and not self.cfg.get("allow_raw_detection_fallback", False)
                and "/yolo/merged/detections_3d" not in self.missing_topic_warnings
            ):
                self.get_logger().warning(
                    "Waiting for /yolo/merged/detections_3d in base_link; raw fallback is disabled until verified. Will keep retrying."
                )
                self.missing_topic_warnings.add("/yolo/merged/detections_3d")
            for topic in configured_topics:
                if prefer_merged_active and topic != "/yolo/merged/detections_3d":
                    continue
                if (
                    self.cfg.get("prefer_merged_detection_topic", True)
                    and not self.cfg.get("allow_raw_detection_fallback", False)
                    and topic != "/yolo/merged/detections_3d"
                ):
                    continue
                if topic not in active_map or not any(tname in det_msg_types for tname in active_map[topic]):
                    if topic not in self.missing_topic_warnings:
                        self.get_logger().warning(f"Waiting for DetectionArray topic {topic}; will retry discovery")
                        self.missing_topic_warnings.add(topic)

            for topic, msg_cls in targets:
                if topic not in self.subscribed_topics:
                    try:
                        subscription = self.create_subscription(
                            msg_cls, topic, lambda m, tp=topic: self._on_det(tp, m), 10
                        )
                        self.dynamic_subs.append(subscription)
                        self.detection_subscriptions[topic] = subscription
                        self.subscribed_topics.add(topic)
                        self.get_logger().info(f"Subscribed to detection topic: {topic}")
                    except Exception as e:
                        if topic not in self.missing_topic_warnings:
                            self.get_logger().warning(f"Could not subscribe to {topic}: {e}; will retry")
                            self.missing_topic_warnings.add(topic)

        def _on_img(self, image_keys, msg: Image):
            if msg.encoding in ("bgr8", "rgb8"):
                arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
                if msg.encoding == "rgb8":
                    arr = arr[:, :, ::-1]
                for image_key in image_keys:
                    self.processor.update_image(image_key, arr)

        def _on_det(self, source_topic: str, msg):
            dets = []
            for d in msg.detections:
                pos = d.bbox3d.center.position
                cx, cy = d.bbox.center.position.x, d.bbox.center.position.y
                bw, bh = d.bbox.size.x, d.bbox.size.y
                item = {
                    "id": d.id or f"{d.class_name}_{int(cx)}",
                    "class_name": d.class_name,
                    "score": d.score,
                    "x": float(pos.x),
                    "y": float(pos.y),
                    "z": float(pos.z),
                    "bbox2d": [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5],
                }
                if hasattr(d, "keypoints") and d.keypoints.data:
                    kpts = np.zeros((17, 2), dtype=np.float32)
                    confs = np.zeros(17, dtype=np.float32)
                    for kp in d.keypoints.data:
                        idx = int(kp.id) - 1 if kp.id > 0 else int(kp.id)
                        if 0 <= idx < 17:
                            kpts[idx] = [kp.point.x, kp.point.y]
                            confs[idx] = kp.score
                    item["kpts_xy"] = kpts
                    item["kpts_conf"] = confs
                dets.append(item)
            self.processor.update_detections(source_topic, dets)

        def _on_timer(self):
            cmds = self.processor.step(play_audio=bool(self.cfg.get("audio_enabled", True)))
            if cmds:
                out = String()
                out.data = json.dumps(cmds, ensure_ascii=False)
                self.debug_pub.publish(out)

    rclpy.init()
    node = SuonaSpatialAudioNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true", help="ทดสอบรวมกล้องซ้าย-ขวา + คลาสหลากหลายโดยไม่ต้องมี ROS 2")
    args = parser.parse_args()

    if args.selftest:
        assert normalize_class("person") == "Person"
        assert normalize_class("person_child") == "Person_Child"
        assert normalize_class("woman") == "Person_Female"
        assert normalize_class("man") == "Person_Male"
        assert normalize_class("motorcycle") == "Vehicle_Motorcycle"
        assert normalize_class("traffic light") == "Obstacle_Traffic_Light"
        red_roi = np.zeros((24, 24, 3), dtype=np.uint8)
        red_roi[:, :, 2] = 220
        assert classify_clothing_color(red_roi)[0] == "red"
        red_frame = np.zeros((80, 80, 3), dtype=np.uint8)
        red_frame[:, :, 2] = 220
        red_visual_cues = extract_visual_cues(red_frame, [0, 0, 80, 80], None, None)
        assert red_visual_cues["clothing_color"] == "red"
        person_mapper = VisualToAudioMapper(auto_load=False)
        person_audio = person_mapper.map_person_to_spectrum(
            {"body_scale": 0.5, "stride_ratio": 0.3, "brightness": 0.5, "warmth": 0.5,
             "saturation": 0.8, "texture_energy": 0.2, "clothing_color": "red", "color_confidence": 0.9},
            1.5, 0.0, "Person_Child"
        )
        assert person_audio["pulse_count"] == 2 and person_audio["accent_hz"] == 261.63
        assert len(synthesize_from_spectrum(person_audio)) > int(person_audio["duration_s"] * SAMPLE_RATE)
        female_audio = person_mapper.map_person_to_spectrum(
            {"body_scale": 0.5, "stride_ratio": 0.3, "brightness": 0.5, "warmth": 0.5,
             "saturation": 0.3, "texture_energy": 0.2}, 1.5, 0.0, "Person_Female"
        )
        assert female_audio["f0_hz"] != person_audio["f0_hz"]
        assert person_mapper.map_class_to_spectrum("Vehicle_Truck", 1.5, 0.0)["pulse_count"] == 3
        all_sound_assets = load_sound_assets({"use_wav_category_sounds": True})
        for sound_class in ("person", "person_child", "bicycle", "vehicle_car", "obstacle"):
            assert all_sound_assets.get(sound_class), f"No configured WAVs found for {sound_class}"
            wav_path = all_sound_assets[sound_class][0]
            mono = load_mono_wav(wav_path)
            assert mono.ndim == 1 and len(mono) > 0 and np.isfinite(mono).all()
        sound_assets = load_sound_assets({
            "use_wav_category_sounds": True,
            "wav_sound_categories": ["Bicycle", "Vehicle_Car", "Obstacle"],
        })
        assert set(sound_assets) == {"bicycle", "vehicle_car", "obstacle"}
        wav_proc = DualCameraFusionProcessor(sound_assets=sound_assets)
        expected_assets = {
            "Bicycle": "bicycle_marimba.wav",
            "Vehicle_Car": "vehicle_car_soft.wav",
            "Obstacle": "obstacle_knock.wav",
        }
        selected_wav = None
        bike_samples = None
        for category, expected_name in expected_assets.items():
            selected_wav, category_samples = wav_proc._get_wav_for_class(category)
            assert selected_wav and os.path.basename(selected_wav) == expected_name
            assert category_samples.ndim == 1 and len(category_samples) > 0
            if category == "Bicycle":
                bike_samples = category_samples
        assert wav_proc._get_wav_for_class("Person_Female") == (None, None)
        assert wav_proc._get_wav_for_class("Person_Child") == (None, None)
        hrtf_wav = wav_proc.convolver.convolve_binaural(bike_samples, 35.0, 1.5, 0.5)
        assert hrtf_wav.ndim == 2 and hrtf_wav.shape[1] == 2
        wav_proc.update_detections(
            "/yolo/cam0/detections_3d",
            [{"id": "bike-test", "class_name": "bicycle", "score": 0.9, "x": 2.0, "y": 0.2, "z": 0.0}],
            now=2000.0,
        )
        wav_cmd = wav_proc.step(now=2000.0, play_audio=False)
        assert len(wav_cmd) == 1 and wav_cmd[0]["sound_source"] == "wav"
        assert wav_cmd[0]["sound_asset"] == "bicycle_marimba.wav"

        detection_type = "yolo_msgs/msg/DetectionArray"
        discovered = discover_detection_topics(
            [
                ("/yolo/cam0/detections_3d", [detection_type]),
                ("/yolo/cam1/detections_3d", [detection_type]),
                ("/yolo/merged/detections_3d", [detection_type]),
            ],
            {detection_type: object},
            [],
        )
        assert {topic for topic, _ in discovered} == {
            "/yolo/merged/detections_3d",
        }, f"Auto-discovery missed configured camera topics: {discovered}"
        raw_discovered = discover_detection_topics(
            [
                ("/yolo/cam0/detections_3d", [detection_type]),
                ("/yolo/cam1/detections_3d", [detection_type]),
            ],
            {detection_type: object},
            [],
        )
        assert {topic for topic, _ in raw_discovered} == {
            "/yolo/cam0/detections_3d", "/yolo/cam1/detections_3d"
        }, f"Raw camera topic fallback failed: {raw_discovered}"
        assert apply_detection_topic_safety(raw_discovered, False) == []
        assert {topic for topic, _ in apply_detection_topic_safety(
            raw_discovered, False, allow_raw_fallback=True
        )} == {"/yolo/cam0/detections_3d", "/yolo/cam1/detections_3d"}
        image_map = {"cam0": "/left_camera/color/image_raw", "cam1": "/right_camera/color/image_raw"}
        assert resolve_image_key("/yolo/merged/detections_3d", "cam0_person_1", image_map, {}) == image_map["cam0"]
        assert resolve_image_key("/yolo/merged/detections_3d", "cam1_person_1", image_map, {}) == image_map["cam1"]

        proc = DualCameraFusionProcessor()
        t0 = 1000.0
        # ทดสอบ Staggered Queue: รัน 3 ticks (จำลองเฟรมกล้องเข้าต่อเนื่อง) -> ต้องทยอยดังทีละ 1 ตัว ไม่ชนกัน!
        d_left = [
            {"id": "10", "class_name": "person", "score": 0.92, "x": 1.80, "y": 0.10, "z": 0.0},
            {"id": "22", "class_name": "chair", "score": 0.78, "x": -1.20, "y": 1.00, "z": 0.0},
        ]
        d_right = [
            {"id": "3", "class_name": "person", "score": 0.85, "x": 1.85, "y": 0.05, "z": 0.0},
            {"id": "7", "class_name": "bicycle", "score": 0.88, "x": 1.50, "y": -1.20, "z": 0.0},
        ]
        proc.update_detections("/left_yolo/detections_3d", d_left, now=t0)
        proc.update_detections("/right_yolo/detections_3d", d_right, now=t0)
        cmds1 = proc.step(now=t0, play_audio=False, return_all=True)
        live_person = next(c for c in cmds1 if c["class"] == "Person")
        assert live_person["timestamp"] == t0 and isinstance(live_person["visual_cues"], dict)

        proc.update_detections("/left_yolo/detections_3d", d_left, now=t0 + 0.25)
        proc.update_detections("/right_yolo/detections_3d", d_right, now=t0 + 0.25)
        cmds2 = proc.step(now=t0 + 0.25, play_audio=False, return_all=True)

        proc.update_detections("/left_yolo/detections_3d", d_left, now=t0 + 0.50)
        proc.update_detections("/right_yolo/detections_3d", d_right, now=t0 + 0.50)
        cmds3 = proc.step(now=t0 + 0.50, play_audio=False, return_all=True)

        assert len(cmds1) == 3, f"Expected 3 deduplicated objects, got {len(cmds1)}"
        assert sum(1 for c in cmds1 if c["triggered"]) == 1
        assert sum(1 for c in cmds2 if c["triggered"]) == 1
        assert sum(1 for c in cmds3 if c["triggered"]) == 1
        fired_ids = {
            [c["track_id"] for c in cmds1 if c["triggered"]][0],
            [c["track_id"] for c in cmds2 if c["triggered"]][0],
            [c["track_id"] for c in cmds3 if c["triggered"]][0],
        }
        assert len(fired_ids) == 3, f"Expected 3 distinct objects staggered, got {fired_ids}"
        first_triggered = [c for c in cmds1 if c["triggered"]][0]
        assert first_triggered["first_seen_ramp"] == 0.55
        bike = [c for c in cmds1 if c["class"] == "Bicycle"][0]
        obs = [c for c in cmds1 if c["class"].startswith("Obstacle")][0]
        assert bike["azimuth_deg"] > 20.0 and obs["azimuth_deg"] < -90.0
        print("ROS2 BRIDGE SELFTEST OK (Staggered + Anti-startle):", json.dumps(cmds1, indent=2, ensure_ascii=False))
    else:
        run_ros2_node()
