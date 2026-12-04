# Suona Spatial Audio Bridge

Supplemental Python ROS 2 bridge that turns 3D YOLO detections into spatial audio cues. It expects the existing camera, YOLO, detection-message, TF, and merge system to be installed separately.

## Files

- `ros2_spatial_audio_bridge.py`: ROS 2 subscriptions, topic discovery, image selection, detection processing, and debug output.
- `spatial_audio_pipeline.py`: visual-to-audio mapping, synthesis, and binaural spatial processing.
- `nuc_config.yaml`: detection/image topics and runtime audio options.
- `ml_map_weights.json`: initial visual-to-audio mapping weights.
- `sounds_config.yaml` and `sounds/*.wav`: WAV samples used for Bicycle, Vehicle_Car, and generic Obstacle classes. Person alerts remain synthesized so listener feedback training tunes the sound actually used for people.
- `run_on_nuc.sh`: start script for Ubuntu/ROS 2.
- `check_nuc_ready.py`: NUC preflight and audio output check.
- `ml_impression_trainer.py`: optional live feedback collection and offline training.
- `NUC_SETUP.md` and `TODO.md`: deployment instructions, status, limitations, and follow-up work.

## Offline checks

```bash
python3 ros2_spatial_audio_bridge.py --selftest
python3 spatial_audio_pipeline.py --selftest
python3 ml_impression_trainer.py --selftest
```

Selftests do not verify live ROS discovery, NUC camera topics, real-time performance, or the wheelchair audio hardware. The Python spatializer models binaural direction cues; it does not load measured SOFA HRIR data. See `TODO.md` before real deployment.

## New workflow: Python spatial audio bridge (alternative sound output)

Continue using the existing camera, TF/merge, and YOLO launch commands from the project README. After YOLO is publishing detections, run the following bridge steps on NUC29. NUC31 continues to run the left camera as before.

### Prepare the bridge folder on NUC29

Copy the complete `nuc_deploy` folder to `~/suona_audio`, including `sounds/` and `sounds_config.yaml`. The folder must contain `ros2_spatial_audio_bridge.py`, `spatial_audio_pipeline.py`, `nuc_config.yaml`, `ml_map_weights.json`, `run_on_nuc.sh`, and the configured WAV files.

In every terminal that runs ROS 2, source the same ROS distribution/workspace and set the system domain:

```bash
source /opt/ros/humble/setup.bash   # use the ROS distribution installed on the NUC
source ~/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=50
```

### Check topics and the bridge before enabling sound

On NUC29, verify that ROS sees the left/right camera image topics and the actual `DetectionArray` topics. The default image mapping is cam0 → `/left_camera/color/image_raw` and cam1 → `/right_camera/color/image_raw`; change `nuc_config.yaml` if the live topic names differ.

When `/yolo/merged/detections_3d` is available, the bridge prefers that single `base_link` topic instead of subscribing to cam0, cam1, and merged data simultaneously. Raw fallback is disabled by default; the bridge waits and warns if merged is absent. Enable `allow_raw_detection_fallback` only after verifying raw messages are also in `base_link`, because this bridge does not transform frames.

Run the offline checks:

```bash
cd ~/suona_audio
python3 ros2_spatial_audio_bridge.py --selftest
python3 spatial_audio_pipeline.py --selftest
```

`check_nuc_ready.py` plays test sounds. Run it only during a stationary maintenance test with the legacy audio renderer stopped, so the test tones do not overlap normal alerts.

For the first live check, set `audio_enabled: false` in `nuc_config.yaml`, then run:

```bash
./run_on_nuc.sh
```

In another ROS terminal, inspect the bridge output:

```bash
ros2 topic echo /suona/audio_debug
```

Confirm that detections and `visual_cues` appear and that `sound_source`/`sound_asset` show the expected sound selection. Before enabling playback, stop the legacy audio renderer, then set `audio_enabled: true` and restart the bridge.

### Avoid duplicate audio

The Python bridge is an alternative to the legacy audio output commands in the sections above. Do not run it at the same time as `yolo_3d_mp3_hrtf_node` or `point_sound_hrtf_node`, or alerts may play twice. Keep camera, YOLO, TF, and merge nodes running. Check `ros2 node list` to make sure only the selected audio renderer is active.

The existing `sudo apt install libmysofa-dev` setup remains relevant to the original C++/libmysofa audio node. The Python bridge uses its own modeled binaural direction filters and does not load measured SOFA HRIR data; test directional perception on the actual headphones before relying on it.

