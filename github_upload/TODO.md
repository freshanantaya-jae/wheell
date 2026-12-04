# Suona Spatial Audio: Requirements and Status

Updated: 2026-12-03

## Requirements

- Preserve the existing ROS 2 deployment on NUC29 and NUC31; both use `ROS_DOMAIN_ID=50`.
- Continue using the installed stereo cameras and current YOLO/TF/merge pipeline. Integrate the left camera with the system already installed; keep the right camera running while its YOLO startup delay is investigated.
- Detect people, bicycles, vehicles, and relevant roadside obstacles from the class names published by YOLO.
- Extract person visual cues such as pose, movement, and dominant clothing color; use 3D position for direction and distance.
- Turn object/person attributes into distinguishable synthesized sounds and place them spatially with binaural/HRTF processing.
- Use listener feedback to tune the mapping from real visual cues to sound impression.

## Implemented

- Added/kept detection topic auto-discovery for `DetectionArray`, camera-to-image mapping (`cam0` to left image, `cam1` to right image), stale-image handling, and graceful retries.
- Added semantic mappings for person labels (`person_child`, `person_male`, `person_female`, etc.), bicycle, vehicle subtypes, and common obstacle classes. Generated alerts use category-specific pitch/timbre/pulse patterns and retain the HRTF direction processing.
- Added dominant clothing-color estimation from the person torso image region. The color is also included in audio debug data and can add a synthesized accent tone.
- Connected the configured WAV samples for `Bicycle`, `Vehicle_Car`, and generic `Obstacle` to the bridge audio path before binaural spatial processing. Person cues remain synthesized so live visual feedback training tunes the sound the listener hears. Missing or invalid WAVs fall back to synthesis; `/suona/audio_debug` identifies the selected source and asset.
- Safer startup: `audio_enabled` defaults to false, launcher defaults ROS_DOMAIN_ID to 50 only when unset, and discovery prefers the merged base_link topic to avoid simultaneous raw/merged processing.
- Added `audio_enabled` to `nuc_config.yaml`. When false, the bridge continues publishing `/suona/audio_debug` while suppressing its normal alert playback.
- Bridge debug messages now include timestamp and `visual_cues` so a feedback tool can use actual detections.
- Added `ml_impression_trainer.py --collect-live`. It listens to `/suona/audio_debug`, presents three HRTF sound choices for a live person detection, records the listener's visual-match and comfort ratings, and saves feedback in `impression_dataset.jsonl`.
- Live listener samples receive greater training weight. The trainer writes updated `ml_map_weights.json`; current weights remain the active weights until real feedback is collected and training is run.
- Added NUC feedback workflow instructions in `NUC_SETUP.md`.
- Kept `coding/` and `nuc_deploy/` copies of the bridge, audio pipeline, trainer, and config synchronized.

## Files changed

- `coding/nuc_config.yaml`
- `nuc_deploy/nuc_config.yaml`
- `coding/sounds_config.yaml` and WAV assets in `coding/sounds/`
- `nuc_deploy/sounds_config.yaml` and WAV assets in `nuc_deploy/sounds/`
- `coding/ros2_spatial_audio_bridge.py`
- `nuc_deploy/ros2_spatial_audio_bridge.py`
- `coding/spatial_audio_pipeline.py`
- `nuc_deploy/spatial_audio_pipeline.py`
- `coding/ml_impression_trainer.py`
- `nuc_deploy/ml_impression_trainer.py`
- `coding/NUC_SETUP.md`
- `nuc_deploy/NUC_SETUP.md`

## Verification completed

- `ros2_spatial_audio_bridge.py --selftest` passed in both `coding/` and `nuc_deploy/`.
- `spatial_audio_pipeline.py --selftest` passed in both directories.
- `ml_impression_trainer.py --selftest` passed in both directories.
- Both YAML configs parsed successfully.
- Bridge selftests now load and validate the configured WAVs, decode the bicycle sample, and run it through the stereo spatial processor.
- A temporary six-row training smoke test completed and wrote a valid temporary weights file; it did not overwrite the project's weights or dataset.
- Paired source/config files were hash-checked and match.

## Limits and work remaining

- ROS 2 is not installed in the Windows test environment, so the live subscriber, NUC cameras, audio playback on the wheelchair, and end-to-end ROS timing have not been verified here.
- If the merged topic is absent and raw camera topics are used, verify their coordinates are already `base_link`; the Python bridge does not perform TF transforms.
- These changes are in the local `coding/` and `nuc_deploy/` folders. They have not been copied to the running NUCs.
- A standard YOLO model that emits only `person` cannot identify gender or child/adult. The bridge can map those labels to different sounds once the trained YOLO model publishes them. A suitable labeled dataset/model is still required.
- Clothing color is estimated from pixels in the torso region and can be affected by lighting, occlusion, and camera white balance.
- The Python spatializer uses modeled ILD/ITD, head-shadow filtering, and rear cues; it does not load measured SOFA HRIR data. Validate its directional impression against the existing libmysofa node before treating it as equivalent HRTF output.
- Object/obstacle categories depend on labels emitted by YOLO. Unrecognized labels fall back to the generic obstacle sound.
- No real listener feedback has been collected or used to retrain the deployed weights yet. The live feedback workflow currently tunes the visual-to-audio mapping for person detections; the object-category sound signatures remain explicit mappings.
- The reported 5–10 minute right-camera YOLO delay and left-camera integration still need measurements and validation on the running NUC system.

## Next steps

1. Transfer the updated `nuc_deploy/` code to NUC29. Preserve any site-specific values already in the NUC's `nuc_config.yaml`; verify `audio_enabled` and topic/image mappings after transfer.
2. In an Ubuntu terminal on NUC29, source the installed ROS 2 workspace and set `ROS_DOMAIN_ID=50`. Confirm `/suona/audio_debug` contains person entries with `visual_cues` while the bridge is running.
3. Set `audio_enabled: false`, restart only the bridge, and run `python3 ml_impression_trainer.py --collect-live` from the deployed directory. Collect at least five real listener choices.
4. Run `python3 ml_impression_trainer.py --train`, review validation metrics, set `audio_enabled: true`, and restart the bridge to load the updated weights.
5. Test sound direction and category alerts on the actual headphones/NUC with representative people, bicycles, vehicles, and obstacles. Check left/right camera attribution.
6. If measured SOFA HRIR output is required from the Python bridge, integrate and validate the installed libmysofa/HRIR asset; the current Python filter is an approximation.
7. Measure right YOLO startup time separately from steady-state inference time. Check model load/download, topic first-message time, and per-frame inference timing to isolate the 5–10 minute delay.
8. Train/validate the required custom labels for person age/gender and any missing roadside obstacles; then confirm the published class names map to the intended audio signatures.
