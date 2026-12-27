---
name: cineforge
description: Headless AI-native cinema engine (v8.0) for staging 3D poses & timelines, rig-driven pose deduplication (pose_map.json), Native RGBA sprite alignment, HingedPlane 3D lighting, Contact Sockets, cross-angle color_lock, and mastering 1080p@24fps cinema MP4s.
---

# CineForge v8.0 — AI Agent Production Skill

Use **CineForge** whenever producing animated 2D/2.5D cinematic shots or multi-angle films from still images without AI video generation. CineForge has no GUI — control it exclusively via YAML/JSON manifests, the `cineforge` CLI, or the Python SDK.

---

## Locked Technical Standards

- **Video**: `1920x1080 @ 24 fps`, `H.264` (`libx264 -preset medium -crf 15 -pix_fmt yuv420p -movflags +faststart`).
- **Audio**: `AAC 192k` mastered to `-16 LUFS` via **2-pass linear `loudnorm`** (preserves dramatic hits/slams without single-pass pumping). Use organic ambience + real Foley samples (`foley_events:`), never synthetic sine beeps or creaks. Every PCM buffer is strictly guarded against `NaN`/`Inf`.
- **Native RGBA Transparency ONLY (NO Chroma Key)**: Always request **true transparent RGBA PNG** directly from multimodal `image_gen` (e.g. Nano Banana 3) for every character, pose, and prop. **NEVER** use green-screen `#00FF00` chroma backgrounds, chroma-key, or despill steps.
- **Art Integrity**: Never warp characters inside a merged background plate; always split `bg_clean` and transparent `char_rgba` / `pose_map` PNGs. Never draw procedural `cv2.circle` particles or `cv2.ellipse` mouths/eyes. Keep 1080p linework crisp (DoF stays disabled unless explicitly requested).

---

## Motion & Curves API (`cineforge.cinema.motion`)

**Mandatory Agent Rule:** Always use `cineforge.cinema.motion` (`KeyframeTrack`, `VectorKeyframeTrack`, `SpringDamper`, `cubic_bezier`, `ease_value`) for ANY timing transition, acceleration, or bounce. **NEVER** write ad-hoc math formulas like `u ** p` or manual quadratic curves.

```python
from cineforge.cinema.motion import KeyframeTrack, SpringDamper, VectorKeyframeTrack, cubic_bezier, ease_value

# IMPORTANT: `ease` on keyframe i controls the OUTGOING segment [t_i -> t_{i+1}]!
# Putting `ease` on the final keyframe has no effect.
track = KeyframeTrack([
    {"t": 0.00, "v": 0.0, "ease": "cinematic_push"},
    {"t": 1.60, "v": 0.72, "ease": [0.42, 0.0, 1.0, 1.0]},  # Custom 4-float cubic-bezier [p1x, p1y, p2x, p2y]
    {"t": 2.14, "v": 1.0},
])
p = track.evaluate(t)
vel_per_sec = track.velocity(t, dt=1.0 / 24.0)
```

- **10 Built-in Easing Presets** (`ease_value` / YAML `ease:`):
  `linear`, `smoothstep`, `smootherstep`, `ease_in`, `ease_out`, `ease_in_out`, `cinematic_push`, `anticipate`, `overshoot`, `hold` (instant step).
- **Custom Bézier in YAML/Python**: Pass a 4-float array `ease: [p1x, p1y, p2x, p2y]` (`p1x, p2x` MUST lie in `[0, 1]`; `p1y, p2y` may exceed `[0, 1]` for overshoot/anticipation).
- **Universal Keyframe Tracks in `shot.yaml`**: `keyframes:` works across `camera_motion`, `characters[].motion`, `props[]` (`x`, `y`, `opacity`, `scale`, `rotation_deg`, `z_depth`, `hinged.progress`/`angle_deg`), `lights[]` (`intensity`, `color_kelvin`, `radius`, `volumetric`, `shadow_opacity`, `position`/`pos_x/y/z`, `direction`/`dir_x/y/z`, `target`), `lens` (`vignette_strength`, `focus_depth`, `dof_aperture`, `handheld_amp_px`), and `color_grade` (`exposure`, `contrast`, `saturation`, `halation_strength`).

---

## Complete Python SDK Example (Post-FX, Audio & QA)

Verify exact parameter names — notably `frame_index` (NOT `frame_idx`):

```python
import numpy as np
from cineforge import (
    CinemaColorPipeline,
    ColorGradeConfig,
    LensConfig,
    apply_lens_effects,
    handheld_offset,
    inspect_video,
    mux_video_and_audio,
    write_wav_pcm16,
)

color_pipe = CinemaColorPipeline(ColorGradeConfig(preset="desert_warm", halation_strength=0.14, grain_strength=0.018))
lens = LensConfig(vignette_strength=0.14, handheld_amp_px=2.0)

for i in range(total_frames):
    t = i / 24.0
    dx, dy, roll_deg = handheld_offset(t, amp_px=lens.handheld_amp_px, freq_hz=lens.handheld_freq_hz, seed=lens.handheld_seed)
    bgr = color_pipe.process(bgr, frame_index=i, t=t)   # NOTE: `frame_index`, never `frame_idx`
    bgr = apply_lens_effects(bgr, lens, depth_map=None)

write_wav_pcm16("work/mix.wav", audio_float32, sr=44100)  # Raises ValidationError on any NaN/Inf
mux_video_and_audio("work/video_only.mp4", "work/mix.wav", "out/shot.mp4", target_lufs=-16.0, aac_bitrate="192k")
report = inspect_video("out/shot.mp4", out_dir="out/shot_qa", num_frames=12)
```

---

## End-to-End Agent Workflow

### Workflow A — Static / Rigged Dialogue & Atmospheric Shots (`rig2d` + `HingedPlane`)

1. **Stage 3D Pose + Light Direction Blockout (`cineforge pose`)**:
   Define a scene-wide world-space `light_blockout:` (`azimuth_deg`, `elevation_deg`, `color_kelvin`, `ambient_kelvin`) so camera-space light vectors, rim-light side, ground shadows, and Nano Banana 3 prompt directives stay 100% consistent across every camera angle:
   ```bash
   cineforge pose pose.yaml --out-dir work/pose/
   ```
   Read `work/pose/rig.json` → `light_blockout.prompt_directive` and `light_blockout.shot_lights`.

2. **Generate Master Scene & Native RGBA Layers (`image_gen`)**:
   - Generate `master.png` using character sheet + `mannequin.png` + `light_blockout.prompt_directive`.
   - Extract in parallel: `bg_clean.png`, `char_rgba.png` (**true transparent RGBA PNG**), `mouth_half.png`, `mouth_round.png`, `mouth_open.png`, `eyes_closed.png`.

3. **Architectural Props (`HingedPlane`) & Unified Light Sweep (`light_sweep_anchor`)**:
   - Use `props[].hinged:` (`mode: quad_morph | hinge_3d`, `start_quad`, `end_quad`, `edge_thickness_px`, `edge_texture`, `keyframes.progress` or `keyframes.angle_deg`) for doors/windows/gates — automatically updates 3D surface normals & depth as the door swings!
   - Link the hallway/window light directly via `sweep_anchor: "<door_prop>.far_edge"` + `sweep_side: left|right` so floor light and volumetric shafts move with ONE continuous `KeyframeTrack` mask (never split lighting into two separate masks mid-swing!).
   - Enable velocity-driven `motion_blur: {enabled: true, shutter_angle: 180, min_speed_px: 6.0}` on fast-moving props/characters so the final 1–2 slam frames get clean premultiplied directional blur without softening static linework.

4. **Foley Event Tracks & Dynamics (`audio:`)**:
   ```yaml
   audio:
     ambience_kind: hearth_interior
     ambience_gain: 0.75
     loudnorm_mode: two_pass        # Preserves punch of short 3s slams!
     foley_events:
       - at: 2.14
         sample: assets/door_thud.wav
         gain_db: -3.0
         pan: 0.25
     soft_knee_compressor:
       enabled: true
       threshold_db: -10.0
       ratio: 2.2
       knee_db: 6.0
   ```

---

### Workflow B — Rig-Driven Action & Multi-Pose Shots (`pose-dedup` → `animatic` → `sprite-align`)

For running, lunging, grabbing, or multi-beat action where a single 2D puppet isn't enough:

1. **Animate 3D Skeleton Timeline First (`pose_timeline.yaml`)**:
   - Set `duration: 2.67`, `fps: 24`, `fps_sample: 12` (On Twos!), `light_blockout:`, `lock_feet_to_ground: clamp` (prevents sinking below floor while allowing airborne jumps!), character `keyframes:` (joints via gimbal-safe SLERP, `position`/`root_x`, `rotation_deg`, `ik:<effector>`), and physical `contacts:` (e.g. `hand_to_shoulder`).
   - **Verify timing BEFORE generating art** with a 2-second 3D blockout animatic:
     ```bash
     cineforge animatic pose_timeline.yaml --out work/animatic.mp4 --audio-manifest shot.yaml
     ```
2. **Run Rig-Driven Pose Deduplication (`cineforge pose-dedup`)**:
   ```bash
   cineforge pose-dedup pose_timeline.yaml --out-dir work/dedup --threshold 0.14 --fps-sample 12
   ```
   - Automatically locks **Contact Frames (Contact Lock)** and **Key Motion Extremes** while collapsing near-identical frames (`pose_distance < threshold`, accounting for normalized 3D pose + camera viewing angle!).
   - Produces `unique_poses/` (mannequin + openpose + depth + normal + silhouette ONLY for unique poses), `prompts.json` (ready-to-send Native RGBA + locked lighting directives), and `pose_map.json`.
3. **Generate Unique Poses as Native RGBA PNGs & Align (`cineforge sprite-align`)**:
   ```bash
   cineforge sprite-align work/dedup/pose_map.json --generated-dir work/gen_rgba --out-dir work/aligned
   ```
   - Cleans Native RGBA alpha (removes stray specks & cell-border bleed while preserving interior accessories).
   - Applies a **single Uniform Scale Factor** (`scale = ref_h / max_raw_h`) per character so tucked/passing poses never inflate relative to stretched poses.
   - Locks horizontal anchor to **`head_cx`** (from `pose3d` or top 22% silhouette, never full-body `mean(xs)`).
   - Renders **`work/aligned/pose_strip_qa.png`** (all unique poses side-by-side on unified `ground_y` + `head_cx` guides) — inspect visually before rendering!
4. **Render with `pose_map` + `contact_socket` + Projected Silhouette Shadows**:
   - Point `characters[].pose_map: work/aligned/pose_map_aligned.json` and choose `contact_socket_mode: x_only | tps_micro_reach | rigid_2d` (use `x_only` or `tps_micro_reach` to keep grounded feet locked on `ground_y` while snapping hand-to-shoulder contact!).
   - Use `depth_composite: true` in `shot.yaml` when characters physically interlock limbs in depth.

---

### Side-Scrolling & Ground-Locking Rules (Mandatory for 2D/2.5D Tracking Shots)

1. **Flat 90° Master Reference First**: Establish and approve a completely flat 90° side-elevation master plate before slicing layers or scrolling backgrounds.
2. **Pixel-Measured Ground Lines**: Measure exact `ground_y` and target character height `H` in pixels directly from the approved plate for each depth lane (never guess mentally).
3. **Seamless Background Looping WITHOUT Lighting Flips**:
   - For **lit streets, buildings, or text/signage**: generate a true seamless horizontal loop via **50% horizontal roll + seamless seam inpainting** so directional light, shadows, and text stay consistent.
   - **NEVER** use `tile + flip(tile)` on directional-lit architecture or text (mirroring flips shadow directions and violates `light_blockout`); reserve `tile + flip(tile)` strictly for symmetric far-sky/clouds.
4. **Clean Anime Cadence (On Twos — 12fps)**: Use 4 distinct poses (`Contact -> Passing -> Push-off -> Airborne`) held 2 frames each at 24fps, with height-proportional vertical `bob_y` (`+1.5% H` passing dip, `-1.5% H` push-off, `-3.3% H` airborne) driven via `SpringDamper`.

---

## Preflight Validation, Render, QA & Multi-Angle Assembly

```bash
# 1. Discover all presets & schemas programmatically (zero guesswork!)
cineforge presets
cineforge schema shot

# 2. Preflight validate manifest keys, curves, Native RGBA transparency & file paths
cineforge validate shot.yaml

# 3. Fast draft preview (<=960px, 12fps) then final 1080p@24fps render with full Visual & Audio QA
cineforge render shot.yaml --out out/shot_preview.mp4 --preview
cineforge render shot.yaml --out out/shot_01.mp4 --validate --qa

# 4. Assemble multi-angle sequence with locked shot_grade / color_lock & single 2-pass -16 LUFS master
cineforge assemble sequence.yaml --out out/final_film.mp4
cineforge qa out/final_film.mp4 --out-dir out/final_qa --cuts 2.67 5.40
```

- **Cross-Angle `color_lock` (`shot_grade` in `sequence.yaml`)**: Define `color_lock:` (or alias `shot_grade:`) once in `sequence.yaml` with `color_match_strength: 0.6` to automatically align raw angle plates in CIE-Lab and apply one unified filmic grade + single `-16 LUFS` master across every cut without double-grading or double-compression.
- **Inspect `qa_report.json` & `contact_sheet.png`**: Verify `status == "pass"`, zero black frames, healthy ECC correlation, clean `audio_metrics` (no clipping/NaN/unintended silence), `light_direction_check.consistent == true`, and smooth `cut_continuity` across cuts.
