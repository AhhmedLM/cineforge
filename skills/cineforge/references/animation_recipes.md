# CineForge Animation Recipes — Locomotion Cycles, Action Timelines & Native RGBA Prompts

Use this playbook whenever staging **Workflow B** (`pose_timeline.yaml` → `animatic` → `pose-dedup` → Native RGBA `image_gen` → `sprite-align`).

---

## 1. Verified 3D Skeleton Coordinate & Euler Sign Reference

Never guess joint signs! Every angle is `[rx, ry, rz]` in degrees (`Rz @ Ry @ Rx`):
- Character default facing (`rotation_deg: [0, 0, 0]`): **`+Z` forward**, **`+Y` up**, **`+X` character's LEFT**, **`-X` character's RIGHT**.
- Root yaw `rotation_deg: [0, +90, 0]` → character faces **`+X` (runs left-to-right across screen)**.
- Root yaw `rotation_deg: [0, -90, 0]` → character faces **`-X` (runs right-to-left across screen)**.

| Joint Group | Axis | Positive (`+`) Effect | Negative (`-`) Effect | Hard Anatomical Guardrail |
|---|---|---|---|---|
| `l_hip`, `r_hip` | `rx` | Thigh swings **BACKWARD** (`-Z`) | Thigh swings **FORWARD** (`+Z`) | Run forward thigh: `-45°` to `-70°`; back leg: `+25°` to `+50°` |
| `l_knee`, `r_knee` | `rx` | Shin bends **BACKWARD** (natural!) | Hyperextends forward (**BROKEN!**) | **ALWAYS `rx >= 0°`** (`+8°` to `+108°`). NEVER negative! |
| `l_ankle`, `r_ankle` | `rx` | Toes point **DOWN** (push-off) | Toes point **UP** (heel strike) | `-14°` heel strike to `+36°` toe push-off |
| `l_shoulder`, `r_shoulder` | `rx` | Arm swings **BACKWARD** (`-Z`) | Arm swings **FORWARD** (`+Z`) | Counter-phase to same-side leg! |
| `l_shoulder` / `r_shoulder` | `rz` | Left: `+rz` lifts outward; Right: `-rz` lifts outward | Adducts inward | Keep `l_shoulder rz >= +10°`, `r_shoulder rz <= -10°` so arms don't clip torso |
| `l_elbow`, `r_elbow` | `rx` | Hyperextends backward (**BROKEN!**) | Forearm bends **FORWARD** (natural!) | **ALWAYS `rx <= 0°`** (`-12°` to `-110°`). NEVER positive! |
| `pelvis`, `spine_upper`, `chest` | `rx` | Leans **FORWARD** (`+Z`) | Leans **BACKWARD** (`-Z`) | Run forward lean: pelvis `+14°`, spine `+12°`, head `-18°` (keeps eyes level!) |
| `pelvis` / `spine_upper` | `ry` | Left hip forward = pelvis **`-ry`**, chest counters **`+ry`** | Opposite stride mirrors signs | Creates realistic anime/cinematic torso twist! |

---

## 2. Built-in 8-Phase Bipedal Locomotion Cycles (`cycle:`)

Always prefer CineForge's built-in `cycle:` engine for walking, jogging, running, sprinting, and sneaking. It automatically generates all **8 Left+Right stride phases** with foot-locked world speed (`speed_mps == stride_m * cycle_hz`) and zero moonwalking:

| Cycle `kind` | Stride (`1.75m` char) | Default `cycle_hz` | Default Speed | Auto Ground Lock |
|---|---|---|---|---|
| `walk` | `1.36 m` | `0.92 Hz` | `1.25 m/s` | `pin` |
| `jog` | `1.92 m` | `1.28 Hz` | `2.46 m/s` | `clamp` (airborne) |
| `run` | `2.55 m` | `1.50 Hz` | `3.82 m/s` | `clamp` (airborne) |
| `sprint` | `3.15 m` | `1.80 Hz` | `5.67 m/s` | `clamp` (airborne) |
| `sneak` | `1.08 m` | `0.72 Hz` | `0.78 m/s` | `pin` |

### Recipe A: Character Running Left-to-Right Across Concrete Street (`travel: world`)
```yaml
duration: 2.25
fps: 24
fps_sample: 12
camera:
  position: [0.0, 1.30, 6.20]
  target: [0.0, 1.00, 0.0]
  focal_mm: 40.0
  width: 1920
  height: 1080
light_blockout:
  azimuth_deg: 45.0
  elevation_deg: 38.0
  color_kelvin: 4200
  ambient_kelvin: 6800
characters:
  - name: runner
    proportions: heroic
    height_m: 1.78
    position: [-3.2, 0.0, 0.0]
    rotation_deg: [0.0, 90.0, 0.0]
    lock_feet_to_ground: clamp
    cycle:
      kind: run
      speed_mps: 3.6
      travel: world
```
Run `cineforge pose-dedup pose_timeline.yaml --out-dir work/dedup --threshold 0.13 --fps-sample 12` → automatically extracts **>= 8 full L+R unique poses**!

### Recipe B: Side-Scrolling Tracking Shot (`travel: in_place` + Seamless Background Scroll)
When the camera tracks alongside a runner so the runner stays centered horizontally while a seamless looping street scrolls behind them:
```yaml
duration: 3.5
fps: 24
fps_sample: 12
camera:
  position: [0.0, 1.32, 4.60]
  target: [0.0, 1.05, 0.0]
  focal_mm: 50.0
  width: 1920
  height: 1080
light_blockout:
  azimuth_deg: 40.0
  elevation_deg: 42.0
  color_kelvin: 3800
  ambient_kelvin: 6400
characters:
  - name: runner
    proportions: heroic
    height_m: 1.75
    position: [0.0, 0.0, 0.0]
    rotation_deg: [0.0, 90.0, 0.0]
    lock_feet_to_ground: clamp
    cycle:
      kind: sprint
      cycle_hz: 1.65
      travel: in_place
```
**Exact Foot-Locked Background Scroll Speed Formula (Zero Ice-Skating!)**:
```python
stride_m = 3.15            # from table above (scaled by height_m / 1.75)
cycle_hz = 1.65
char_height_px = 520.0     # measured standing character height in pixels
px_per_meter = char_height_px / 1.75
bg_scroll_px_per_sec = stride_m * cycle_hz * px_per_meter
```
**Seamless Background Loop Rule**:
- Roll `bg_clean.png` horizontally by `50%` (`np.roll(bg, w // 2, axis=1)`) and inpaint ONLY the vertical center seam so lighting, shadows, and signage stay 100% directional.
- **NEVER** use `tile + flip(tile)` on buildings, streets, or text!

### Recipe C: Two-Character Chase / Crowd (With `phase_offset` + Acting Override)
Give each runner a different `phase_offset` (`0.0` vs `0.375`) so they never run robotically in lockstep, and override `head` or `r_shoulder` via `keyframes:` for acting (e.g., glancing back while sprinting!):
```yaml
characters:
  - name: hero
    position: [-1.5, 0.0, 0.0]
    rotation_deg: [0.0, 90.0, 0.0]
    cycle: {kind: sprint, speed_mps: 4.8, phase_offset: 0.0}
    keyframes:
      head:
        - {t: 0.0, v: [-20.0, 0.0, 0.0], ease: ease_in_out}
        - {t: 1.1, v: [-18.0, -75.0, 0.0], ease: ease_in_out}  # glances back at pursuer!
        - {t: 2.2, v: [-20.0, 0.0, 0.0]}
  - name: pursuer
    position: [-3.3, 0.0, -0.35]
    rotation_deg: [0.0, 90.0, 0.0]
    cycle: {kind: sprint, speed_mps: 5.0, phase_offset: 0.375}
```

### Recipe D: Multi-Beat Non-Cyclic Action (Run → Leap → Land, or Lunge → Grab Shoulder)
Use explicit `contacts:` + `lock_feet_to_ground: clamp` + `ik:` effectors:
```yaml
characters:
  - name: attacker
    preset: running
    position: [-1.4, 0.0, 0.0]
    rotation_deg: [0.0, 90.0, 0.0]
    lock_feet_to_ground: clamp
    keyframes:
      root_x: [{t: 0.0, v: -1.4, ease: ease_in}, {t: 0.85, v: 0.15, ease: ease_out}, {t: 1.6, v: 0.35}]
      root_y: [{t: 0.0, v: 0.0, ease: ease_out}, {t: 0.45, v: 0.32, ease: ease_in}, {t: 0.85, v: 0.0}]
      l_hip:  [{t: 0.0, v: [-52, 0, 2], ease: ease_in_out}, {t: 0.45, v: [-75, 0, 2], ease: ease_in_out}, {t: 0.85, v: [-34, 0, 2]}]
      l_knee: [{t: 0.0, v: [42, 0, 0], ease: ease_in_out}, {t: 0.45, v: [85, 0, 0], ease: ease_in_out}, {t: 0.85, v: [32, 0, 0]}]
      r_hip:  [{t: 0.0, v: [35, 0, -2], ease: ease_in_out}, {t: 0.45, v: [40, 0, -2], ease: ease_in_out}, {t: 0.85, v: [22, 0, -2]}]
      r_knee: [{t: 0.0, v: [70, 0, 0], ease: ease_in_out}, {t: 0.45, v: [95, 0, 0], ease: ease_in_out}, {t: 0.85, v: [28, 0, 0]}]
      "ik:r_wrist":
        - {t: 0.0, v: [-1.1, 1.15, 0.15], ease: anticipate}
        - {t: 0.85, v: [0.65, 1.40, 0.0], ease: hold}
        - {t: 1.6, v: [0.65, 1.40, 0.0]}
    contacts:
      - {t_start: 0.82, t_end: 1.60, type: hand_to_shoulder, joint: r_hand, target_char: target_hero, target_joint: l_shoulder}
```
Enable `contact_socket_mode: tps_micro_reach` and `depth_composite: true` in `shot.yaml`!

---

## 3. Native RGBA Pose Generation Prompt Standard (Consistent Cel Look)

When generating each `<pose_id>.png` from `work/dedup/prompts.json`:
1. **ALWAYS attach**: (a) Character Design Reference Sheet, (b) `unique_poses/<char>/<pose_id>/mannequin.png`, and (c) `unique_poses/<char>/<pose_id>/openpose.png`.
2. **LOCK THESE PROMPT CLAUSES ON EVERY SINGLE POSE**:
   - `"Match the EXACT body silhouette, limb angles, head tilt, and camera perspective of the attached 3D mannequin and OpenPose skeleton."`
   - `"Preserve 100% identical character face, hair, clothing details, colors, and crisp 2D anime/illustrated linework from the character sheet."`
   - `"Render ONLY the isolated character on a TRUE TRANSPARENT RGBA PNG background — NO solid backdrop, NO painted floor, NO ground cast shadow baked into the sprite, NO green screen."`
   - `"Full head-to-toe shoes clearly visible with zero cropping at bottom or top edges."`
   - Append the exact `light_directive` string from `work/dedup/prompts.json`!
3. **NEVER generate a multi-pose sprite sheet grid if cells bleed into each other** unless you strictly verify each isolated pose PNG in `pose_strip_qa.png`! Generating individual clean Native RGBA PNGs per `pose_id` guarantees full resolution, zero border bleed, and exact mannequin alignment.
