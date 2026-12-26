---
name: cineforge
description: Headless AI-native cinema engine (v7.0) for staging 3D character poses for image generation, extracting Master-Split layers, animating hierarchical 2D/2.5D rigged scenes with true 3D lighting and filmic grading, and mastering 1080p@24fps cinema MP4s.
---

# CineForge v7.0 — AI Agent Production Skill

Use **CineForge** whenever producing animated 2D/2.5D cinematic shots or films from still images without AI video generation. CineForge has no GUI — it is controlled exclusively via YAML/JSON manifests, the `cineforge` CLI, or the Python SDK.

## Locked Technical Standards

- **Video**: `1920x1080 @ 24 fps`, `H.264` (`libx264 -preset medium -crf 15 -pix_fmt yuv420p -movflags +faststart`).
- **Audio**: `AAC 192k` mastered to `-16 LUFS` (`loudnorm=I=-16:TP=-1.5:LRA=11`), organic ambience only (zero synthetic sine beeps or creaks).
- **Art integrity**: Never warp characters inside a merged background plate; always split `bg_clean` and `char_rgba`. Never draw procedural `cv2.circle` particles or `cv2.ellipse` mouths/eyes. Keep linework crisp at 1080p (Depth of Field stays disabled unless explicitly requested).

---

## End-to-End Agent Workflow (Per Shot)

### Step 1 — Stage the 3D Pose Reference (`cineforge pose`)

Before generating the Master Scene image, stage 1+ articulated 3D characters using `cineforge pose` to control exact camera angle, anatomy, and action pose:

```yaml
# pose.yaml
camera:
  preset: medium          # or custom position/target/focal_mm
  width: 1920
  height: 1080
characters:
  - name: hero
    preset: talking_expressive   # run `cineforge presets` to list all presets
    proportions: heroic          # adult | heroic | child | tall_slim | bulky | stylized
    position: [0.0, 0.0, 0.0]
    rotation_deg: [0.0, -12.0, 0.0]
    joint_rotations:
      head: [-4, 10, 2]
    ik_targets:
      r_wrist:
        target: [-0.35, 1.32, 0.45]
outputs: [mannequin, openpose, depth, normal, silhouette, rig_json]
```

Run:
```bash
cineforge pose pose.yaml --out-dir work/pose/
```

Outputs generated in `work/pose/`:
- `mannequin.png` — Articulated 3D clay doll with studio lighting & ground grid (ideal reference for modern multimodal `image_gen` models).
- `openpose.png` — Color-coded OpenPose stick figure (ideal for ControlNet / pose conditioning).
- `depth.png` & `normal.png` — Exact 3D camera-space Depth and Normal maps (feed into both `image_gen` AND CineForge's 3D Lighting engine!).
- `silhouette.png` — Crisp silhouette + perspective ground grid + eye-level horizon line.
- `rig.json` — **Auto-Rig Bridge**: exact 2D pixel pivots, limb polygons, facial boxes, and ground shadow ellipse already projected to match the 1920x1080 frame!

### Step 2 — Generate Master Scene & Master-Split Layers (`image_gen`)

1. **Master Scene (`master.png`)**: Pass the project's locked character reference sheet **plus** `work/pose/mannequin.png` (and/or `openpose.png`) as image references. Prompt for a 16:9 hand-drawn/painterly shot matching the exact mannequin pose, grounded feet, resting closed mouth, and clean arm silhouettes.
2. **Parallel Master-Split Extraction** (pass `[master.png]`):
   - `bg_clean.png` — Remove character(s) cleanly, reconstructing identical background.
   - `char_rgba.png` — Isolate ONLY the character on transparent alpha in identical 16:9 coordinates.
   - `mouth_half.png`, `mouth_round.png`, `mouth_open.png` (optional `mouth_wide.png`) — Edit ONLY the mouth/lower jaw.
   - `eyes_closed.png` — Edit ONLY the eyes closed mid-blink.

### Step 3 — Configure & Render with 3D Lighting + Custom Cinema Library (`cineforge render`)

Point `rig:` directly to `work/pose/rig.json` (or refine coordinates if `image_gen` shifted slightly), attach `pose_depth_map` and `pose_normal_map`, configure 3D lights in Kelvin, choose a filmic color preset or `.cube` LUT, and render with `--qa`:

```bash
cineforge render shot.yaml --out out/shot_01.mp4 --qa
```

Key v7.0 capabilities available in `shot.yaml`:
- **Multi-character & Props**: Add multiple entries to `characters:` and foreground/midground `props:` with distinct `z_depth` values (`1.0` = background, `0.5` = character, `0.25` = foreground prop) for automatic 3D camera parallax.
- **3D Lighting (`lights:`)**: `ambient`, `directional`, `point` (with `flicker_amp` / `flicker_hz` for firelight/lanterns), `spot`, and linework-preserving `rim` lights in Kelvin (`1900K` candle → `3200K` tungsten → `5600K` daylight → `8500K` moonlight), plus `cast_shadow: true` and `volumetric: 0.25`.
- **Custom Cinema Grade (`color_grade:`)**: `tone_mapper: aces | agx`, `preset: desert_warm | noir_teal_orange | moonlit_blue | painterly_neutral`, `.cube` 3D `lut_path`, `halation_strength`, `grain_strength`.
- **Motion & Mesh (`motion:` & `mesh_deform:`)**: Keyframe tracks (`keyframes:`), cubic Bézier easing, segmented upper-arm/forearm bending with joint-cap healing, secondary cape spring lag, and optional isolated-RGBA MLS mesh sway (`mesh_deform: {enabled: true, sway_px: 4.0}`).

### Step 4 — Visual QA Verification Loop

Inspect `out/shot_01_qa/contact_sheet.png` visually and read `out/shot_01_qa/qa_report.json`:
- Verify `status == "pass"` (zero black frames, healthy ECC alignment correlation, crisp 1080p yuv420p, audio present).
- Verify zero floating feet, zero arm seam gaps, balanced 3D rim/key lighting, and crisp linework.

### Step 5 — Multi-Shot Film Assembly (`cineforge assemble`)

Combine rendered shots or manifests with hard cuts or crossfades, continuous ambience beds, and `-16 LUFS` mastering:

```bash
cineforge assemble sequence.yaml --out out/final_film.mp4
```

## Discovering Presets

Always check available presets programmatically:
```bash
cineforge presets
```
