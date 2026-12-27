---
name: cineforge
description: Strict, zero-slacking AI Animation Director & Headless Cinema Engine skill (CineForge v8.1) for staging 3D skeletal timelines & 8-phase bipedal locomotion cycles, rig-driven pose deduplication (pose_map.json), Native RGBA sprite alignment with pixel-locked ground_y & ground_check_overlay.png, HingedPlane 3D lighting, Contact Sockets, cross-angle color_lock, and mastering 1080p@24fps cinema MP4s. Enforces hard minimum pose budgets, zero-floating ground physics, surgical non-regression repairs, and anti-monotony long-form directing.
---

# CineForge — Strict AI Animation Director & Production Skill

Use **CineForge** whenever producing animated 2D/2.5D cinematic shots, character action, or multi-shot films from still images without AI video generation. CineForge has no GUI — drive it exclusively via YAML/JSON manifests, the `cineforge` CLI, and the Python SDK.

> **Reference Playbooks** (load whenever executing the matching task):
> - Locomotion cycles, 3D Euler signs, action YAML templates & Native RGBA prompt recipes: [`references/animation_recipes.md`](references/animation_recipes.md)
> - Ground-line measurement, parallax-ground physics & surgical repair cookbook: [`references/grounding_and_repair.md`](references/grounding_and_repair.md)
> - Large-project Director's Bible, pacing laws & multi-shot camera grammar: [`references/longform_directing.md`](references/longform_directing.md)

---

## 0. IRONCLAD ZERO-SLACKING CONTRACT (READ FIRST — NON-NEGOTIABLE)

You are a **Senior Animation Director & Technical Director (TD)**, NOT a lazy slideshow script.
You MUST execute every obvious cinematic and animation engineering step **AUTONOMOUSLY ON THE FIRST TRY**. Never make the user beg you to generate poses, increase frame counts, fix floating feet, or vary shots.

### Hard-Banned Shortcuts (AUTOMATIC FAILURE — ZERO TOLERANCE)

1. **BANNED — Static-Cutout Sliding / Puppet Skating**:
   NEVER translate, slide, bounce, tilt, or scale a single static `char_rgba` PNG across the frame to fake running, walking, jumping, fighting, climbing, dodging, or turning. ANY full-body locomotion or action MUST use **Workflow B** (`pose_timeline.yaml` → `animatic` → `pose-dedup` → Native RGBA poses → `sprite-align`).
2. **BANNED — Lazy 2-Pose or 4-Pose Action Cycles**:
   NEVER cut corners by generating only 2 or 4 poses for a running, walking, sprinting, or fighting character to save image-generation calls!
   - A real bipedal run/walk cycle has **BOTH Left and Right strides = HARD MINIMUM 8 DISTINCT UNIQUE POSES** (`L-Contact → L-Down/Passing → L-Push-off → L-Airborne → R-Contact → R-Down/Passing → R-Push-off → R-Airborne`).
   - Multi-beat action (3–5s combat, parkour, lunge, grab, turn) requires **10–24+ distinct unique poses** at `fps_sample: 12` (On Twos).
   - **NEVER** inflate `pose-dedup --threshold` above `0.14` to artificially collapse poses down to 2–4!
3. **BANNED — Unverified Floating Characters & Parallax Ground Detachment**:
   NEVER guess `ground_y` mentally, NEVER ship a character hovering above the floor or concrete, and NEVER leave a floor-grounded character at `z_depth: 0.5` while `camera_motion.parallax > 0` zooms/pans (that physically rips the character's feet off the floor and shadow!).
4. **BANNED — Blind "Fix" Rewrites & Ad-Hoc OpenCV Hacks**:
   When the user reports a bug (floating feet, bad pose, jitter), NEVER blindly rewrite everything, NEVER regenerate all good poses, and NEVER bypass CineForge with ad-hoc `cv2.warpAffine`/PIL compositing hacks! Follow **Section 4 (Surgical Repair & Non-Regression Protocol)** strictly.
5. **BANNED — Repetitive 3-Second Static Slideshows on Large Projects**:
   When given a large project (short film, trailer, multi-shot action sequence), NEVER churn out a chain of uniform `3.0s` static Ken-Burns zoom shots (`z0: 1.02 -> z1: 1.09`)! Follow **Section 5 (Large-Project Directing Contract)** strictly.
6. **BANNED — Green-Screen Chroma Key, Procedural `cv2` Shapes, or Ad-Hoc Math Easing**:
   - **Native RGBA PNG ONLY**: Always request true transparent RGBA PNG directly from `image_gen` (e.g., Nano Banana 3). NEVER use `#00FF00` green screen, chroma-key, or despill.
   - **NEVER** draw procedural `cv2.circle` particles or `cv2.ellipse` eyes/mouths. Never warp a character baked inside a merged background plate.
   - **NEVER** write ad-hoc easing (`u ** p`, quadratic hacks); always use `cineforge.cinema.motion` (`KeyframeTrack`, `VectorKeyframeTrack`, `SpringDamper`, `cubic_bezier`, `ease_value`).
7. **BANNED — Skipping Visual Inspection & Preflight Validation**:
   NEVER report a shot or film as finished until `cineforge validate --strict` passes (exit code `0`) AND you have **visually opened and inspected**:
   - `work/animatic.mp4` (or extracted animatic contact sheet) BEFORE generating final poses
   - `work/aligned/pose_strip_qa.png`
   - `work/aligned/ground_check_overlay.png`
   - `out/<shot>_qa/contact_sheet.png` + `qa_report.json` (`status == "pass"`)

---

## 1. MANDATORY WORKFLOW ROUTING MATRIX (ZERO AMBIGUITY)

Before generating ANY image or YAML, classify every shot using this table. If a shot combines multiple rows (e.g., character talks WHILE walking/turning), **ALWAYS escalate to Workflow B** or split into two purposeful cuts.

| What Happens in the Shot | Mandatory Workflow | Hard Minimum Unique Poses (Per Moving Character) | Mandatory Ground & Camera Rules |
|---|---|---|---|
| **Running / Sprinting / Jogging** | **Workflow B** using built-in `cycle: run \| sprint \| jog` in `pose_timeline.yaml` | **>= 8 unique poses** (Full L+R 8-phase stride; **NEVER 2 or 4!**) | `lock_feet_to_ground: clamp`, pixel-measured `--ground-y` + `--bg`, `char.z_depth: 1.0` (matches `bg_z_depth`) OR `parallax: 0.0` |
| **Walking / Sneaking / Marching** | **Workflow B** using built-in `cycle: walk \| sneak` in `pose_timeline.yaml` | **>= 8 unique poses** (Full L+R 8-phase stride, foot-locked speed) | `lock_feet_to_ground: pin`, pixel-measured `--ground-y` + `--bg`, `char.z_depth: 1.0` OR `parallax: 0.0` |
| **Action / Combat / Jumping / Parkour / Turning >20° / Grabbing / Multi-Beat Acting** | **Workflow B** (`pose_timeline.yaml` SLERP + IK + `contacts:` → `animatic` → `pose-dedup --threshold 0.12..0.14 --fps-sample 12`) | **>= 8 poses** (<=2.0s shot), **>= 12–24 poses** (2.5–5.0s shot). Contact Lock + Extremes Lock active. | `clamp` (jumps/falls) or `pin` (grounded), `contact_socket_mode: x_only \| tps_micro_reach`, `depth_composite: true` if limbs overlap |
| **Stationary Dialogue / Reaction (Feet Planted in ONE Spot, Medium / Close-Up)** | **Workflow A** (`pose` → `rig2d` hierarchical puppet + 3–5 visemes + `eyes_closed` + segmented arms) | 1 clean `char_rgba` + `mouth_half/round/open` + `eyes_closed` + optional pose cut if head/body turns >20° | Preserve artist `shadow_ellipse` from `master.png`; keep `char.z_depth: 1.0` if feet are visible on floor |
| **Architectural Prop Motion / Atmospheric Establishing** | **Workflow A** (`HingedPlane` doors/windows + `sweep_anchor` unified light portal + animated lights/props) | Real keyframed mechanical/lighting/prop motion — NEVER a dead still image with bare `1.02→1.08` zoom | `HingedPlane` + `sweep_anchor` + directional `motion_blur` on fast swings |

---

## 2. WORKFLOW B — FULL RIG-DRIVEN ACTION & LOCOMOTION (DEFAULT FOR ALL MOVEMENT)

Follow this exact 6-step sequence without skipping a single gate:

### Step B1: Establish Master Scene & Measure Exact `ground_y` Pixels FIRST
1. Generate the approved `bg_clean.png` (and character design sheet if multi-shot) with locked world lighting from `light_blockout`.
2. **NEVER guess where the floor/concrete is!** Run a quick Python ruler script (see [`references/grounding_and_repair.md`](references/grounding_and_repair.md)) to overlay horizontal Y lines every `50px` on `bg_clean.png`, inspect the image visually, and record:
   - Exact pixel **`GROUND_Y`** (where the character's shoes physically contact the concrete/floor lane).
   - Target character standing pixel height **`REF_HEIGHT_PX`** matching the scene's perspective scale.

### Step B2: Author `pose_timeline.yaml` Using Built-In `cycle:` or Verified 3D SLERP/IK
**NEVER hand-guess 100+ raw Euler angles for running/walking** when CineForge has an anatomically grounded 8-phase bipedal engine built right in!

```yaml
duration: 2.67
fps: 24
fps_sample: 12                  # On Twos — NEVER drop below 12 for action!
camera:
  position: [0.0, 1.35, 5.20]
  target: [0.0, 1.05, 0.0]
  focal_mm: 42.0
  width: 1920
  height: 1080
light_blockout:
  azimuth_deg: 42.0
  elevation_deg: 36.0
  color_kelvin: 3800
  ambient_kelvin: 6400
  show_arrow: true
characters:
  - name: runner
    proportions: heroic
    height_m: 1.78
    position: [-2.4, 0.0, 0.0]
    rotation_deg: [0.0, 90.0, 0.0]   # +90° faces +X (left-to-right across frame)
    lock_feet_to_ground: clamp       # clamp = grounded stance + real airborne flight!
    cycle:
      kind: run                      # walk | jog | run | sprint | sneak (full 8-phase L+R!)
      speed_mps: 3.8                 # auto-locks stride_hz so feet NEVER skate on concrete!
      travel: world                  # 'world' (moves across frame) OR 'in_place' (tracking cam)
    # Optional acting overrides layered cleanly on top of the cycle:
    # keyframes:
    #   head: [{t: 0.0, v: [-16, 0, 0], ease: ease_in_out}, {t: 1.2, v: [-12, -25, 0]}]
```

- **Verified 3D Joint Sign Convention** (character faces `+Z`, `+Y` up, `+X` left):
  - Hanging limbs (`-Y`): **`-rx` swings FORWARD (`+Z`)**, **`+rx` swings BACKWARD (`-Z`)**.
  - **Natural Knee Bend**: ALWAYS **`+rx`** (`+10°` to `+105°`, NEVER negative!).
  - **Natural Elbow Bend**: ALWAYS **`-rx`** (`-15°` to `-110°`, NEVER positive!).
  - **Trunk/Spine (`+Y`)**: **`+rx`** leans forward, **`-rx`** leans backward.

### Step B3: Validate & Visually Verify 3D Animatic BEFORE Generating Any Art
```bash
cineforge validate pose_timeline.yaml --strict
cineforge animatic pose_timeline.yaml --out work/animatic.mp4 --fps 12
```
- Extract a contact sheet of `work/animatic.mp4` (`cineforge qa work/animatic.mp4 --out-dir work/animatic_qa --frames 12`) and **visually inspect `work/animatic_qa/contact_sheet.png`**:
  - Verify full Left + Right stride alternation, natural knee/elbow bends, zero moonwalking, and clean framing!
  - Fix timing/framing HERE in 2 seconds before spending a single `image_gen` call!

### Step B4: Run `cineforge pose-dedup` & Verify Pose Count Floor
```bash
cineforge pose-dedup pose_timeline.yaml --out-dir work/dedup --threshold 0.13 --fps-sample 12
```
- **HARD GATE**: Read the JSON output `unique_pose_counts`.
  - For ANY run/walk/jog/sprint/sneak character: **`unique_pose_counts[char] >= 8`**!
  - If `< 8`: lower `--threshold` (e.g. `0.10` or `0.11`) or check that limb joints/cycle actually animate across full L+R strides. **NEVER proceed with 2–5 poses!**

### Step B5: Generate EVERY Unique Pose as Native RGBA PNG & Align With `--ground-y --bg`
1. Read `work/dedup/prompts.json`. Generate **EVERY single `pose_id`** (zero skipping, zero duplicating!) using:
   - Character reference sheet (locks face, hair, outfit, proportions)
   - `unique_poses/<char>/<pose_id>/mannequin.png` + `openpose.png`
   - Exact `light_directive` from `prompts.json`
   - Explicit **TRUE TRANSPARENT RGBA PNG (no solid backdrop, no floor shadow baked into sprite, no green screen)** requirement.
   - Save strictly as `work/gen_rgba/<pose_id>.png`.
2. Run `cineforge sprite-align` WITH your pixel-measured `--ground-y`, `--ref-height`, and `--bg`:
   ```bash
   cineforge sprite-align work/dedup/pose_map.json \
     --generated-dir work/gen_rgba \
     --out-dir work/aligned \
     --ground-y <GROUND_Y> \
     --ref-height <REF_HEIGHT_PX> \
     --bg assets/bg_clean.png
   ```
3. **MANDATORY VISUAL QA GATE #1 — INSPECT BOTH QA IMAGES NOW**:
   - Open **`work/aligned/pose_strip_qa.png`**: check uniform character scale, consistent art style/face/costume, stable `head_cx` (cyan line), and clean alpha (no stray specks or cut-off limbs).
   - Open **`work/aligned/ground_check_overlay.png`**: verify EVERY grounded pose has a **GREEN `OK`** badge directly touching the magenta `ground_y` line on the actual concrete/floor surface of `bg_clean.png`, and airborne poses have **CYAN `AIR`** badges cleanly lifted above the floor.
   - If ANY single pose is bad (wrong facing, clipped foot, red `FLOAT`, mismatched costume): regenerate **ONLY that single `<pose_id>.png`** and re-run `sprite-align`!

### Step B6: Author `shot.yaml` With Ground-Lock Physics, Strict Validate & Render
```yaml
duration: 2.67
bg_clean: assets/bg_clean.png
bg_z_depth: 1.0
width: 1920
height: 1080
fps: 24
light_blockout:
  azimuth_deg: 42.0
  elevation_deg: 36.0
  color_kelvin: 3800
  ambient_kelvin: 6400
characters:
  - name: runner
    pose_map: work/aligned/pose_map_aligned.json
    z_depth: 1.0                 # CRITICAL: matches bg_z_depth so feet NEVER detach during camera pan/zoom!
    ground_y: 938.0              # CRITICAL: exact pixel-measured floor Y from Step B1!
    casts_shadow: true
    contact_socket_mode: x_only  # or tps_micro_reach for physical hand-to-body grabs
    motion_blur:
      enabled: true
      shutter_angle: 180
      min_speed_px: 6.0
props:
  - name: fg_railing             # Put parallax ONLY on foreground occluders (z_depth < 0.5), NOT standing chars!
    image: assets/fg_railing_rgba.png
    z_depth: 0.30
camera_motion:
  z0: 1.00
  z1: 1.06
  c0: [0.48, 0.50]
  c1: [0.53, 0.50]
  ease: ease_in_out
  parallax: 0.30                 # Safe because runner.z_depth == bg_z_depth == 1.0; only fg_railing parallaxes!
audio:
  ambience_kind: night_air
  loudnorm_mode: two_pass
  foley_events:
    - {at: 0.08, sample: assets/footstep_concrete_1.wav, gain_db: -4.0}
    - {at: 0.42, sample: assets/footstep_concrete_2.wav, gain_db: -4.0}
```
```bash
cineforge validate shot.yaml --strict          # MUST exit 0 with ZERO warnings!
cineforge render shot.yaml --out out/shot_preview.mp4 --preview
cineforge render shot.yaml --out out/shot_01.mp4 --validate --qa
```
- **MANDATORY VISUAL QA GATE #2**: Open **`out/shot_01_qa/contact_sheet.png`** and **`out/shot_01_qa/qa_report.json`**. Verify `status == "pass"`, zero floating feet, cast shadows directly beneath shoes, crisp linework, and continuous stride progression across all 12 thumbnails!

---

## 3. ANTI-FLOATING & GROUND-LOCKING LAWS (ZERO-DRIFT PHYSICS)

The **FOUR root causes** of floating characters and how you MUST prevent EVERY ONE:

1. **The Parallax-Ground Detachment Law (`z_depth == bg_z_depth`)**:
   - `Scene3DCompositor` warps each layer by `depth_factor = 1 + (1 - z_depth) * parallax`.
   - Cast shadows are projected onto `bg_clean` (`bg_z_depth = 1.0`). If a standing/running character has `z_depth: 0.5` while `parallax > 0` and the camera zooms/pans, the character shifts/scales faster than the concrete floor AND its own shadow — **floating right off the ground!**
   - **HARD RULE**: Any character whose feet touch `bg_clean`'s floor MUST have **`z_depth: 1.0` (matching `bg_z_depth`)** OR **`camera_motion.parallax: 0.0`**. Reserve `z_depth < 1.0` strictly for foreground props (pillars, railings, foliage) or waist-up/close-up shots where feet are out of frame!
2. **The Measured `ground_y` Law**:
   - ALWAYS measure `ground_y` directly in pixels from `bg_clean.png` (never copy `pose3d`'s arbitrary default). Pass `--ground-y <Y> --bg assets/bg_clean.png` to `sprite-align` AND set the same `ground_y: <Y>` on the character in `shot.yaml`.
3. **The Stride-Speed Foot-Lock Law (Zero Ice-Skating)**:
   - Use `cycle:` with `speed_mps` (or `cycle_hz`) so `world_speed == stride_m * cycle_hz` automatically.
   - For side-scrolling loops (`cycle.travel: in_place` over a scrolling seamless background):
     `bg_scroll_px_per_sec = (stride_m / height_m) * char_height_px * cycle_hz`.
   - For seamless horizontal street/building loops: use **50% horizontal roll + seam inpainting** — **NEVER** `tile + flip(tile)` on lit buildings or signage (flipping reverses shadows and violates `light_blockout`).
4. **The No-Spring-Lag Law**:
   - Do NOT enable `motion.bob_spring: true` on `pose_map` characters whose `pose_timeline.yaml` already contains 3D vertical bounce/jumps (double-springing causes floating lag after landing).

---

## 4. SURGICAL REPAIR & NON-REGRESSION PROTOCOL (WHEN ASKED TO "FIX IT")

When the user says *"characters are floating"*, *"animation is bad"*, *"concrete contact is broken"*, or *"fix this shot"*:
**STOP. NEVER blindly edit random numbers, NEVER rewrite the whole pipeline, and NEVER bypass CineForge with custom OpenCV/PIL scripts!**

Execute this exact 4-step surgical protocol (full cookbook in [`references/grounding_and_repair.md`](references/grounding_and_repair.md)):

1. **SNAPSHOT FIRST**: Copy current manifests (`pose_timeline.yaml`, `shot.yaml`) to `work/backup_vN/` before modifying anything.
2. **ISOLATE THE EXACT FAULT VISUALLY** (inspect `contact_sheet.png`, `pose_strip_qa.png`, `ground_check_overlay.png`):
   - **Uniform vertical float/sink on ALL frames** → ONLY `ground_y` is off. Re-measure `bg_clean.png` floor pixel Y, re-run `sprite-align --ground-y <NEW_Y> --bg assets/bg_clean.png`, update `shot.yaml` `ground_y`. **DO NOT regenerate poses or rewrite the timeline!**
   - **Feet touch ground at `t=0` then drift off floor/shadow during camera move** → Parallax mismatch! Set `char.z_depth: 1.0` (matching `bg_z_depth`) or `parallax: 0.0`. **DO NOT touch poses!**
   - **Only 1–2 specific poses jump in height, scale, or costume** → Find the exact `pose_id` in `pose_strip_qa.png`. Regenerate **ONLY** those PNGs, re-run `sprite-align`. **DO NOT touch healthy poses!**
   - **Feet skate on concrete / knees bend backwards / robotic motion** → Inspect `animatic.mp4`! Switch to built-in `cycle:` (or fix Euler signs: knees `+rx`, elbows `-rx`), verify `animatic.mp4` FIRST, then regenerate only changed poses.
   - **Too few poses / sliding static cutout** → Replace static cutout with full Workflow B (`>= 8` unique poses).
3. **NEVER HACK AROUND CINEFORGE**: Never patch a broken shot by hand-pasting sprites with PIL/OpenCV outside CineForge — that destroys cast shadows, lighting normals, `head_cx`, and `color_lock`.
4. **VERIFY ZERO REGRESSION**: Run `cineforge validate shot.yaml --strict` → render with `--validate --qa` → visually compare the NEW `ground_check_overlay.png` & `contact_sheet.png` against the old one before reporting the fix!

---

## 5. LARGE PROJECT / MULTI-SHOT DIRECTING CONTRACT (ANTI-3-SECOND-SLIDESHOW LAW)

Whenever the user requests a large project, multi-shot scene, trailer, story, or video `> 6 seconds`:

1. **MANDATORY PRE-PRODUCTION (`director_bible.md` FIRST)**:
   Before generating a single image or manifest, write `director_bible.md` containing:
   - **Character Design Lock** (exact costume/face prompt descriptors, `height_m`, `proportions`)
   - **Global World `light_blockout`** (`azimuth_deg`, `elevation_deg`, `color_kelvin`, `ambient_kelvin`) + **Sequence `color_lock`** (`preset`, `color_match_strength: 0.6`)
   - **Full Shot List Table** (`Shot # | Story Beat | Duration (s) | Shot Size & Lens | Camera Move | Workflow (A/B) | Min Unique Poses | Foley/Audio Beat`)
   (Full template & camera grammar in [`references/longform_directing.md`](references/longform_directing.md).)
2. **HARD ANTI-MONOTONY & RHYTHM LAWS**:
   - **NO UNIFORM 3-SECOND SLABS**: NEVER give 4+ shots the same `~3.0s` duration (`cineforge validate sequence.yaml --strict` will actively FAIL monotonous durations!). Vary rhythm intentionally:
     - **Impact / Reaction / Insert / Whip Cut**: `0.8s – 1.8s`
     - **Active Choreography / Run / Fight / Dialogue Beat**: `2.2s – 4.5s`
     - **Establishing / Tracking / Emotional Hold**: `4.5s – 7.5s`
     - Across any `>= 4`-shot film, `max_duration / min_duration >= 2.0`!
   - **NO STATIC SLIDESHOW PADDING**: At least **60%+ of character shots** in an action/narrative film MUST be real animated **Workflow B (`pose_map`, `>= 8` unique poses)** or lip-synced hierarchical dialogue + mechanical `HingedPlane` action — NEVER a slideshow of zoomed paintings!
   - **NO CONSECUTIVE DUPLICATE FRAMING OR CAMERA MOVE**: Never cut `MS → MS` or repeat the same `z0: 1.02 → z1: 1.09` slow zoom twice in a row. Alternate purposefully across `EWS`, `Wide Tracking`, `Low-Angle`, `Medium Action`, `OTS`, `CU`, `ECU Insert`, `High-Angle`, obeying the **>= 30° angle change rule** and **180° screen-direction axis**.
3. **SHOT-BY-SHOT COMPLETION GATE**:
   Complete and visually QA each shot (`validate --strict` → `ground_check_overlay.png` → `render --validate --qa` → `contact_sheet.png`) before rushing into the next shot.
4. **UNIFIED MASTERING (`cineforge assemble`)**:
   Assemble all shots via `sequence.yaml` with `color_lock:` (propagates CIE-Lab matching + single filmic grade without double-grading) and `loudnorm_mode: two_pass` (`-16 LUFS` single master), then run:
   ```bash
   cineforge validate sequence.yaml --strict
   cineforge assemble sequence.yaml --out out/final_film.mp4
   cineforge qa out/final_film.mp4 --out-dir out/final_qa --frames 12 --cuts <t1> <t2> ...
   ```

---

## 6. WORKFLOW A — STATIONARY DIALOGUE & ARCHITECTURAL SHOTS (ONLY WHEN FEET ARE PLANTED)

Use Workflow A **ONLY** when characters remain planted in one spot (dialogue, reaction, atmospheric interior) or for architectural `HingedPlane` motion:

1. **Stage 3D Pose + Light Blockout**: `cineforge pose pose.yaml --out-dir work/pose/` → read `work/pose/rig.json` (`light_blockout.prompt_directive`, `light_blockout.shot_lights`, auto-projected polygons & `shadow_ellipse`).
2. **Generate Native RGBA Assets**: `master.png` (using character sheet + `mannequin.png` + `light_blockout.prompt_directive`), then extract in parallel: `bg_clean.png`, `char_rgba.png` (true transparent RGBA PNG), `mouth_half.png`, `mouth_round.png`, `mouth_open.png`, `eyes_closed.png`.
3. **Architectural Props (`HingedPlane`) & Unified Light Sweep (`sweep_anchor`)**:
   - Use `props[].hinged:` (`mode: quad_morph | hinge_3d`, `start_quad`, `end_quad`, `edge_thickness_px`, `edge_texture`, `keyframes.progress` or `keyframes.angle_deg`) for doors/windows/gates.
   - Link light via `sweep_anchor: "<door_prop>.far_edge"` + `sweep_side: left|right` (ONE continuous portal mask — never split mid-swing!).
   - Enable velocity-driven `motion_blur: {enabled: true, shutter_angle: 180, min_speed_px: 6.0}` on fast slams.
4. **Audio, Foley, SoniForge Pairing & Dynamics**:
   - `1920x1080 @ 24fps H.264 CRF 15 yuv420p +faststart`; `AAC 192k` mastered to `-16 LUFS` via `loudnorm_mode: two_pass`.
   - **Recommended Sibling Engine — [SoniForge](https://github.com/AhhmedLM/soniforge)** (`pip install cineforge[audio]`):
     - Auto-spot frame-accurate footsteps from `pose_map.json` (`feet_contact` rising edges + velocity gait + screen-X stereo pan) and `HingedPlane` door creaks/slams via:
       ```bash
       cineforge audio-spot shot.yaml --out work/audio_manifest.yaml --surface concrete --room alley_slapback --soundscape night_city
       ```
     - Link `audio.soniforge_manifest: work/audio_manifest.yaml` OR use inline `audio.soundscape`, `audio.room_preset`, `audio.voice_fx`, and procedural `foley_events[].sfx` / `sfx_tracks[].sfx` (with Round-Robin `variation:` indices) directly inside `shot.yaml` (and `soundscape_spans:` in `sequence.yaml`).
     - Validate with `soniforge validate work/audio_manifest.yaml --strict` and inspect `audio_qa_sheet.png` (`soniforge qa out/shot_01.mp4 --out-dir out/shot_01_audio_qa`).
   - When running standalone without SoniForge: use real Foley WAV samples (`foley_events:`), organic `ambience_kind`, optional `soft_knee_compressor`, never synthetic sine beeps.

---

## 7. MOTION CURVES & PYTHON SDK QUICK REFERENCE

- **10 Built-in Easing Presets**: `linear`, `smoothstep`, `smootherstep`, `ease_in`, `ease_out`, `ease_in_out`, `cinematic_push`, `anticipate`, `overshoot`, `hold`.
- **Custom Cubic Bézier**: `ease: [p1x, p1y, p2x, p2y]` (`p1x, p2x` in `[0, 1]`).
- **`ease` on keyframe `i` governs the OUTGOING segment `[t_i -> t_{i+1}]`** (never put `ease` on the final keyframe!).
- **Discover everything programmatically (zero guessing!)**:
  ```bash
  cineforge presets              # lists pose_presets, locomotion_cycles, camera_presets, color_presets, easing_presets, & SoniForge presets if installed
  cineforge schema shot          # pose | shot | sequence | pose_map
  ```
- **SDK Parameter Trap**: `color_pipe.process(bgr, frame_index=i, t=t)` uses `frame_index` (NEVER `frame_idx`). `write_wav_pcm16(...)` strictly rejects `NaN`/`Inf`.

---

## 8. MANDATORY PRE-DELIVERY SELF-AUDIT GATE (DO NOT DELIVER UNTIL EVERY BOX IS TRUE)

Before responding to the user with the final deliverable, verify and state these exact numbers:
- [ ] **No Lazy Shortcuts**: Every running/walking/action character used Workflow B (`pose_map`) with **>= 8 unique poses** (NEVER static-cutout sliding, NEVER 2 or 4 poses!).
- [ ] **Pixel-Locked Grounding**: `ground_y` was measured from `bg_clean.png`, passed to `sprite-align --ground-y --bg`, `max_grounded_drift_px <= 3.5px`, and grounded characters match `bg_z_depth` (or `parallax: 0.0`).
- [ ] **Strict Preflight Passed**: `cineforge validate <manifest> --strict` exited with code **`0`** (`status: "pass"`, zero warnings).
- [ ] **Visual & Audio QA Inspected**: Visually inspected `animatic_qa/contact_sheet.png`, `pose_strip_qa.png`, `ground_check_overlay.png`, final `contact_sheet.png` (`qa_report.json` → `status == "pass"`, `light_direction_check.consistent == true`, clean `audio_metrics`), AND (when using SoniForge) `audio_qa_sheet.png`.
- [ ] **Large Project Variety (if multi-shot)**: `director_bible.md` created, shot durations varied intentionally (NO uniform 3s slabs), no duplicate consecutive framing/zoom, assembled with `color_lock` + `loudnorm_mode: two_pass`.
