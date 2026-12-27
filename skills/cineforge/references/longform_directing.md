# CineForge Large-Project & Multi-Shot Directing Playbook

Use this playbook for ANY film, trailer, music video, anime sequence, or narrative project longer than **6 seconds** or containing **>= 2 shots**.

---

## 1. Anti-3-Second-Slideshow Contract

LLMs naturally default to slicing big projects into lazy, repetitive **3.0s static Ken-Burns shots** (`z0: 1.02 → z1: 1.09`). **This is strictly forbidden.**

### Hard Mathematical Pacing & Variety Floors
1. **Duration Rhythm Variety (NO Uniform 3s Slabs!)**:
   - Never give 4+ shots nearly identical durations (`max(d) - min(d) <= 0.15s` fails `cineforge validate sequence.yaml --strict`!).
   - Across any `>= 4`-shot film, enforce **`max_duration / min_duration >= 2.0`**:
     - **Impact / Reaction / Insert / Whip-Cut**: `0.8s – 1.8s` (hard cut, crisp Foley hit)
     - **Core Action / Running / Combat / Dialogue Beat**: `2.2s – 4.5s` (Workflow B `pose_map` or lip-synced rigged dialogue)
     - **Establishing / Tracking / Emotional Breath**: `4.5s – 7.5s` (rich moving world elements: wind/lighting sweep/walking figures/tracking camera)
2. **Real Animation Ratio**:
   - At least **60%+ of character shots** MUST use real multi-pose **Workflow B** (`>= 8` unique poses per moving character) OR expressive lip-synced hierarchical dialogue + mechanical `HingedPlane` props.
   - **Maximum 1 atmospheric establishing plate** in a row without character animation or mechanical prop action.
3. **Framing, Angle & Camera Move Alternation**:
   - **NEVER** place two consecutive shots with the same shot size (`MS → MS`) or the same camera move (`slow push-in → slow push-in`).
   - Change camera angle by **>= 30°** across every cut on the same subject (avoid jump cuts!).
   - Respect the **180° axis of action** (if hero runs left-to-right `+X` in Shot 1, hero keeps running left-to-right `+X` in Shot 2 unless a neutral head-on/behind shot bridges the axis flip!).

---

## 2. Mandatory Phase 0: Write `director_bible.md` BEFORE Generating Assets

Before creating Shot 1's assets or manifests, save `director_bible.md` in the project directory using this exact template:

```markdown
# Director's Bible — <Project Title>

## Visual & World Lock
- **Aspect & Mastering**: 1920x1080 @ 24fps, H.264 CRF 15, AAC 192k (-16 LUFS 2-pass)
- **Global World `light_blockout`**: `azimuth_deg: 42`, `elevation_deg: 36`, `color_kelvin: 3800`, `ambient_kelvin: 6400`
- **Sequence `color_lock`**: `preset: noir_teal_orange`, `tone_mapper: aces`, `color_match_strength: 0.65`, `halation_strength: 0.14`, `grain_strength: 0.018`
- **Screen Direction Axis**: Hero moves Left -> Right (`+X`), Antagonist faces Left (`-X`).

## Character Design Sheets (Generate & Lock First!)
- **hero**: `height_m: 1.78`, `proportions: heroic`, exact visual description + locked `assets/sheets/hero_sheet.png`
- **rival**: `height_m: 1.84`, `proportions: tall_slim`, exact visual description + locked `assets/sheets/rival_sheet.png`

## Master Shot List (Zero Uniform 3s Slabs!)
| Shot | Story Beat | Dur (s) | Framing & Lens | Camera Move | Workflow | Min Unique Poses | Foley / Audio |
|---|---|---|---|---|---|---|---|
| S01 | Rainy alley establishing; neon flickers; hero enters distance | 4.8 | EWS 28mm High-Angle | Slow crane tilt down (`pan_y`) + rain ambience | Workflow B (distant walk) | 8 (walk cycle) | Rain + distant thunder |
| S02 | Hero breaks into full sprint across wet concrete | 3.2 | Wide 35mm Side Tracking | Tracking pan (`z_depth=1.0`, fg railings parallax) | Workflow B (`cycle: sprint`) | 8–10 (L+R sprint) | Concrete footsteps x6 |
| S03 | Boots splash puddle in tight insert | 1.1 | ECU 85mm Low-Angle | Locked handheld punch (`handheld_amp_px: 3.5`) | Workflow B (contact beat) | 6–8 | Sharp water splash hit |
| S04 | Rival bursts heavy iron door open into hallway | 2.6 | Medium 44mm Low-Angle | Push-in (`cinematic_push`) + `HingedPlane` door + `sweep_anchor` | Workflow A (`HingedPlane`) + B | 8 (lunge) | Metal slam + light swell |
| S05 | Hero skids to halt, glances back, catches breath | 1.6 | MCU 62mm OTS | Subtle rack/handheld (`breathing_amp: 0.004`) | Workflow A (`rig2d` + visemes/blink) | 1 + 3 visemes + blink | Heavy breath + gravel skid |
| S06 | Final clash lunge & shoulder grab | 3.6 | Medium 38mm Dutch/Low | Dynamic orbit (`camera_keyframes`) + `contact_socket` | Workflow B (`contacts:` + `depth_composite`) | 12–16 | Fabric grab + sub impact |
```

---

## 3. Execution Order for Large Projects (Shot-by-Shot Gate — Zero Rushing!)

1. **Generate & Lock Character Design Sheets** (`assets/sheets/<char>_sheet.png`) FIRST so every shot maintains identical face, hair, and outfit design.
2. **Execute ONE Shot Completely Through Full QA Before Starting the Next**:
   - `bg_clean.png` + `work/bg_ground_ruler.png` → measure `GROUND_Y` & `REF_HEIGHT_PX`
   - `pose_timeline.yaml` → `cineforge validate --strict` → `cineforge animatic` → inspect `animatic_qa/contact_sheet.png`
   - `cineforge pose-dedup --threshold 0.13 --fps-sample 12` → confirm `unique_pose_counts >= floor`
   - Generate ALL unique Native RGBA poses → `cineforge sprite-align --ground-y <Y> --bg bg_clean.png`
   - Inspect `pose_strip_qa.png` AND `ground_check_overlay.png` (fix any single bad pose before rendering!)
   - `shot.yaml` → `cineforge validate shot.yaml --strict` → `cineforge render shot.yaml --out out/shot_XX.mp4 --validate --qa`
   - Inspect `out/shot_XX_qa/contact_sheet.png` & `qa_report.json` (`status == "pass"`)
3. **Assemble Final Sequence With Unified `color_lock` & Single `-16 LUFS` Master**:
   Pass shot **manifests** (not pre-graded MP4s!) into `sequence.yaml` whenever using `color_lock:` so CineForge matches raw plates in CIE-Lab and grades + loudnorms ONCE with zero double-grading or double-compression:
   ```yaml
   width: 1920
   height: 1080
   fps: 24
   crf: 15
   preset: medium
   channels: 2
   target_lufs: -16.0
   loudnorm_mode: two_pass
   light_blockout:
     azimuth_deg: 42.0
     elevation_deg: 36.0
     color_kelvin: 3800
     ambient_kelvin: 6400
   color_lock:
     preset: noir_teal_orange
     tone_mapper: aces
     color_match_strength: 0.65
     halation_strength: 0.14
     grain_strength: 0.018
   shots:
     - {manifest: shots/shot_01.yaml, transition: cut}
     - {manifest: shots/shot_02.yaml, transition: cut}
     - {manifest: shots/shot_03.yaml, transition: cut}
     - {manifest: shots/shot_04.yaml, transition: crossfade, transition_dur: 0.35}
     - {manifest: shots/shot_05.yaml, transition: cut}
     - {manifest: shots/shot_06.yaml, transition: cut}
   ambience_spans:
     - {start: 0.0, end: 16.9, kind: rain_soft}
   ```
   ```bash
   cineforge validate sequence.yaml --strict
   cineforge assemble sequence.yaml --out out/final_film.mp4
   cineforge qa out/final_film.mp4 --out-dir out/final_qa --frames 12 --cuts 4.8 8.0 9.1 11.5 13.1
   ```
4. **Final Delivery Inspection**: Visually inspect `out/final_qa/contact_sheet.png` and verify `cut_continuity` deltas, `light_direction_check.consistent == true`, and `audio_metrics` clean!
