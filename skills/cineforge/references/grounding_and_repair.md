# CineForge Grounding Physics & Surgical Non-Regression Repair Cookbook

Use this playbook to guarantee **ZERO floating characters**, **ZERO concrete-skating**, and **ZERO destructive "fix" regressions** when repairing a shot.

---

## 1. Mandatory Pixel-Measurement Protocol for `ground_y` & `ref_height_px`

NEVER guess where the floor/concrete surface lies in `bg_clean.png`! Before running `cineforge sprite-align`, run this exact ruler script and visually open `work/bg_ground_ruler.png`:

```python
import cv2

bg = cv2.imread("assets/bg_clean.png")
h, w = bg.shape[:2]
vis = bg.copy()
for y in range(100, h, 50):
    col = (255, 0, 255) if y % 100 == 0 else (0, 220, 255)
    thick = 2 if y % 100 == 0 else 1
    cv2.line(vis, (0, y), (w - 1, y), col, thick)
    cv2.rectangle(vis, (8, y - 16), (92, y + 4), (16, 18, 22), -1)
    cv2.putText(vis, f"y={y}", (12, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
cv2.imwrite("work/bg_ground_ruler.png", vis)
```

1. Open `work/bg_ground_ruler.png` visually.
2. Read the exact Y pixel where the character's shoes should physically touch the concrete/floor lane → **`GROUND_Y`** (e.g., `938`).
3. Measure the target head-to-shoe standing height in pixels matching surrounding doors/cars/curbs → **`REF_HEIGHT_PX`** (e.g., `440`).
4. Pass BOTH directly to `sprite-align` AND copy `ground_y` into `shot.yaml`:
   ```bash
   cineforge sprite-align work/dedup/pose_map.json \
     --generated-dir work/gen_rgba \
     --out-dir work/aligned \
     --ground-y 938 \
     --ref-height 440 \
     --bg assets/bg_clean.png
   ```
5. Open **`work/aligned/ground_check_overlay.png`** and verify:
   - Every grounded pose shows a **GREEN `OK (±0..3px)`** marker with the shoe soles resting directly on the concrete surface along the magenta line.
   - Airborne poses show **CYAN `AIR (-Npx)`** markers cleanly lifted above the concrete.
   - **ZERO RED `FLOAT` badges!**

---

## 2. The Parallax-Ground Detachment Law (Why Grounded Characters Float During Camera Moves)

Look at what `Scene3DCompositor` mathematically does when `camera_motion` zooms (`z0 → z1`) or pans (`c0 → c1`):
- Background (`bg_clean` + projected cast shadows) moves with `depth_factor_bg = 1.0 + (1.0 - bg_z_depth) * parallax`.
- Character moves with `depth_factor_char = 1.0 + (1.0 - char.z_depth) * parallax`.

**If `bg_z_depth == 1.0`, `char.z_depth == 0.5`, and `parallax == 0.35`**:
- `depth_factor_bg = 1.0`, while `depth_factor_char = 1.175`!
- When the camera zooms or pans, the character's feet move **17.5% faster** than the concrete floor AND their own cast shadow — tearing the feet right off the ground!

### Mandatory Fix Rule
- **Any character whose feet are visible standing/running on `bg_clean`'s floor**:
  - Set **`z_depth: 1.0`** (equal to `bg_z_depth: 1.0`), **OR** set `camera_motion.parallax: 0.0`.
  - Keep `z_depth < 0.5` strictly for **foreground occluders** (pillars, railings, lamp posts, branches) that SHOULD parallax past the character!
- `cineforge validate shot.yaml --strict` automatically checks and blocks this mistake.

---

## 3. Surgical Repair & Non-Regression Protocol (When the User Says "Fix It!")

**NEVER** react to a bug report by rewriting scripts from scratch, blindly regenerating all poses, or writing ad-hoc OpenCV/PIL pasting hacks outside CineForge!

### Step 1: Freeze Snapshot Before Editing
```bash
mkdir -p work/backup_before_fix
cp -f pose_timeline.yaml shot.yaml work/backup_before_fix/ 2>/dev/null || true
```

### Step 2: Diagnose Visually & Match ONE Row in the Fault Isolation Table

Inspect `contact_sheet.png`, `work/aligned/pose_strip_qa.png`, and `work/aligned/ground_check_overlay.png` FIRST, then execute **ONLY** the surgical fix for the matched fault:

| Observed Defect | Exact Root Cause | Surgical Fix (Touch ONLY This Layer!) | STRICTLY DO NOT DO |
|---|---|---|---|
| **Character hovers evenly (e.g. 40px above concrete) across ALL frames** | `ground_y` in `sprite-align` / `shot.yaml` does not match concrete pixel Y in `bg_clean.png` | Re-measure `bg_ground_ruler.png` → re-run `sprite-align --ground-y <Y> --bg assets/bg_clean.png` → set `ground_y: <Y>` in `shot.yaml` → inspect `ground_check_overlay.png` | DO NOT regenerate pose PNGs! DO NOT edit `pose_timeline.yaml`! |
| **Feet start on ground at `t=0` then drift up/down/sideways off shadow as camera moves** | `char.z_depth != bg_z_depth` with active `camera_motion.parallax > 0` | Set `char.z_depth: 1.0` (matching `bg_z_depth: 1.0`) or `parallax: 0.0` in `shot.yaml` | DO NOT regenerate poses! DO NOT hand-offset `ty`! |
| **Only 1–2 poses jump higher/lower, grow bigger, or break style/shoes** | Stray alpha pixel below shoes, baked ground shadow in sprite, or bad `image_gen` frame | Identify exact `pose_id` in `pose_strip_qa.png` & `ground_check_overlay.png` → regenerate ONLY that `<pose_id>.png` with clean Native RGBA (no floor shadow!) → re-run `sprite-align` | DO NOT regenerate healthy poses! DO NOT disable uniform scale! |
| **Feet sink below concrete on landing or lag floating in midair after jump** | `bob_spring: true` lag OR wrong `lock_feet_to_ground` mode | Keep `bob_spring: false` (default), verify `lock_feet_to_ground: clamp` in `pose_timeline.yaml` (or `pin` for walk), re-run `pose-dedup` if needed | DO NOT add manual sinusoidal `dy` hacks! |
| **Character ice-skates / moonwalks across concrete** | `root_x` travel speed or `bg_scroll` speed mismatches stride length × `cycle_hz` | Use built-in `cycle: {kind: run, speed_mps: ...}` (auto-locks stride speed!), or match `bg_scroll_px_per_sec = stride_px * cycle_hz` | DO NOT eyeball random scroll speeds! |
| **Knees bend backwards / arms twist weirdly / robotic 3D motion** | Hand-authored Euler sign error (`knee rx < 0` or `elbow rx > 0`) | Switch to built-in `cycle:` or fix Euler signs (`knee >= 0`, `elbow <= 0`), inspect `animatic.mp4` FIRST before regenerating only changed poses | DO NOT skip `animatic.mp4` inspection! |
| **Character slides rigidly or snaps between only 2–4 frames** | Static cutout sliding or inflated `pose-dedup --threshold` | Replace with full Workflow B (`cycle:` + `pose-dedup --threshold 0.13 --fps-sample 12` yielding `>= 8` unique poses) | DO NOT rationalize 2–4 poses as "stylized anime"! |
| **Dark halo / ugly seam / missing shadow after a previous fix** | Agent bypassed CineForge with raw PIL/OpenCV paste or used green-screen chroma | Delete the ad-hoc script completely; restore pure Native RGBA poses + `cineforge sprite-align` + `cineforge render --validate --qa` | NEVER mix ad-hoc OpenCV compositing with CineForge! |

### Step 3: Mandatory Verification After Surgical Fix
```bash
cineforge validate shot.yaml --strict
cineforge render shot.yaml --out out/shot_fixed.mp4 --validate --qa
```
Visually open BOTH `work/aligned/ground_check_overlay.png` AND `out/shot_fixed_qa/contact_sheet.png` and verify:
1. The reported flaw is **100% gone**.
2. Zero new regressions (style, lighting, shadow alignment, head stability, scale, and cadence all intact).
