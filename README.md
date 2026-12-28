# CineForge v8.0

> **Headless, AI-native 2D / 2.5D / 3D Cinema Engine** — turn still illustrations and rig-driven Native RGBA poses into crisp `1920x1080 @ 24fps` animated films without AI video generation.

[![CI](https://github.com/AhhmedLM/cineforge/actions/workflows/ci.yml/badge.svg)](https://github.com/AhhmedLM/cineforge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)

CineForge has **no GUI by design**. It is built from the ground up for **AI coding/creative agents** and automated pipelines via a clean **CLI**, **YAML/JSON manifests**, **Python SDK**, **JSON Schema / Preflight Validator**, and a bundled **AI Agent Skill** ([`skills/cineforge/SKILL.md`](skills/cineforge/SKILL.md)).

---

## Key Capabilities

1. **3D Skeleton Studio, Built-In 8-Phase Locomotion Cycles & Rig-Driven Pose Deduplication (`cineforge.pose3d`)**
   - Articulated 29-node 3D humanoid skeleton (with friendly aliases like `root`/`spine`), FK presets, gimbal-safe quaternion **SLERP** joint timelines, 2-bone analytical IK + FABRIK, and `pin` / `clamp` / `off` foot ground-locking (preserving airborne jumps).
   - **Anatomically Grounded 8-Phase Bipedal Cycles (`cycle: walk | jog | run | sprint | sneak`)** — generates full Left + Right 8-phase strides with exact foot-locked world travel speed (`speed_mps == stride_m * cycle_hz`) or `travel: in_place` tracking mode, overridable per-joint via `keyframes:`.
   - **Light Direction Blockout (`light_blockout`)** — single scene-wide world-space key light that automatically transforms into exact camera-space `shot_lights`, projected shadow vectors, rim-light side, visual compass overlay (`light_blockout.png`), and deterministic Nano Banana 3 prompt directives across every camera angle.
   - **Fast 3D Animatics (`cineforge animatic`)** — render 3D blockout timing previews with mixed Foley/audio in seconds before generating final art.
   - **Rig-Driven Pose Deduplication (`cineforge pose-dedup`)** — samples 3D timelines On Twos (`12fps`), locks **Contact Frames** and **Key Motion Extremes**, clusters unique poses by normalized 3D + viewing-angle `pose_distance`, and exports `unique_poses/`, `prompts.json` (Native RGBA), and `pose_map.json`.

2. **Native RGBA Sprite Alignment, Pixel-Locked Grounding, 2D Hierarchical Rigs & Contact Sockets (`cineforge.rig2d`)**
   - **Post-Generation Registration (`cineforge sprite-align --ground-y <Y> --bg <bg_clean.png>`)** — cleans Native RGBA PNGs (no green-screen chroma key), locks horizontal alignment to `head_cx` (top 22% / `pose3d`), applies a **Uniform Scale Factor** across poses, re-anchors grounded feet directly to the measured floor pixel `ground_y` (while preserving airborne jump lifts), exports `pose_map_aligned.json`, **`pose_strip_qa.png`**, and **`ground_check_overlay.png`** (with GREEN/CYAN/RED foot-contact badges).
   - **Automatic Physical Contact Sockets (`contact_socket`)** — snaps interacting joints (e.g. hand-to-shoulder) via `x_only`, `rigid_2d`, or pinned Thin-Plate Spline **`tps_micro_reach`** (`deform_rgba_mls`) with zero foot lift.
   - Multi-level `HierarchicalCharacterRig` (`waist → torso → collar → head`, segmented arms with joint-cap healing), ECC facial alignment (`< 0.2px`), 4/6-viseme lip-sync, and hybrid micro-life sway on held `pose_map` frames.

3. **Pure-Algorithmic Frame Generation (`cineforge.framegen`) — Zero AI Models**
   - **Key-Pose Reduction (`cineforge pose-dedup --framegen`)** — anchor-locked Douglas-Peucker 3D skeletal keyframe selection cuts required generated Native RGBA poses by **~40%–55%** (preserving Contact Locks, foot landings, sharp reversals, and view-angle turns) while exporting exact inbetween brackets and 2D projected joint trajectories (`joints_2d`).
   - **4-Stage RigFlow + 3-Layer Anti-Ghosting (`interpolate_rgba_pair`)** — combines Skeleton-Guided TPS coarse alignment (arc-preserving 2D bones), Residual Bidirectional DIS Optical Flow (`cv2.DISOpticalFlow`), vectorized `bincount` midpoint forward-splatting, **Local Winner-Takes-All Anti-Ghosting** (`blend_mode: anti_ghost | single_warp | smooth`, suppressing alpha/photometric double-exposure), and automatic **Hard-Snap Fallback** (`hard_snap_mode: nearest | nearest_warped | off` on high occlusion or low `warped_iou`), plus matched Depth/Normal warping and LRU caching.
   - **Native `12fps` & `24fps` Cadences** — supports both fluid `cadence: ones` (`24fps` or native `12fps`) and stepped anime On-Twos (`cadence: twos` inside `24fps`) with pixel-locked grounding (`ground_y`), plus standalone pair & video framegen (`cineforge framegen` for `12→24fps` upsampling / slow-motion with automatic scene-cut detection).

4. **2.5D/3D Scene Compositor, `HingedPlane` & Animated 3D Lighting (`cineforge.scene3d`)**
   - Native **`HingedPlane` / Prop3D** (`quad_morph` & `hinge_3d` modes) with 3D edge thickness & texture, dynamic rotated surface normals/depth, and velocity-driven premultiplied **Directional Motion Blur**.
   - **Universal `keyframes:`** across `camera_motion`, `characters`, `props`, `lights` (thread-safe!), `lens`, and `color_grade`.
   - **Unified Light Sweep Portals (`sweep_anchor`)** linking floor lighting and volumetric shafts continuously to moving `HingedPlane` edges with zero mid-transition splits.
   - **Upgraded Projected Silhouette Shadows** — tracks moving layer offsets, stays anchored to `ground_y` during jumps, supports backlit forward projection, and tints shadows with ambient light color; plus optional per-pixel `depth_composite`.

5. **Custom Cinematic Library, Foley Audio, `color_lock`, Strict Anti-Slacking Validator & Automated QA (`cineforge.cinema`, `cineforge.audio`, `cineforge.qa`)**
   - **Motion Physics**: 10 named easing presets (`linear`, `smoothstep`, `smootherstep`, `ease_in`, `ease_out`, `ease_in_out`, `cinematic_push`, `anticipate`, `overshoot`, `hold`), custom 4-float cubic Bézier `[p1x, p1y, p2x, p2y]`, `KeyframeTrack`, `VectorKeyframeTrack`, `SpringDamper`, and `SecondaryMotionLag`.
   - **Color Science & Cross-Angle `color_lock`**: Filmic **ACES** / **AgX** tone mapping, `.cube` 3D LUTs, CIE-Lab **`match_color_lab`** (`color_match_ref`), sequence-wide `color_lock` / `shot_grade`, halation, and organic film grain.
   - **Audio Mastering & Foley**: Unified `foley_events` (`at`, `sample`, `gain_db`, `pan`, pitch/gain jitter), optional stereo panning, gentle `soft_knee_compressor`, strict **`NaN`/`Inf` guard**, and **2-pass linear `-16 LUFS` loudnorm** preserving dramatic hits.
   - **Strict Preflight & Visual/Audio QA**: `cineforge validate --strict` (blocks static-cutout sliding, under-budgeted pose counts, parallax ground detachment, grounded drift, and monotonous uniform-duration sequences), `cineforge schema`, 4/12-frame `contact_sheet.png`, motion-diff / freeze detection, waveform dynamics checks, light-direction continuity, and cross-cut CIE-Lab color continuity.
   - **Strict AI Production Skill & Playbooks**: [`skills/cineforge/SKILL.md`](skills/cineforge/SKILL.md), [`skills/cineforge/references/`](skills/cineforge/references/), [`GEMINI.md`](GEMINI.md), and [`AGENTS.md`](AGENTS.md).

---

## Architecture

```mermaid
flowchart LR
    AI["AI Agent (CLI / SDK / Skill)"] --> Val["validate / schema"]
    AI --> Pose["pose3d: 3D Timeline + Light Blockout"]
    Pose -->|"cineforge animatic"| Prev["3D Blockout Preview MP4"]
    Pose -->|"cineforge pose-dedup [--framegen]"| Dedup["unique_poses/ + pose_map.json"]
    Dedup -->|"Native RGBA Prompts"| ImgGen["Multimodal Image Gen"]
    ImgGen -->|"cineforge sprite-align"| Rig["rig2d + framegen: RigFlow TPS+DIS Inbetweens & Contact Sockets"]
    Rig --> Scene["scene3d: HingedPlane + Animated 3D Lights + Portal Sweep + Motion Blur"]
    Scene --> Cinema["cinema: Color Match + ACES/AgX + LUTs + Lens"]
    Cinema --> Audio["audio: Foley + Soft-Knee + 2-Pass -16 LUFS + color_lock Editor"]
    Audio --> MP4["1080p@12/24fps H.264 CRF 15 (+faststart)"]
    MP4 --> QA["qa: Contact Sheet + Audio Dynamics + Light/Cut Continuity JSON"]
```

---

## Installation

Requires Python 3.10+ and `ffmpeg` on `PATH`.

```bash
git clone https://github.com/AhhmedLM/cineforge.git
cd cineforge
pip install -e .

# Optional GPU shader acceleration (ModernGL)
pip install -e ".[gpu]"

# Development & testing tools
pip install -e ".[dev]"
```

---

## Quickstart (CLI)

```bash
# 1. Discover all presets (including easing curves & framegen presets) & inspect JSON schemas
cineforge presets
cineforge schema shot

# 2. Validate manifests before rendering
cineforge validate examples/demo_shot.yaml

# 3. Render 3D Pose references + Light Blockout + Auto-Rig JSON
cineforge pose examples/demo_pose.yaml --out-dir examples/output/pose

# 4. (Action shots) Preview 3D animatic, deduplicate poses (add --framegen to cut generated PNGs ~40-55%), and align Native RGBA sprites
cineforge animatic pose_timeline.yaml --out work/animatic.mp4
cineforge pose-dedup pose_timeline.yaml --out-dir work/dedup --framegen
cineforge sprite-align work/dedup/pose_map.json --generated-dir work/gen_rgba --out-dir work/aligned

# 5. Standalone algorithmic FrameGen (RGBA sprite pair or 12->24fps / slow-motion video with cut detection)
cineforge framegen --a pose_0.png --b pose_1.png --out-dir work/inbetweens --steps 2 --preset balanced
cineforge framegen --video out/shot_12fps.mp4 --out out/shot_24fps.mp4 --target-fps 24

# 6. Render shot (fast --preview draft or full 1080p@12/24fps with Visual & Audio QA)
cineforge render examples/demo_shot.yaml --out examples/output/demo_shot.mp4 --validate --qa

# 7. Assemble multi-angle film with color_lock & single 2-pass -16 LUFS mastering
cineforge assemble examples/demo_sequence.yaml --out examples/output/demo_film.mp4
```

---

## Quickstart (Python SDK)

```python
from cineforge import (
    Camera3DConfig,
    CinemaColorPipeline,
    ColorGradeConfig,
    KeyframeTrack,
    LensConfig,
    LightBlockoutConfig,
    PoseCharacterSpec,
    PoseSceneConfig,
    apply_lens_effects,
    handheld_offset,
    inspect_video,
    mux_video_and_audio,
    render_pose_scene,
    write_wav_pcm16,
)

# 1. Stage 3D pose with world-space Light Direction Blockout
scene = PoseSceneConfig(
    camera=Camera3DConfig(preset="low_angle", width=1920, height=1080),
    light_blockout=LightBlockoutConfig(azimuth_deg=42.0, elevation_deg=36.0, color_kelvin=3800),
    characters=[
        PoseCharacterSpec(
            name="wanderer",
            preset="pointing",
            proportions="heroic",
            rotation_deg=(0.0, -15.0, 0.0),
            ik_targets={"r_wrist": {"target": [-0.45, 1.48, 0.55]}},
        )
    ],
    outputs=["mannequin", "openpose", "depth", "normal", "light_blockout", "rig_json"],
)
outputs = render_pose_scene(scene, out_dir="out/pose_01")
print(outputs.light_blockout_info["prompt_directive"])

# 2. Evaluate cinematic curves (named presets or custom 4-float cubic-bezier)
door_track = KeyframeTrack([
    {"t": 0.00, "v": 0.0, "ease": "cinematic_push"},
    {"t": 1.60, "v": 0.7, "ease": [0.42, 0.0, 1.0, 1.0]},
    {"t": 2.14, "v": 1.0},
])
progress = door_track.evaluate(1.25)

# 3. Post-FX grading, lens optics, safe WAV export, 2-pass -16 LUFS mux & QA
color_pipe = CinemaColorPipeline(ColorGradeConfig(preset="desert_warm"))
lens = LensConfig(vignette_strength=0.14, handheld_amp_px=2.0)
# Inside frame loop:
#   dx, dy, roll = handheld_offset(t, amp_px=lens.handheld_amp_px)
#   bgr = color_pipe.process(bgr, frame_index=i, t=t)
#   bgr = apply_lens_effects(bgr, lens, depth_map=None)
```

---

## نبذة سريعة بالعربية

**CineForge v8.0** هو محرك سينمائي مفتوح المصدر **بدون واجهة (Headless)** مصمم خصيصاً ليقوده وكلاء الذكاء الاصطناعي عبر أوامر CLI وملفات YAML/JSON ومكتبة بايثون، لتحويل الصور الثابتة والوضعيات الشفافة (Native RGBA) إلى أفلام بدقة `1080p@12/24fps` بدون الاعتماد على نماذج توليد الفيديو.

أبرز ميزات المحرك والمهارة الصارمة:
- **استوديو الهيكل الزمني ودورات الحركة الإجرائية (`pose3d` + `cycle` + `pose-dedup` + `animatic`)**: دورات مشي وركض وجري سريع وتسلل مدمجة من **8 مراحل كاملة (يمين + يسار)** بقفل سرعة خطوة فيزيائي يمنع الانزلاق، معاينة بروفة سريعة بالصوت قبل توليد الصور، وعزل الوضعيات الفريدة مع حماية التلامس (`Contact Lock`) وقفل الذروات (`Key Extremes`) وإنتاج `pose_map.json`.
- **محرك توليد الإطارات البينية الخوارزمي بدون AI (`cineforge.framegen` + `pose-dedup --framegen` + `cineforge framegen`)**: تقليص عدد الصور المطلوب توليدها بنسبة **40%–55%** عبر اختيار الوضعيات المفتاحية (Douglas-Peucker ثلاثي الأبعاد)، ثم توليد الإطارات البينية خوارزمياً بـ **تشويه الهيكل الموجَّه بالمفاصل (TPS) + التدفق البصري ثنائي الاتجاه (DIS Optical Flow) + دمج يراعي الاختفاء وتحديث خرائط العمق والـ Normals** لمعدلات `12fps` و`24fps` (`ones` / `twos`) مع ذاكرة كاش ذكية ودعم رفع فريمات الفيديو مع كشف تغيّر المشاهد.
- **تثبيت الأقدام على الأرضية ومنع الطفو (`sprite-align --ground-y --bg` + `ground_check_overlay.png`)**: محاذاة تلقائية للشخصيات الشفافة (Native RGBA) مباشرة على خط الأرضية المقاس بالبكسل مع الحفاظ على القفزات الهوائية، وإصدار صورة معاينة تلامس على الخلفية للتحقق البصري قبل الرندر.
- **توحيد الإضاءة والاتساق عبر الزوايا (`light_blockout` + `color_lock` + `contact_socket`)**: اتجاه ضوء عالمي واحد يولّد تلقائياً إضاءة الكاميرا وظلال السيلويت المسقطة وتوجيهات البرومبت لكل زاوية، قفل ألوان ومطابقة CIE-Lab عبر القطع السينمائي، والتصاق فيزيائي تلقائي للأيدي والأغراض (`tps_micro_reach` / `x_only`).
- **العمارة والحركة (`HingedPlane` + `light_sweep_anchor` + Motion Blur)**: تحريك الأبواب والنوافذ ثلاثياً مع سُمك الحافة وخامتها وتحديث الـ Normals، مسح ضوئي متصل ببوابة موحّدة، وضبابية حركة اتجاهية بالسرعة الفعلية.
- **الصوت والماسترنج وبوابة الصرامة ضد التخاذل (`audio` + `qa` + `validate --strict`)**: مسارات Foley زمنية، ضاغط Soft-Knee، ماسترنج `-16 LUFS` بمرورين خطيين، وفحص صارم (`cineforge validate --strict`) يرفض الانزلاق الثابت، قلة الوضعيات، انفصال الـ Parallax عن الأرض، واللقطات المكررة ذات المدة المتطابقة، مع مهارة صارمة وأدلة تشغيل جاهزة للوكلاء (`skills/cineforge/SKILL.md` و`GEMINI.md` و`AGENTS.md`).

---

## License

Released under the [MIT License](LICENSE).
