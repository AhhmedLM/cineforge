# CineForge v7.0

> **Headless, AI-native 2D / 2.5D / 3D Cinema Engine** — turn still illustrations into crisp `1920x1080 @ 24fps` animated films without AI video generation.

[![CI](https://github.com/AhhmedLM/cineforge/actions/workflows/ci.yml/badge.svg)](https://github.com/AhhmedLM/cineforge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)

CineForge has **no GUI by design**. It is built from the ground up for **AI coding/creative agents** and automated pipelines via a clean **CLI**, **YAML/JSON manifests**, **Python SDK**, and a bundled **AI Agent Skill** ([`skills/cineforge/SKILL.md`](skills/cineforge/SKILL.md)).

---

## Key Capabilities

1. **3D Skeleton & Pose Studio (`cineforge.pose3d`)**
   - Articulated 25-joint 3D humanoid skeleton with FK joint overrides, 2-bone analytical IK + FABRIK, foot ground-locking, body proportion profiles (`adult`, `heroic`, `child`, `tall_slim`, `bulky`, `stylized`), and multi-character staging.
   - Analytical headless 3D renderer producing all four `image_gen` reference passes in milliseconds on pure CPU:
     - **Mannequin (`mannequin.png`)** — directional studio-shaded 3D clay doll + perspective ground grid (ideal for multimodal `image_gen` models).
     - **OpenPose (`openpose.png`)** — color-coded skeletal overlay for ControlNet / pose conditioning.
     - **Depth & Normal (`depth.png`, `normal.png`)** — camera-space 3D geometry maps usable by both `image_gen` and CineForge's 3D lighting pass.
     - **Silhouette (`silhouette.png`)** — crisp silhouette with ground grid and eye-level horizon line.
   - **Auto-Rig Bridge (`rig.json`)** — projects the 3D skeleton directly into exact 2D pixel pivots, limb polygons, facial boxes, and ground-shadow ellipses.

2. **2.5D/3D Scene Compositor & 3D Lighting (`cineforge.scene3d`)**
   - Blender-free, lightweight multi-plane 3D camera parallax (`z_depth` sorting for background, characters, and foreground props).
   - **Hybrid Depth/Normal Synthesis** — works out-of-the-box via alpha SDF 3D inflation + 3D pose map fusion + luminance micro-relief, with pluggable support for external ONNX/ML Depth & Normal maps.
   - **True 3D Cinematic Lighting** — `ambient`, `directional`, `point` (with organic fBm fire/lantern flicker), `spot`, and linework-preserving Fresnel `rim` lights calibrated in **Kelvin** (`1800K`–`12000K`), plus projected cast shadows and volumetric light shafts.
   - CPU-first (`NumPy` + `OpenCV`) with optional `[gpu]` **ModernGL** GLSL shader acceleration.

3. **Custom Cinematic Library (`cineforge.cinema`)**
   - **Color Science**: Filmic **ACES** and **AgX** tone mapping, `.cube` 3D LUT trilinear interpolation, curated presets (`desert_warm`, `noir_teal_orange`, `moonlit_blue`, `painterly_neutral`), 3-way Lift/Gamma/Gain, 35mm optical halation, and luminance-weighted organic film grain.
   - **Lens Physics**: Optical vignette, band-limited organic handheld micro-drift, focus breathing, and optional depth-aware DoF (disabled by default to keep 1080p linework razor-sharp).
   - **Motion Physics**: Cubic Bézier easing, arbitrary keyframe timelines, second-order `SpringDamper` physics, and secondary-motion lag for cloaks/hair.

4. **Upgraded v7.0 2D Rigging, Audio & Visual QA (`cineforge.rig2d`, `cineforge.audio`, `cineforge.qa`)**
   - Multi-level bone hierarchy (`waist → torso → collar → head`, `shoulder → upper_arm → elbow → forearm`) with joint-cap seam healing and isolated-RGBA Moving-Least-Squares (MLS) 2D mesh deformation.
   - Subpixel ECC facial alignment (`< 0.2px` drift) + spring-damped 4/6-viseme phonetic lip-sync + natural eye blinks.
   - Memory-safe chunked overlap-add organic ambience generator, sidechain dialogue ducking, `-16 LUFS` FFmpeg mastering, `+faststart` MP4 muxing, and nonlinear multi-shot crossfade assembly.
   - Automated **Visual QA** generating 4/12-frame labeled `contact_sheet.png` and machine-readable `qa_report.json`.

---

## Architecture

```mermaid
flowchart LR
    AI["AI Agent (CLI / SDK / Skill)"] --> Pose["pose3d: 3D Skeleton & Camera"]
    Pose -->|"Mannequin / OpenPose / Depth / Silhouette"| ImgGen["Image Gen + Character Sheet"]
    Pose -->|"Auto-Rig Bridge (rig.json)"| Rig["rig2d: Hierarchical Rig + MLS Mesh + Visemes"]
    ImgGen -->|"Master-Split Layers"| Rig
    Rig --> Scene["scene3d: Hybrid Maps + 3D Lighting + Parallax"]
    Scene --> Cinema["cinema: ACES/AgX + LUTs + Halation/Grain + Lens"]
    Cinema --> Audio["audio: Ambience + Ducking + -16 LUFS + Editor"]
    Audio --> MP4["1080p@24fps H.264 CRF 15 (+faststart)"]
    MP4 --> QA["qa: Contact Sheet + Diagnostics JSON"]
```

---

## Installation

Requires Python 3.10+ and `ffmpeg` on `PATH`.

```bash
# Clone and install (CPU-ready out of the box)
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
# 1. List all built-in pose, camera, proportion, color, and ambience presets
cineforge presets

# 2. Render 3D Pose references + Auto-Rig JSON for Image Gen
cineforge pose examples/demo_pose.yaml --out-dir examples/output/pose

# 3. Generate synthetic demo Master-Split assets (or substitute your own image_gen outputs)
python examples/generate_demo_assets.py

# 4. Render a full 3D-relit rigged cinematic shot with automated Visual QA
cineforge render examples/demo_shot.yaml --out examples/output/demo_shot.mp4 --qa

# 5. Assemble multiple shots with crossfades and -16 LUFS mastering
cineforge assemble examples/demo_sequence.yaml --out examples/output/demo_film.mp4
```

---

## Quickstart (Python SDK)

```python
from cineforge import (
    Camera3DConfig,
    PoseCharacterSpec,
    PoseSceneConfig,
    render_pose_scene,
)

scene = PoseSceneConfig(
    camera=Camera3DConfig(preset="low_angle", width=1920, height=1080),
    characters=[
        PoseCharacterSpec(
            name="wanderer",
            preset="pointing",
            proportions="heroic",
            rotation_deg=(0.0, -15.0, 0.0),
            ik_targets={"r_wrist": {"target": [-0.45, 1.48, 0.55]}},
        )
    ],
)
outputs = render_pose_scene(scene, out_dir="out/pose_01")
print(outputs.saved_paths)
```

---

## نبذة سريعة بالعربية

**CineForge v7.0** هو محرك سينمائي مفتوح المصدر **بدون واجهة (Headless)** مصمم خصيصاً ليقوده الذكاء الاصطناعي عبر أوامر CLI وملفات YAML/JSON ومكتبة بايثون، لتحويل الصور الثابتة (بطريقة Master-Split) إلى مقاطع سينمائية بدقة `1080p@24fps` بدون الاعتماد على نماذج توليد الفيديو.

أبرز الميزات:
- **استوديو الهيكل العظمي ثلاثي الأبعاد (`pose3d`)**: يضع الـ AI الوضعية وزاوية الكاميرا ويستخرج تلقائياً صور **Mannequin** و **OpenPose** و **Depth/Normal** و **Silhouette** لإدخالها مع مرجع الشخصية في مولد الصور (`image_gen`)، مع استخراج تلقائي لملف إحداثيات الـ Rig ثنائي الأبعاد (`rig.json`).
- **المشهد والإضاءة ثلاثية الأبعاد (`scene3d`)**: كاميرا 3D حقيقية مع عمق الطبقات (Parallax) وإضاءة ثلاثية الأبعاد بدرجة حرارة Kelvin، وميض نار/فانوس، ظلال مسقطة، و Rim Light يحافظ على حدة خطوط الرسم.
- **المكتبة السينمائية المخصصة (`cinema`)**: تدرج ألوان Filmic ACES/AgX، دعم ملفات `.cube` LUTs، هالة ضوء (Halation)، تحبب فيلم عضوي، منحنيات حركة Bézier وفيزياء نوابض (Spring Physics).
- **فحص الجودة البصري الآلي (`qa`) ومهارة الـ AI**: يولّد لوحة فحص (`contact_sheet.png`) وتقرير JSON تلقائياً، ويأتي مع ملف مهارة جاهز للوكلاء في [`skills/cineforge/SKILL.md`](skills/cineforge/SKILL.md).

---

## License

Released under the [MIT License](LICENSE).
