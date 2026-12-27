# CineForge AI Agent Rules (MANDATORY — ZERO SLACKING)

Before producing ANY video, animation, shot manifest, pose timeline, or film in this repository, you **MUST** read and strictly obey [`skills/cineforge/SKILL.md`](skills/cineforge/SKILL.md) and its playbooks in [`skills/cineforge/references/`](skills/cineforge/references/).

## Non-Negotiable Enforcement Summary

1. **AUTONOMOUS EXECUTION (NO WAITING TO BE TOLD OBVIOUS STEPS)**:
   Whenever the user asks for running, walking, jumping, fighting, turning, or any full-body action, you MUST **automatically** execute Workflow B (`pose_timeline.yaml` with `cycle:` or 3D SLERP/IK → `cineforge animatic` → `cineforge pose-dedup --threshold 0.13 --fps-sample 12` → generate ALL unique Native RGBA poses → `cineforge sprite-align --ground-y <MEASURED_Y> --bg assets/bg_clean.png` → `cineforge validate --strict` → `cineforge render --validate --qa`).
2. **NO STATIC-CUTOUT SLIDING & NO LAZY 2-POSE / 4-POSE CYCLES**:
   - NEVER slide a single static PNG across the screen to fake locomotion.
   - A bipedal run/walk/sprint/jog/sneak cycle MUST have **>= 8 distinct unique poses** (full Left + Right 8-phase stride via `cycle: run|sprint|walk|jog|sneak`). Never cut poses to 2 or 4!
3. **ZERO FLOATING CHARACTERS (PIXEL-LOCKED GROUNDING)**:
   - Measure exact floor `ground_y` in pixels from `bg_clean.png` (ruler overlay script), pass `--ground-y` and `--bg` to `cineforge sprite-align`, visually verify `ground_check_overlay.png` (ZERO red `FLOAT` badges), and match `char.z_depth == bg_z_depth` (`1.0`) or `parallax: 0.0` whenever feet stand on the floor.
4. **SURGICAL NON-REGRESSION REPAIRS ONLY**:
   - When asked to fix a flaw, snapshot manifests first, visually diagnose ONE root cause via `pose_strip_qa.png` / `ground_check_overlay.png` / `contact_sheet.png`, fix ONLY the offending layer/pose, NEVER bypass CineForge with ad-hoc OpenCV/PIL pasting scripts, and verify before/after QA.
5. **NO REPETITIVE 3-SECOND STATIC SLIDESHOWS ON LARGE PROJECTS**:
   - For multi-shot / >6s projects, write `director_bible.md` FIRST, vary shot durations intentionally (`max/min >= 2.0`, mix `0.8-1.8s` impacts with `2.2-4.5s` action and `4.5-7.5s` establishing/tracking), keep >= 60% of character shots truly animated, never repeat consecutive framing/camera zooms, and assemble via `cineforge assemble` with `color_lock` + `loudnorm_mode: two_pass`.
6. **STRICT PREFLIGHT GATE**:
   Every pose, shot, and sequence manifest MUST pass `cineforge validate <manifest> --strict` (exit code `0`) before final delivery.
7. **SONIFORGE AUDIO & FOLEY PAIRING (WHEN AVAILABLE / FOR RICH SOUND DESIGN)**:
   When [**SoniForge**](https://github.com/AhhmedLM/soniforge) (`pip install cineforge[audio]`) is installed, NEVER rely on raw synthetic beeps or hand-guessed footstep timestamps! Run `cineforge audio-spot shot.yaml --out work/audio_manifest.yaml` (or use inline `audio.soundscape`, `audio.room_preset`, `audio.voice_fx`, and `foley_events[].sfx` with round-robin `variation:` indices), validate with `soniforge validate --strict`, and inspect `audio_qa_sheet.png` alongside `contact_sheet.png`.
