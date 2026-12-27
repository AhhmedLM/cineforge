"""Audio synthesis, multi-track mixing with Foley & ducking, -16 LUFS mastering, and sequence editing."""

from .ambience import AMBIENCE_PRESETS, generate_ambience_wav, synthesize_ambience_array
from .editor import AssemblyResult, assemble_sequence
from .mixer import (
    AudioDiagnostics,
    analyze_audio_dynamics,
    apply_soft_knee_compressor,
    assert_finite_audio,
    load_wav_mono,
    mix_audio_tracks,
    mux_video_and_audio,
    write_wav_pcm16,
)
from .soniforge_bridge import (
    get_soniforge_presets,
    get_soniforge_version,
    is_soniforge_available,
    spot_cineforge_audio,
    uses_soniforge_features,
)

__all__ = [
    "AMBIENCE_PRESETS",
    "AssemblyResult",
    "AudioDiagnostics",
    "analyze_audio_dynamics",
    "apply_soft_knee_compressor",
    "assemble_sequence",
    "assert_finite_audio",
    "generate_ambience_wav",
    "get_soniforge_presets",
    "get_soniforge_version",
    "is_soniforge_available",
    "load_wav_mono",
    "mix_audio_tracks",
    "mux_video_and_audio",
    "spot_cineforge_audio",
    "synthesize_ambience_array",
    "uses_soniforge_features",
    "write_wav_pcm16",
]
