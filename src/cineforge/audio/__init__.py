"""Audio synthesis, multi-track mixing with ducking, -16 LUFS mastering, and sequence editing."""

from .ambience import AMBIENCE_PRESETS, generate_ambience_wav, synthesize_ambience_array
from .editor import AssemblyResult, assemble_sequence
from .mixer import mix_audio_tracks, mux_video_and_audio, write_wav_pcm16

__all__ = [
    "AMBIENCE_PRESETS",
    "AssemblyResult",
    "assemble_sequence",
    "generate_ambience_wav",
    "mix_audio_tracks",
    "mux_video_and_audio",
    "synthesize_ambience_array",
    "write_wav_pcm16",
]
