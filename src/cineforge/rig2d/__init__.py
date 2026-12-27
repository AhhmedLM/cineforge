"""Upgraded v8.0 2D Hierarchical Rigging, MLS Mesh Deformation, Phonetic Facial Rig, and Pose-Map Sprite Alignment."""

from .face import FacialRig, PhoneticCurves, analyze_phonetic_curves, blend_visemes
from .hierarchy import HierarchicalCharacterRig
from .mesh_deform import apply_sway_deform, deform_rgba_mls
from .sprite_align import (
    SpriteAlignResult,
    align_sprites_to_pose_map,
    apply_contact_socket,
    build_ground_check_overlay,
    build_pose_qa_strip,
    clean_sprite_alpha,
    measure_sprite_anchors,
)

__all__ = [
    "FacialRig",
    "HierarchicalCharacterRig",
    "PhoneticCurves",
    "SpriteAlignResult",
    "align_sprites_to_pose_map",
    "analyze_phonetic_curves",
    "apply_contact_socket",
    "apply_sway_deform",
    "blend_visemes",
    "build_ground_check_overlay",
    "build_pose_qa_strip",
    "clean_sprite_alpha",
    "deform_rgba_mls",
    "measure_sprite_anchors",
]
