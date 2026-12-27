"""Optional ModernGL GPU shader backend for 3D relighting with automatic CPU fallback."""

from __future__ import annotations

import numpy as np

from ..core.types import LightSpec
from .lighting import flicker_factor, kelvin_to_rgb, relight_layer

_VERTEX_SHADER = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_albedo;
uniform sampler2D u_normal;
uniform sampler2D u_depth;
uniform int u_num_lights;
uniform int u_light_kind[8];
uniform vec3 u_light_color[8];
uniform vec3 u_light_vec[8];
uniform float u_light_intensity[8];
uniform float u_light_radius[8];
uniform float u_strength;
uniform float u_aspect;

in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec3 albedo = texture(u_albedo, uv).rgb;
    vec3 n = normalize(texture(u_normal, uv).rgb * 2.0 - 1.0);
    float depth = texture(u_depth, uv).r;

    vec3 diff = vec3(0.0);
    vec3 rim_acc = vec3(0.0);
    bool has_amb = false;

    for (int i = 0; i < 8; i++) {
        if (i >= u_num_lights) break;
        int kind = u_light_kind[i];
        vec3 col = u_light_color[i] * u_light_intensity[i];
        if (kind == 0) {
            has_amb = true;
            float hemi = 0.8 + 0.2 * clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
            diff += col * hemi;
        } else if (kind == 1) {
            vec3 ld = normalize(u_light_vec[i]);
            float wrap = clamp((dot(n, ld) + 0.28) / 1.28, 0.0, 1.0);
            diff += col * wrap;
        } else if (kind == 2) {
            vec3 lv = u_light_vec[i];
            vec3 d = vec3((lv.x - uv.x) * u_aspect, -(lv.y - uv.y), lv.z - depth * 0.45);
            float dist = length(d) + 1e-5;
            float wrap = clamp((dot(n, d / dist) + 0.25) / 1.25, 0.0, 1.0);
            float atten = 1.0 / (1.0 + pow(dist / max(0.08, u_light_radius[i]), 2.0));
            diff += col * (wrap * atten);
        } else if (kind == 3) {
            vec3 ld = normalize(u_light_vec[i]);
            float fresnel = pow(clamp(1.0 - clamp(n.z, 0.0, 1.0), 0.0, 1.0), 2.6);
            float gate = clamp(n.x * ld.x + n.y * ld.y + 0.35, 0.0, 1.0);
            rim_acc += col * (fresnel * gate * 1.15);
        }
    }
    if (!has_amb) diff += vec3(0.24);
    vec3 lit = albedo * diff + rim_acc * (0.45 + 0.55 * albedo);
    vec3 out_col = mix(albedo, lit, clamp(u_strength, 0.0, 1.0));
    fragColor = vec4(clamp(out_col, 0.0, 1.0), 1.0);
}
"""


def is_gpu_available() -> bool:
    """Return True if ModernGL is installed and can create a headless standalone context."""
    try:
        import moderngl  # type: ignore[import-not-found]

        ctx = moderngl.create_standalone_context()
        ctx.release()
        return True
    except Exception:
        return False


class GPUContext:
    """Optional ModernGL shader accelerator with seamless CPU fallback."""

    def __init__(self, width: int, height: int, prefer_gpu: bool = False) -> None:
        self.width = width
        self.height = height
        self.active = False
        self._ctx = None
        self._prog = None
        self._vao = None
        self._fbo = None

        if prefer_gpu:
            try:
                import moderngl  # type: ignore[import-not-found]

                self._ctx = moderngl.create_standalone_context()
                self._prog = self._ctx.program(
                    vertex_shader=_VERTEX_SHADER,
                    fragment_shader=_FRAGMENT_SHADER,
                )
                quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
                vbo = self._ctx.buffer(quad.tobytes())
                self._vao = self._ctx.simple_vertex_array(self._prog, vbo, "in_pos")
                self._fbo = self._ctx.simple_framebuffer((width, height), components=4)
                self.active = True
            except Exception:
                self.active = False

    def relight(
        self,
        bgr: np.ndarray,
        normals: np.ndarray,
        depth: np.ndarray,
        lights: list[LightSpec],
        t: float = 0.0,
        alpha: np.ndarray | None = None,
        strength: float = 1.0,
        prop_anchors: dict | None = None,
    ) -> np.ndarray:
        """Relight via ModernGL if active and compatible, otherwise execute vectorized CPU lighting."""
        needs_cpu = (
            not self.active
            or len(lights) > 8
            or any(
                lt.kind.lower() == "spot"
                or lt.portal_quad is not None
                or lt.sweep_anchor is not None
                or (lt.kind.lower() == "rim" and lt.rim_preserve_lines)
                for lt in lights
            )
        )
        if needs_cpu:
            return relight_layer(
                bgr,
                normals,
                depth,
                lights,
                t=t,
                alpha=alpha,
                strength=strength,
                prop_anchors=prop_anchors,
            )

        assert self._ctx is not None and self._prog is not None and self._vao is not None and self._fbo is not None
        h, w = bgr.shape[:2]
        if w != self.width or h != self.height:
            return relight_layer(
                bgr,
                normals,
                depth,
                lights,
                t=t,
                alpha=alpha,
                strength=strength,
                prop_anchors=prop_anchors,
            )

        rgb = bgr[:, :, ::-1].copy()
        n_u8 = np.clip((normals * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        d_u8 = np.clip(depth * 255.0, 0, 255).astype(np.uint8)

        tex_a = self._ctx.texture((w, h), 3, rgb.tobytes())
        tex_n = self._ctx.texture((w, h), 3, n_u8.tobytes())
        tex_d = self._ctx.texture((w, h), 1, d_u8.tobytes())
        tex_a.use(0)
        tex_n.use(1)
        tex_d.use(2)

        kind_map = {"ambient": 0, "directional": 1, "point": 2, "rim": 3}
        kinds = [0] * 8
        colors = [(0.0, 0.0, 0.0)] * 8
        vecs = [(0.0, 0.0, 1.0)] * 8
        intens = [0.0] * 8
        rads = [0.8] * 8

        for i, lt in enumerate(lights[:8]):
            kinds[i] = kind_map.get(lt.kind.lower(), 1)
            rgb_c = lt.color_rgb if lt.color_rgb is not None else kelvin_to_rgb(lt.color_kelvin or 5600.0)
            colors[i] = rgb_c
            vecs[i] = lt.position if lt.kind.lower() == "point" else lt.direction
            intens[i] = float(lt.intensity) * flicker_factor(t, lt.flicker_amp, lt.flicker_hz, lt.flicker_seed)
            rads[i] = float(lt.radius)

        self._prog["u_albedo"].value = 0
        self._prog["u_normal"].value = 1
        self._prog["u_depth"].value = 2
        self._prog["u_num_lights"].value = len(lights)
        self._prog["u_light_kind"].value = kinds
        self._prog["u_light_color"].value = colors
        self._prog["u_light_vec"].value = vecs
        self._prog["u_light_intensity"].value = intens
        self._prog["u_light_radius"].value = rads
        self._prog["u_strength"].value = float(strength)
        self._prog["u_aspect"].value = float(w) / max(1.0, float(h))

        self._fbo.use()
        self._ctx.clear(0.0, 0.0, 0.0, 1.0)
        self._vao.render(mode=5)  # TRIANGLE_STRIP
        raw = self._fbo.read(components=3)
        tex_a.release()
        tex_n.release()
        tex_d.release()

        out_rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))[::-1]
        return out_rgb[:, :, ::-1].copy()

    def release(self) -> None:
        if self._ctx is not None:
            self._ctx.release()
            self._ctx = None
            self.active = False
