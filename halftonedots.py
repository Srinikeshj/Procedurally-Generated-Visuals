"""
Chromatic Halftone & Edge-Reactive Noise Processor
Designed as an importable module using only NumPy and Pillow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
from PIL import Image, ImageFilter


# ==============================================================================
# Configuration / Dial-In Parameters
# ==============================================================================

# Dots info
DOT_SCALE: float = 50.0              # Number of dot tiles across the normalized UV span
DOT_BASE_RADIUS: float = 1.41421356  # ~sqrt(2), matching shader reference
DOT_NOISE_MODULATION: float = 0.50   # How strongly noise shrinks/modulates dot radius
DOT_SOFTNESS: float = 0.08           # Anti-aliased edge transition width (smoothstep)
DOT_INVERT: bool = False             # True = bright dots on dark; False = dark/colored dots on light

# Chromatic shift (R, G, B tile offset in UV units)
CHROMA_SHIFT_XY: Tuple[float, float] = (0.0, 1.7)
CHROMA_STRENGTH: float = 1.0         # Multiplier for R/B channel offset

# Noise (Perlin 2D)
NOISE_SCALE: float = 0.05            # Spatial frequency of Perlin noise on tile/pixel coords
NOISE_TIME: float = 0.0              # Optional phase/time offset for animated/procedural variation
NOISE_SEED: int = 42                 # Seed for permutation table
NOISE_ABS: bool = True               # Match abs(noise) behavior from reference shader

# Edges, shadows & light response
EDGE_SENSITIVITY: float = 2.2        # Boosts noise & halftone response where colors/objects meet
EDGE_BLUR_RADIUS: float = 1.5        # Pre-blur radius (px) for clean edge/gradient detection
SHADOW_BOOST: float = 1.25           # Increases influence in darker / shadow areas
LIGHT_POS_NORM: Optional[Tuple[float, float]] = (0.35, 0.35)  # Normalized (x, y) in [0..1], or None
LIGHT_STRENGTH: float = 0.45         # How much directional/point falloff shapes shading

# Color, background & blur compositing
COLOR_BLEND: float = 0.85            # 0.0 = pure monochrome/chromatic dots, 1.0 = strongly tinted by source
SHADOW_TINT_STRENGTH: float = 0.35   # Blends darkened source color into shadow/edge zones
FINAL_BLUR_RADIUS: float = 0.6       # Post-pass soft blur (px), 0.0 to disable
BACKGROUND_HEX: Optional[str] = "#04276B"  # Optional hex like "#face8d", or None to blend with source
TRANSPARENT_BACKGROUND: bool = False # True = keep background transparent without altering its color


@dataclass
class HalftoneConfig:
    """Optional dataclass wrapper if you prefer passing config objects when importing."""
    dot_scale: float = DOT_SCALE
    dot_base_radius: float = DOT_BASE_RADIUS
    dot_noise_modulation: float = DOT_NOISE_MODULATION
    dot_softness: float = DOT_SOFTNESS
    dot_invert: bool = DOT_INVERT

    chroma_shift_xy: Tuple[float, float] = CHROMA_SHIFT_XY
    chroma_strength: float = CHROMA_STRENGTH

    noise_scale: float = NOISE_SCALE
    noise_time: float = NOISE_TIME
    noise_seed: int = NOISE_SEED
    noise_abs: bool = NOISE_ABS

    edge_sensitivity: float = EDGE_SENSITIVITY
    edge_blur_radius: float = EDGE_BLUR_RADIUS
    shadow_boost: float = SHADOW_BOOST
    light_pos_norm: Optional[Tuple[float, float]] = LIGHT_POS_NORM
    light_strength: float = LIGHT_STRENGTH

    color_blend: float = COLOR_BLEND
    shadow_tint_strength: float = SHADOW_TINT_STRENGTH
    final_blur_radius: float = FINAL_BLUR_RADIUS
    background_hex: Optional[str] = BACKGROUND_HEX
    transparent_background: bool = TRANSPARENT_BACKGROUND


# ==============================================================================
# Perlin 2D Noise (Vectorized NumPy)
# ==============================================================================

def _fade(t: np.ndarray) -> np.ndarray:
    """Quintic interpolation curve: 6t^5 - 15t^4 + 10t^3."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


def _build_perm_table(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.arange(256, dtype=np.int32)
    rng.shuffle(p)
    return np.concatenate([p, p])


def perlin_noise_2d(
    x: np.ndarray,
    y: np.ndarray,
    seed: int = NOISE_SEED,
    phase: float = 0.0,
) -> np.ndarray:
    """
    Evaluate 2D Perlin noise on arbitrary-shaped NumPy arrays `x` and `y`.
    Returns values roughly in [-1, 1].
    """
    perm = _build_perm_table(seed)

    # Shift coordinates smoothly with optional phase ("time")
    xs = x + phase * 0.73
    ys = y + phase * 1.19

    xi = np.floor(xs).astype(np.int32) & 255
    yi = np.floor(ys).astype(np.int32) & 255

    xf = xs - np.floor(xs)
    yf = ys - np.floor(ys)

    u = _fade(xf)
    v = _fade(yf)

    # 8 gradient directions
    grads = np.array([
        [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0],
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
    ], dtype=np.float32)

    aa = perm[perm[xi] + yi] & 7
    ab = perm[perm[xi] + yi + 1] & 7
    ba = perm[perm[xi + 1] + yi] & 7
    bb = perm[perm[xi + 1] + yi + 1] & 7

    g_aa = grads[aa]
    g_ab = grads[ab]
    g_ba = grads[ba]
    g_bb = grads[bb]

    d_aa = g_aa[..., 0] * xf + g_aa[..., 1] * yf
    d_ba = g_ba[..., 0] * (xf - 1.0) + g_ba[..., 1] * yf
    d_ab = g_ab[..., 0] * xf + g_ab[..., 1] * (yf - 1.0)
    d_bb = g_bb[..., 0] * (xf - 1.0) + g_bb[..., 1] * (yf - 1.0)

    x1 = _lerp(d_aa, d_ba, u)
    x2 = _lerp(d_ab, d_bb, u)
    return _lerp(x1, x2, v)


# ==============================================================================
# Image Analysis: Edges, Shadows & Light Map
# ==============================================================================

def _hex_to_rgb01(hex_str: str) -> np.ndarray:
    h = hex_str.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected 6-digit hex color, got: {hex_str!r}")
    return np.array(
        [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)],
        dtype=np.float32,
    ) / 255.0


def _compute_edge_and_shadow_masks(
    rgb: np.ndarray,
    edge_blur_radius: float,
    shadow_boost: float,
    light_pos_norm: Optional[Tuple[float, float]],
    light_strength: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes full-resolution maps in [0..1+]:
      - edge_mask: high where RGB colors or brightness collide/change
      - shadow_mask: higher in darker areas and away from optional light source
      - light_map: shading factor influenced by `light_pos_norm`
    """
    h, w, _ = rgb.shape

    if edge_blur_radius > 0.0:
        smooth_img = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius=edge_blur_radius)
        )
        smooth_rgb = np.asarray(smooth_img, dtype=np.float32) / 255.0
    else:
        smooth_rgb = rgb

    # Color-space gradient (captures boundaries even between same-luminance colors)
    gy_rgb, gx_rgb = np.gradient(smooth_rgb, axis=(0, 1))
    color_grad = np.sqrt(np.sum(gx_rgb ** 2 + gy_rgb ** 2, axis=-1))

    # Luminance & shadow mask
    luma = 0.2126 * smooth_rgb[..., 0] + 0.7152 * smooth_rgb[..., 1] + 0.0722 * smooth_rgb[..., 2]
    shadow_mask = np.clip(1.0 - luma, 0.0, 1.0) ** shadow_boost

    # Optional 2D light source falloff (0..1 across image)
    if light_pos_norm is not None and light_strength > 0.0:
        lx, ly = light_pos_norm
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u_x = xx / max(w - 1, 1)
        u_y = yy / max(h - 1, 1)
        dist = np.sqrt((u_x - lx) ** 2 + (u_y - ly) ** 2)
        # Brighter closer to light; darker/more shadowed further away
        light_map = np.clip(1.0 - dist * 1.15, 0.0, 1.0)
        shadow_mask = np.clip(shadow_mask + (1.0 - light_map) * light_strength, 0.0, 1.5)
    else:
        light_map = np.clip(luma, 0.0, 1.0)

    # Normalize edge_mask cleanly
    p99 = np.percentile(color_grad, 99.0)
    denom = max(float(p99), 1e-5)
    edge_mask = np.clip(color_grad / denom, 0.0, 2.0)

    return edge_mask, shadow_mask, light_map


def _compute_background_alpha(
    rgb: np.ndarray,
    src_alpha: Optional[np.ndarray],
    edge_mask: np.ndarray,
    shadow_mask: np.ndarray,
    dots_rgb: np.ndarray,
) -> np.ndarray:
    """
    Computes an alpha channel in [0..1] where uniform background areas become
    transparent (0.0) while keeping foreground/edges/shadows/dots visible.
    """
    h, w, _ = rgb.shape

    # Sample border pixels to estimate dominant background color
    top_row = rgb[0, :, :]
    bot_row = rgb[h - 1, :, :]
    left_col = rgb[:, 0, :]
    right_col = rgb[:, w - 1, :]
    border_samples = np.concatenate([top_row, bot_row, left_col, right_col], axis=0)
    bg_color = np.median(border_samples, axis=0)

    # Distance from estimated background color
    color_diff = np.linalg.norm(rgb - bg_color[None, None, :], axis=-1)

    # Foreground is high when color differs from border background, edges exist, or shadows/dots are strong
    fg_from_color = _smoothstep(0.06, 0.22, color_diff)
    fg_from_edges = _smoothstep(0.05, 0.35, edge_mask)
    fg_from_shadows = _smoothstep(0.35, 0.85, shadow_mask)
    dot_intensity = np.mean(dots_rgb, axis=-1) if not DOT_INVERT else (1.0 - np.mean(dots_rgb, axis=-1))
    fg_from_dots = np.clip(dot_intensity * 0.45, 0.0, 1.0)

    alpha = np.clip(
        np.maximum.reduce([fg_from_color, fg_from_edges, fg_from_shadows]) * 0.85 + fg_from_dots * 0.35,
        0.0,
        1.0,
    )

    # Smooth alpha slightly to avoid jagged cutouts
    alpha_img = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=1.0)
    )
    alpha = np.asarray(alpha_img, dtype=np.float32) / 255.0

    if src_alpha is not None:
        alpha = np.minimum(alpha, src_alpha)

    return alpha


# ==============================================================================
# Core Halftone & Chromatic Dot Generator
# ==============================================================================

def _smoothstep(edge0: np.ndarray | float, edge1: np.ndarray | float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _channel_dot_field(
    uv_x: np.ndarray,
    uv_y: np.ndarray,
    focus_weight: np.ndarray,
    cfg: HalftoneConfig,
) -> np.ndarray:
    """
    Evaluates tiled halftone circle values on `uv_x`, `uv_y`, modulated by
    Perlin noise concentrated around edges/shadows (`focus_weight`).
    """
    cell_x = np.floor(uv_x)
    cell_y = np.floor(uv_y)

    frac_x = uv_x - cell_x
    frac_y = uv_y - cell_y

    n = perlin_noise_2d(
        cell_x * cfg.noise_scale,
        cell_y * cfg.noise_scale,
        seed=cfg.noise_seed,
        phase=cfg.noise_time,
    )
    if cfg.noise_abs:
        n = np.abs(n)

    # Concentrate noise effect where edges / shadows collide
    effective_n = n * focus_weight
    radius = cfg.dot_base_radius * np.maximum(0.05, 1.0 - effective_n * cfg.dot_noise_modulation)

    dist_from_center = np.sqrt((frac_x - 0.5) ** 2 + (frac_y - 0.5) ** 2) * 2.0
    val = _smoothstep(radius, radius + cfg.dot_softness, dist_from_center)

    return 1.0 - val if cfg.dot_invert else val


def apply_chromatic_halftone(
    image: Image.Image | str,
    config: Optional[HalftoneConfig] = None,
) -> Image.Image:
    """
    Apply procedural chromatic halftone dots, edge/shadow-focused Perlin noise,
    and source-color shading to an image at full resolution.

    Args:
        image: PIL Image or path to an image file.
        config: Optional HalftoneConfig instance; defaults to module-level constants.

    Returns:
        Resulting PIL Image in RGB mode (or RGBA mode when `transparent_background=True`)
        at the original image's resolution.
    """
    cfg = config or HalftoneConfig()

    if isinstance(image, str):
        raw_img = Image.open(image)
    else:
        raw_img = image

    src_alpha: Optional[np.ndarray] = None
    if raw_img.mode in ("RGBA", "LA") or ("transparency" in raw_img.info):
        rgba_img = raw_img.convert("RGBA")
        rgba_arr = np.asarray(rgba_img, dtype=np.float32) / 255.0
        rgb = rgba_arr[..., :3]
        src_alpha = rgba_arr[..., 3]
    else:
        rgb = np.asarray(raw_img.convert("RGB"), dtype=np.float32) / 255.0

    h, w, _ = rgb.shape

    # Aspect-corrected normalized UV coordinates centered at (0, 0)
    aspect = w / max(h, 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx / max(w - 1, 1) - 0.5) * aspect
    v = (yy / max(h - 1, 1) - 0.5)

    uv_x = u * cfg.dot_scale
    uv_y = v * cfg.dot_scale

    # Edge, shadow, and light maps
    edge_mask, shadow_mask, light_map = _compute_edge_and_shadow_masks(
        rgb=rgb,
        edge_blur_radius=cfg.edge_blur_radius,
        shadow_boost=cfg.shadow_boost,
        light_pos_norm=cfg.light_pos_norm,
        light_strength=cfg.light_strength,
    )

    # Stronger where colors/objects collide (edges) or fall into shadow
    focus_weight = np.clip(
        0.25 + edge_mask * cfg.edge_sensitivity + shadow_mask * 0.8,
        0.0,
        3.0,
    )

    sx = cfg.chroma_shift_xy[0] * cfg.chroma_strength
    sy = cfg.chroma_shift_xy[1] * cfg.chroma_strength

    r_dot = _channel_dot_field(uv_x - sx, uv_y - sy, focus_weight, cfg)
    g_dot = _channel_dot_field(uv_x, uv_y, focus_weight, cfg)
    b_dot = _channel_dot_field(uv_x + sx, uv_y + sy, focus_weight, cfg)

    dots_rgb = np.stack([r_dot, g_dot, b_dot], axis=-1)

    # React to original photo colors + shading/edges
    shaded_base = rgb * np.clip(0.55 + 0.55 * light_map[..., None] - 0.25 * edge_mask[..., None], 0.15, 1.35)
    shadow_tint = rgb * np.clip(1.0 - cfg.shadow_tint_strength * shadow_mask[..., None], 0.2, 1.0)

    # Combine dots with base image colors
    colored_dots = dots_rgb * (1.0 - cfg.color_blend) + (dots_rgb * shaded_base) * cfg.color_blend
    out = np.clip(colored_dots * 0.75 + shadow_tint * 0.25, 0.0, 1.0)

    if cfg.transparent_background:
        alpha = _compute_background_alpha(
            rgb=rgb,
            src_alpha=src_alpha,
            edge_mask=edge_mask,
            shadow_mask=shadow_mask,
            dots_rgb=dots_rgb,
        )
        # Preserve original background RGB without tinting/altering its color
        bg_mask_weight = 1.0 - alpha[..., None]
        final_rgb = out * alpha[..., None] + rgb * bg_mask_weight
        rgba_out = np.concatenate([final_rgb, alpha[..., None]], axis=-1)
        out_img = Image.fromarray(np.clip(rgba_out * 255.0, 0, 255).astype(np.uint8), mode="RGBA")
    else:
        if cfg.background_hex is not None:
            bg = _hex_to_rgb01(cfg.background_hex)
            # Blend background gently into bright/open dot areas
            mask_bg = np.clip(np.mean(dots_rgb, axis=-1, keepdims=True) * 0.35, 0.0, 0.65)
            out = out * (1.0 - mask_bg) + bg * mask_bg

        out_img = Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    if cfg.final_blur_radius > 0.0:
        out_img = out_img.filter(ImageFilter.GaussianBlur(radius=cfg.final_blur_radius))

    return out_img


# ==============================================================================
# Example Usage
# ==============================================================================

# Update configuration values as needed
DOT_SCALE = 100.0              # Adjust for number of dots
DOT_BASE_RADIUS = 0.8          # Size of each dot
COLOR_BLEND = 0.95
CHROMA_SHIFT_XY = (0.1, 0.1)
EDGE_SENSITIVITY = 10.0
SHADOW_BOOST = 1.5
NOISE_SCALE = 0.04
DOT_NOISE_MODULATION = 0.2
FINAL_BLUR_RADIUS = 0.1        # No blur for sharper details
TRANSPARENT_BACKGROUND = False  # Set True for transparent background with untouched bg color

# Run apply_chromatic_halftone with new config
if __name__ == "__main__":
    sample = Image.open("base_image.png")  # Use your actual image path
    result = apply_chromatic_halftone(sample)
    result.save("output_chromatic_halftone.png")
    print("Saved output_chromatic_halftone.png")