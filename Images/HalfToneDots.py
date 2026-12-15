"""
Chromatic Halftone, Weighted Voronoi Stippling & Noise-Modulated Edge Overlay
NumPy + Pillow only. Import `apply_chromatic_halftone` or run as a script.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass
class HalftoneConfig:
    # Dot grid (chromatic halftone on edges)
    dot_scale: float = 100.0              # dot tiles across the short image axis
    dot_softness: float = 0.10            # anti-aliasing width of each dot
    ambient_radius: float = 0.12          # small dot size in non-edge areas (keeps solids clean)
    edge_radius: float = 1.25             # dot radius at full edge focus

    # Chromatic split (R/B tile offset, in tiles)
    chroma_shift: Tuple[float, float] = (0.0, 1.7)

    # Noise (Perlin, per tile) — kept subtle inside flat regions like the cube
    noise_scale: float = 0.05
    noise_seed: int = 42
    noise_amount: float = 1.3             # how strongly noise varies dot size near edges
    interior_noise_damping: float = 0.85  # 0..1: suppresses static noise on flat cube faces

    # Organic clustering (large-scale Perlin + per-dot randomness)
    cluster_scale: float = 0.12
    cluster_octaves: int = 3
    min_density: float = 0.15             # lower = fewer random dots in flat/solid areas
    edge_density_keep: float = 0.90       # how strongly edges keep dots
    size_variation: float = 0.35
    cluster_size_effect: float = 0.45
    jitter: float = 0.35

    # Edge focus
    edge_blur: float = 1.5                # pre-blur (px) for clean gradients
    edge_spread: float = 15.0              # px the edge influence bleeds outward
    edge_gain: float = 1.35               # >1 strengthens the focus band
    edge_threshold: float = 0.08          # ignores weak background/interior micro-gradients

    # Noise-modulated stipple / Voronoi overlay around edges & cube (smaller & tunable)
    enable_stipple_overlay: bool = True
    overlay_strength: float = 0.45        # overall blend strength of the stipple overlay (0..1)
    overlay_scale: float = 0.035          # noise frequency modulating where the halo reaches
    overlay_spread: float = 10.0          # base pixel reach around edges before noise modulation
    overlay_dot_radius: float = 1.6       # circle radius (px) in the stipple overlay
    overlay_density: float = 0.35         # base density of stipple points in active halo zones
    overlay_voronoi_iters: int = 2        # weighted Voronoi (Lloyd) relaxation iterations
    overlay_seed: int = 1337

    # Look
    flat_dot_strength: float = 0.02       # low value prevents static noise on solid/cube surfaces
    highlight: float = 0.85               # brightening of dots near edges
    brightness: float = 1.0               # global multiplier on the source colors


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / np.maximum(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blur(arr: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur a float array in [0,1] (HxW or HxWx3)."""
    if radius <= 0:
        return arr
    img = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(img, dtype=np.float32) / 255.0


_GRADS = np.array(
    [[1, 1], [-1, 1], [1, -1], [-1, -1],
     [1, 0], [-1, 0], [0, 1], [0, -1]],
    dtype=np.float32,
)


def perlin_noise_2d(x: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """Vectorized 2D Perlin noise, roughly in [-1, 1]."""
    p = np.random.default_rng(seed).permutation(256).astype(np.int32)
    perm = np.concatenate([p, p])

    xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    xf, yf = x - xi, y - yi
    xi, yi = xi & 255, yi & 255

    def fade(t):
        return t * t * t * (t * (t * 6 - 15) + 10)

    def corner(ix, iy, dx, dy):
        g = _GRADS[perm[perm[ix] + iy] & 7]
        return g[..., 0] * dx + g[..., 1] * dy

    u, v = fade(xf), fade(yf)
    top = corner(xi, yi, xf, yf) * (1 - u) + corner(xi + 1, yi, xf - 1, yf) * u
    bot = corner(xi, yi + 1, xf, yf - 1) * (1 - u) + corner(xi + 1, yi + 1, xf - 1, yf - 1) * u
    return top * (1 - v) + bot * v


def _hash01(ix: np.ndarray, iy: np.ndarray, salt: int) -> np.ndarray:
    """Deterministic per-tile random value in [0, 1]."""
    n = (
        ix.astype(np.uint32) * np.uint32(374761393)
        + iy.astype(np.uint32) * np.uint32(668265263)
        + np.uint32((salt * 1013904223) & 0xFFFFFFFF)
    )
    n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
    n = n ^ (n >> np.uint32(16))
    return n.astype(np.float32) / 4294967295.0


def _fbm01(x: np.ndarray, y: np.ndarray, octaves: int, seed: int) -> np.ndarray:
    """Layered Perlin noise remapped to ~[0, 1]."""
    total, amp, freq, norm = 0.0, 1.0, 1.0, 0.0
    for i in range(octaves):
        total = total + amp * perlin_noise_2d(x * freq, y * freq, seed + 17 * i)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return np.clip(0.5 + 0.9 * total / norm, 0.0, 1.0)


# ------------------------------------------------------------------------------
# Edge focus + Weighted Voronoi Stipple Overlay
# ------------------------------------------------------------------------------
def _edge_focus(rgb: np.ndarray, cfg: HalftoneConfig) -> np.ndarray:
    """Soft 0..1 map that is high on and near color/brightness edges."""
    gy, gx = np.gradient(_blur(rgb, cfg.edge_blur), axis=(0, 1))
    grad = np.sqrt((gx ** 2 + gy ** 2).sum(-1))
    norm_grad = np.clip(grad / max(np.percentile(grad, 99.5), 1e-5), 0, 1)
    edge = _smoothstep(cfg.edge_threshold, 1.0, norm_grad)

    spread = _blur(edge, cfg.edge_spread)
    spread /= max(spread.max(), 1e-5)
    return np.clip(np.maximum(edge, spread) * cfg.edge_gain, 0, 1)


def _noise_modulated_halo(rgb: np.ndarray, focus: np.ndarray, cfg: HalftoneConfig) -> np.ndarray:
    """
    Creates a compact, non-uniform halo around edges/cube modulated by 2D noise
    so the distance from the cube varies organically rather than forming a flat band.
    """
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Low-frequency noise controls how far the halo extends outward
    reach_noise = _fbm01(
        xx * cfg.overlay_scale,
        yy * cfg.overlay_scale,
        octaves=3,
        seed=cfg.overlay_seed,
    )
    # Use a scalar spread for GaussianBlur, then modulate the spread halo with noise
    base_spread = float(np.maximum(1.0, cfg.overlay_spread))
    halo = _blur(np.clip(focus, 0.0, 1.0), base_spread)
    halo /= max(float(halo.max()), 1e-5)

    # Stretch/shrink halo reach using noise so distance from the cube varies organically
    reach_factor = 0.25 + 1.15 * reach_noise
    modulated_halo = np.clip(halo * reach_factor, 0.0, 1.0)
    modulated_halo /= max(float(modulated_halo.max()), 1e-5)

    # Gate by noise so the halo breaks up into patchy stipple pockets
    pocket_noise = _fbm01(
        xx * (cfg.overlay_scale * 1.6),
        yy * (cfg.overlay_scale * 1.6),
        octaves=2,
        seed=cfg.overlay_seed + 59,
    )
    mask = modulated_halo * _smoothstep(0.35, 0.80, 0.55 * modulated_halo + 0.45 * pocket_noise)
    return np.clip(mask * cfg.overlay_strength, 0.0, 1.0)

def _weighted_voronoi_stipple(
    rgb: np.ndarray,
    halo_mask: np.ndarray,
    cfg: HalftoneConfig,
) -> np.ndarray:
    """
    Weighted Voronoi stippling (Lloyd relaxation on a stratified grid) in active
    edge/halo areas, rendered as circles using Pillow.
    """
    if not cfg.enable_stipple_overlay or cfg.overlay_strength <= 0.0:
        return rgb

    h, w, _ = rgb.shape
    rng = np.random.default_rng(cfg.overlay_seed + 901)

    # Stratified seed grid sized by overlay_dot_radius so dots stay compact
    step = max(3.0, cfg.overlay_dot_radius * 2.4)
    gx_vals = np.arange(step * 0.5, w, step, dtype=np.float32)
    gy_vals = np.arange(step * 0.5, h, step, dtype=np.float32)
    if len(gx_vals) == 0 or len(gy_vals) == 0:
        return rgb

    grid_x, grid_y = np.meshgrid(gx_vals, gy_vals)
    pts_x = grid_x.ravel() + rng.uniform(-0.4 * step, 0.4 * step, size=grid_x.size).astype(np.float32)
    pts_y = grid_y.ravel() + rng.uniform(-0.4 * step, 0.4 * step, size=grid_y.size).astype(np.float32)

    # Sample halo weight at initial points and keep only active halo candidates
    ix0 = np.clip(np.round(pts_x).astype(np.int32), 0, w - 1)
    iy0 = np.clip(np.round(pts_y).astype(np.int32), 0, h - 1)
    weights = halo_mask[iy0, ix0]

    keep_prob = np.clip(weights * (cfg.overlay_density / 0.35), 0.0, 1.0)
    active = rng.random(size=pts_x.shape[0], dtype=np.float32) < keep_prob
    pts_x = pts_x[active]
    pts_y = pts_y[active]
    if pts_x.size == 0:
        return rgb

    # Lightweight weighted Voronoi (Lloyd relaxation) over a local neighborhood
    local_r = max(2, int(np.ceil(step * 0.85)))
    for _ in range(max(0, cfg.overlay_voronoi_iters)):
        # Build a coarse weight map for fast centroid updates
        w_map = halo_mask
        new_x = np.empty_like(pts_x)
        new_y = np.empty_like(pts_y)

        for idx in range(pts_x.size):
            cx = int(np.clip(round(pts_x[idx]), 0, w - 1))
            cy = int(np.clip(round(pts_y[idx]), 0, h - 1))
            x0, x1 = max(0, cx - local_r), min(w, cx + local_r + 1)
            y0, y1 = max(0, cy - local_r), min(h, cy + local_r + 1)

            patch_w = w_map[y0:y1, x0:x1] + 1e-4
            px = np.arange(x0, x1, dtype=np.float32)[None, :]
            py = np.arange(y0, y1, dtype=np.float32)[:, None]

            total_w = float(patch_w.sum())
            new_x[idx] = float((px * patch_w).sum()) / total_w
            new_y[idx] = float((py * patch_w).sum()) / total_w

        pts_x, pts_y = new_x, new_y

    # Draw circular stipples with source colors onto an overlay canvas
    overlay_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay_img, "RGBA")

    for idx in range(pts_x.size):
        x = float(pts_x[idx])
        y = float(pts_y[idx])
        ix = int(np.clip(round(x), 0, w - 1))
        iy = int(np.clip(round(y), 0, h - 1))
        m_val = float(halo_mask[iy, ix])
        if m_val <= 0.02:
            continue

        r = max(0.6, cfg.overlay_dot_radius * (0.55 + 0.65 * m_val))
        src_c = np.clip(rgb[iy, ix] * cfg.brightness, 0.0, 1.0)
        # Subtle lift near edges while keeping original color identity
        dot_rgb = np.clip(src_c + (1.0 - src_c) * (0.25 * m_val), 0.0, 1.0)
        alpha_val = int(np.clip(m_val * 255.0, 0, 255))

        draw.ellipse(
            (x - r, y - r, x + r, y + r),
            fill=(
                int(round(dot_rgb[0] * 255)),
                int(round(dot_rgb[1] * 255)),
                int(round(dot_rgb[2] * 255)),
                alpha_val,
            ),
        )

    ov_arr = np.asarray(overlay_img, dtype=np.float32) / 255.0
    ov_a = ov_arr[..., 3:4]
    return np.clip(rgb * (1.0 - ov_a) + ov_arr[..., :3] * ov_a, 0.0, 1.0)


# ------------------------------------------------------------------------------
# Halftone dot coverage
# ------------------------------------------------------------------------------
def _dot_coverage(ux, uy, focus, cfg: HalftoneConfig) -> np.ndarray:
    """1 inside a dot, 0 outside. Size, density and position vary organically."""
    cx = np.floor(ux).astype(np.int32)
    cy = np.floor(uy).astype(np.int32)
    seed = cfg.noise_seed

    # Attenuate noise in low-focus regions so flat cube faces have minimal static noise
    focus_gate = _smoothstep(0.12, 0.65, focus)
    noise_att = (1.0 - cfg.interior_noise_damping) + cfg.interior_noise_damping * focus_gate

    detail = np.abs(perlin_noise_2d(cx * cfg.noise_scale, cy * cfg.noise_scale, seed)) * noise_att
    cluster = _fbm01(cx * cfg.cluster_scale, cy * cfg.cluster_scale, cfg.cluster_octaves, seed + 101)
    cluster = 0.5 + (cluster - 0.5) * noise_att

    r_keep, r_size, r_jx, r_jy = (_hash01(cx, cy, seed + k) for k in range(4))

    t = np.clip(focus * (0.4 + detail * cfg.noise_amount), 0, 1)
    radius = cfg.ambient_radius + (cfg.edge_radius - cfg.ambient_radius) * t
    radius = radius * (1 - cfg.cluster_size_effect / 2 + cfg.cluster_size_effect * cluster)
    radius = radius * (1 + cfg.size_variation * (2 * r_size - 1))
    radius = np.clip(radius, 0.02, 1.25)

    room = np.clip(1.25 - radius, 0, 1) * cfg.jitter * noise_att
    dx = (r_jx - 0.5) * room
    dy = (r_jy - 0.5) * room
    dist = np.hypot(ux - cx - 0.5 - dx, uy - cy - 0.5 - dy) * 2.0
    cov = 1.0 - _smoothstep(radius, radius + cfg.dot_softness, dist)

    density = cfg.min_density + (1 - cfg.min_density) * _smoothstep(0.25, 0.75, cluster)
    density = density + (1 - density) * np.clip(focus, 0, 1) * cfg.edge_density_keep
    return cov * (r_keep < density)


# ------------------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------------------
def apply_chromatic_halftone(
    image: Image.Image | str,
    config: Optional[HalftoneConfig] = None,
) -> Image.Image:
    """Return a halftoned & noise-stippled copy of `image` (RGB or RGBA)."""
    cfg = config or HalftoneConfig()
    img = Image.open(image) if isinstance(image, str) else image

    has_alpha = img.mode in ("RGBA", "LA") or "transparency" in img.info
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb, alpha = arr[..., :3], arr[..., 3]
    h, w, _ = rgb.shape

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ux = (xx / max(w - 1, 1) - 0.5) * (w / h) * cfg.dot_scale
    uy = (yy / max(h - 1, 1) - 0.5) * cfg.dot_scale

    focus = _edge_focus(rgb, cfg)

    sx, sy = cfg.chroma_shift
    cov = np.stack([
        _dot_coverage(ux - sx, uy - sy, focus, cfg),
        _dot_coverage(ux,      uy,      focus, cfg),
        _dot_coverage(ux + sx, uy + sy, focus, cfg),
    ], axis=-1)

    f = focus[..., None]
    out = np.clip(rgb * cfg.brightness, 0, 1)
    out = out * (1 - cfg.flat_dot_strength * cov * (1 - f))
    out = out + (1 - out) * (cfg.highlight * cov * f)
    out = np.clip(out, 0, 1)

    # Add noise-modulated weighted Voronoi stipple overlay around edges/cube
    halo_mask = _noise_modulated_halo(rgb, focus, cfg)
    out = _weighted_voronoi_stipple(out, halo_mask, cfg)

    if has_alpha:
        out = np.concatenate([out, alpha[..., None]], axis=-1)
    mode = "RGBA" if has_alpha else "RGB"
    return Image.fromarray((out * 255).astype(np.uint8), mode=mode)


if __name__ == "__main__":
    cfg = HalftoneConfig(
        ambient_radius=0.10,
        flat_dot_strength=0.02,
        interior_noise_damping=0.85,
        overlay_strength=0.45,
        overlay_scale=0.05,
        overlay_spread=10.0,
        overlay_dot_radius=2.5,
        overlay_density=0.35,
    )
    result = apply_chromatic_halftone("Inputs/test.png", config=cfg)
    result.save("Outputs/halfToneDotsOutput.png")
    print("Saved halfToneDotsOutput.png")