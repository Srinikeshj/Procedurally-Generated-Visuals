"""
Chromatic Halftone & Edge-Reactive Noise Processor
NumPy + Pillow only. Import `apply_chromatic_halftone` or run as a script.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class HalftoneConfig:
    # Dot grid
    dot_scale: float = 100.0            # dot tiles across the short image axis
    dot_softness: float = 0.10          # anti-aliasing width of each dot
    ambient_radius: float = 0.35        # dot radius in flat areas (0..~1.2)
    edge_radius: float = 1.05           # dot radius at full edge focus

    # Chromatic split (R/B tile offset, in tiles)
    chroma_shift: Tuple[float, float] = (0.0, 1.7)

    # Noise (Perlin, per tile)
    noise_scale: float = 0.05
    noise_seed: int = 42
    noise_amount: float = 1.5           # how strongly noise varies dot size near edges

    # Organic clustering (large-scale Perlin + per-dot randomness)
    cluster_scale: float = 0.1          # frequency of the clump pattern (lower = bigger clumps)
    cluster_octaves: int = 3            # detail layers in the clump pattern
    min_density: float = 0.30           # fraction of dots kept in the sparsest areas
    edge_density_keep: float = 0.85     # how strongly edges override dropout (1 = never drop)
    size_variation: float = 0.45        # per-dot random size (+/- fraction)
    cluster_size_effect: float = 0.5    # clumps also grow/shrink dots
    jitter: float = 0.35                # random dot offset inside its tile (0..1)

    # Edge focus
    edge_blur: float = 1.5              # pre-blur (px) for clean gradients
    edge_spread: float = 8.0            # px the edge influence bleeds outward
    edge_gain: float = 1.4              # >1 widens/strengthens the focus band

    # Look
    flat_dot_strength: float = 0.10     # subtle darkening dots in flat areas
    highlight: float = 0.85             # brightening of dots near edges
    brightness: float = 1.0             # global multiplier on the source colors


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


_GRADS = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1],
                   [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)


def perlin_noise_2d(x: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """Vectorized 2D Perlin noise, roughly in [-1, 1]."""
    p = np.random.default_rng(seed).permutation(256).astype(np.int32)
    perm = np.concatenate([p, p])

    xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    xf, yf = x - xi, y - yi
    xi, yi = xi & 255, yi & 255

    def fade(t): return t * t * t * (t * (t * 6 - 15) + 10)

    def corner(ix, iy, dx, dy):
        g = _GRADS[perm[perm[ix] + iy] & 7]
        return g[..., 0] * dx + g[..., 1] * dy

    u, v = fade(xf), fade(yf)
    top = corner(xi, yi, xf, yf) * (1 - u) + corner(xi + 1, yi, xf - 1, yf) * u
    bot = corner(xi, yi + 1, xf, yf - 1) * (1 - u) + corner(xi + 1, yi + 1, xf - 1, yf - 1) * u
    return top * (1 - v) + bot * v


def _hash01(ix: np.ndarray, iy: np.ndarray, salt: int) -> np.ndarray:
    """Deterministic per-tile random value in [0, 1]."""
    n = (ix.astype(np.uint32) * np.uint32(374761393)
         + iy.astype(np.uint32) * np.uint32(668265263)
         + np.uint32((salt * 1013904223) & 0xFFFFFFFF))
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
# Analysis + dots
# ------------------------------------------------------------------------------
def _edge_focus(rgb: np.ndarray, cfg: HalftoneConfig) -> np.ndarray:
    """Soft 0..1 map that is high on and near color/brightness edges."""
    gy, gx = np.gradient(_blur(rgb, cfg.edge_blur), axis=(0, 1))
    grad = np.sqrt((gx ** 2 + gy ** 2).sum(-1))
    edge = np.clip(grad / max(np.percentile(grad, 99.5), 1e-5), 0, 1)
    spread = _blur(edge, cfg.edge_spread)
    spread /= max(spread.max(), 1e-5)
    return np.clip(np.maximum(edge, spread) * cfg.edge_gain, 0, 1)


def _dot_coverage(ux, uy, focus, cfg: HalftoneConfig) -> np.ndarray:
    """1 inside a dot, 0 outside. Size, density and position vary organically."""
    cx = np.floor(ux).astype(np.int32)
    cy = np.floor(uy).astype(np.int32)
    seed = cfg.noise_seed

    # Smooth Perlin fields sampled per tile
    detail = np.abs(perlin_noise_2d(cx * cfg.noise_scale, cy * cfg.noise_scale, seed))
    cluster = _fbm01(cx * cfg.cluster_scale, cy * cfg.cluster_scale, cfg.cluster_octaves, seed + 101)

    # Per-tile randomness
    r_keep, r_size, r_jx, r_jy = (_hash01(cx, cy, seed + k) for k in range(4))

    # Radius: edge focus * noise, then clump + per-dot variation
    t = np.clip(focus * (0.4 + detail * cfg.noise_amount), 0, 1)
    radius = cfg.ambient_radius + (cfg.edge_radius - cfg.ambient_radius) * t
    radius = radius * (1 - cfg.cluster_size_effect / 2 + cfg.cluster_size_effect * cluster)
    radius = radius * (1 + cfg.size_variation * (2 * r_size - 1))
    radius = np.clip(radius, 0.05, 1.25)

    # Position jitter (shrinks as dots fill the tile so they aren't clipped)
    room = np.clip(1.25 - radius, 0, 1) * cfg.jitter
    dx = (r_jx - 0.5) * room
    dy = (r_jy - 0.5) * room
    dist = np.hypot(ux - cx - 0.5 - dx, uy - cy - 0.5 - dy) * 2.0
    cov = 1.0 - _smoothstep(radius, radius + cfg.dot_softness, dist)

    # Density: clumps decide where dots survive; edges resist dropout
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
    """Return a halftoned copy of `image` (RGB, or RGBA if the input had alpha)."""
    cfg = config or HalftoneConfig()
    img = Image.open(image) if isinstance(image, str) else image

    has_alpha = img.mode in ("RGBA", "LA") or "transparency" in img.info
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb, alpha = arr[..., :3], arr[..., 3]
    h, w, _ = rgb.shape

    # Aspect-corrected tile coordinates
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ux = (xx / max(w - 1, 1) - 0.5) * (w / h) * cfg.dot_scale
    uy = (yy / max(h - 1, 1) - 0.5) * cfg.dot_scale

    focus = _edge_focus(rgb, cfg)

    # One dot field per channel, offset for the chromatic split
    sx, sy = cfg.chroma_shift
    cov = np.stack([
        _dot_coverage(ux - sx, uy - sy, focus, cfg),
        _dot_coverage(ux,      uy,      focus, cfg),
        _dot_coverage(ux + sx, uy + sy, focus, cfg),
    ], axis=-1)

    f = focus[..., None]
    out = np.clip(rgb * cfg.brightness, 0, 1)
    out = out * (1 - cfg.flat_dot_strength * cov * (1 - f))      # subtle texture in flats
    out = out + (1 - out) * (cfg.highlight * cov * f)             # bright dots on edges
    out = np.clip(out, 0, 1)

    if has_alpha:
        out = np.concatenate([out, alpha[..., None]], axis=-1)
    mode = "RGBA" if has_alpha else "RGB"
    return Image.fromarray((out * 255).astype(np.uint8), mode=mode)


if __name__ == "__main__":
    result = apply_chromatic_halftone("Images/Inputs/test.png")
    result.save("Images/Outputs/halfToneDotsOutput.png")
    print("Saved halfToneDotsOutput.png")