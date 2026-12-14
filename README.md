# Procedurally Generated Visuals

This project contains small Python experiments for creating and transforming images with procedural algorithms. Each script uses NumPy for pixel calculations and Pillow (`PIL`) for loading, filtering, and saving images.

The generated files are stored in `Images/Outputs/`, with example source images available in `Images/Inputs/`.

## Projects

### Perlin Noise Gradient

**Script:** [`perlinNoise.py`]

`perlinNoise.py` generates a 1920 × 1080 abstract gradient from two-dimensional Perlin noise. The script:

1. Builds a smooth Perlin noise field across the full image.
2. Normalizes the noise values to a range from 0 to 1.
3. Uses those values to blend between a dark blue color (`#093A77`) and an off-white color (`#FDFDED`).
4. Applies a configurable Gaussian blur to soften the transition between areas.

The image is written to `Images/Outputs/perlinNoiseOutput.png`.

The most useful settings are declared near the top of the script:

| Setting | Default | Description |
| --- | ---: | --- |
| `WIDTH` | `1920` | Width of the generated image in pixels. |
| `HEIGHT` | `1080` | Height of the generated image in pixels. |
| `NOISE_SCALE` | `2` | Controls how widely the noise patterns spread across the canvas. Lower values create larger features; higher values create finer variations. |
| `COLOR1` | `(9, 58, 119)` | First RGB color used in the blend. |
| `COLOR2` | `(253, 253, 237)` | Second RGB color used in the blend. |
| `BLUR_RADIUS` | `25` | Radius of the final Gaussian blur. Larger values produce a softer, more diffuse result. |
| `TRANSPARENT_BACKGROUND` | `False` | When enabled, uses RGBA output and sets alpha from the noise values instead of producing an opaque RGB image. |

### Chromatic Halftone Processor

**Script:** [`halftonedots.py`]

`halftonedots.py` turns an existing image into a procedural, noise-modulated halftone composition. It evaluates a grid of dots over the image and adjusts their shape and placement using an edge map, a shadow map, and two-dimensional Perlin noise.

The processing pipeline includes:

- **Dot generation:** Creates a grid of circular halftone cells across an aspect-corrected coordinate system.
- **Noise modulation:** Uses seeded Perlin noise to vary dot size and make the pattern less uniform.
- **Chromatic separation:** Offsets the red, green, and blue dot fields to create a subtle RGB print-like color effect.
- **Edge response:** Detects changes in color and brightness so that the pattern can react more strongly around boundaries.
- **Shadow and light response:** Darkens shadow regions and shapes the result with an optional virtual light source.
- **Color compositing:** Blends the dot field with colors and luminance sampled from the original image.
- **Optional background handling:** Can preserve a solid or detected background, or remove uniform background areas and export an RGBA image.
- **Final softening:** Applies a small Gaussian blur to reduce artifacts when necessary.

The script reads `Images/Inputs/base_image.png` by default and saves the processed result to `Images/Outputs/halfToneDotsOutput.png`.

The effect can be configured through `DOT_SCALE`, `DOT_BASE_RADIUS`, `DOT_NOISE_MODULATION`, `DOT_SOFTNESS`, `CHROMA_SHIFT_XY`, `CHROMA_STRENGTH`, `NOISE_SCALE`, `NOISE_TIME`, `NOISE_SEED`, `EDGE_SENSITIVITY`, `EDGE_BLUR_RADIUS`, `SHADOW_BOOST`, `LIGHT_POS_NORM`, `LIGHT_STRENGTH`, `COLOR_BLEND`, `SHADOW_TINT_STRENGTH`, `FINAL_BLUR_RADIUS`, `BACKGROUND_HEX`, and `TRANSPARENT_BACKGROUND`. These defaults are defined near the top of the script and can also be grouped into a `HalftoneConfig` object when calling `apply_chromatic_halftone()` from another Python program.

## Requirements

- Python 3
- NumPy
- Pillow

Install the dependencies with:

```bash
pip install numpy pillow
```

## Running the Scripts

From the repository root, run:

```bash
python3 perlinNoise.py
python3 halftonedots.py
```

Each script executes as a standalone program and writes its output into the `Images/Outputs/` directory.