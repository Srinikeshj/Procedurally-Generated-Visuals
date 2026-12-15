import numpy as np
from PIL import Image, ImageFilter
import math

# Configuration / Dial-In Parameters
WIDTH = 1920          # Width of the image
HEIGHT = 1080         # Height of the image
NOISE_SCALE = 2       # Scale of the Perlin noise
COLOR1 = (9, 58, 119)  # First color #093A77
COLOR2 = (253, 253, 237)  # Second color #FDFDED
BLUR_RADIUS = 25      # Radius for the Gaussian blur
TRANSPARENT_BACKGROUND = False  # Set to True for transparent background

# Function to generate Perlin noise
def generate_perlin_noise(width, height, scale):
    def lerp(a, b, t):
        return a + t * (b - a)
    
    def fade(t):
        return t * t * t * (t * (t * 6 - 15) + 10)

    def gradient(h, x, y):
        vectors = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])
        g = vectors[h % 4]
        return g[:, :, 0] * x + g[:, :, 1] * y

    lin_x = np.linspace(0, scale, width, endpoint=False)
    lin_y = np.linspace(0, scale, height, endpoint=False)
    x, y = np.meshgrid(lin_x, lin_y)

    x0 = (np.floor(x) % 256).astype(int)
    y0 = (np.floor(y) % 256).astype(int)
    x -= np.floor(x)
    y -= np.floor(y)

    u = fade(x)
    v = fade(y)

    perm = np.arange(256)
    np.random.shuffle(perm)
    perm = np.stack([perm, perm]).flatten()

    n00 = gradient(perm[x0 + perm[y0]], x, y)
    n01 = gradient(perm[x0 + perm[y0 + 1]], x, y - 1)
    n10 = gradient(perm[x0 + 1 + perm[y0]], x - 1, y)
    n11 = gradient(perm[x0 + 1 + perm[y0 + 1]], x - 1, y - 1)

    noise = lerp(lerp(n00, n10, u), lerp(n01, n11, u), v)
    return (noise - noise.min()) / (noise.max() - noise.min())

# Function to blend two colors based on Perlin noise
def blend_colors(noise, color1, color2, transparent=False):
    img = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8) if transparent else np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for i in range(3):
        img[..., i] = (color1[i] * noise + color2[i] * (1 - noise))
    if transparent:
        img[..., 3] = np.uint8(255 * noise)
    return img

# Create the base image
noise = generate_perlin_noise(WIDTH, HEIGHT, NOISE_SCALE)
base_image = blend_colors(noise, COLOR1, COLOR2, TRANSPARENT_BACKGROUND)

# Convert to Image and apply Gaussian Blur
mode = 'RGBA' if TRANSPARENT_BACKGROUND else 'RGB'
img = Image.fromarray(base_image, mode)
img = img.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))

# Save the base image
img.save("Images/Outputs/perlinNoiseOutput.png")
print("Base image saved as Images/Outputs/perlinNoiseOutput.png")