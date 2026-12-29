"""Generate tileable PBR textures and normal maps for the Blender room demo."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "textures"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)


def save_rgb(name, arr):
    arr = np.clip(arr, 0, 1)
    Image.fromarray((arr * 255 + 0.5).astype(np.uint8)).save(OUT / name)


def normal_from_height(height, strength=2.0, wrap=True):
    h = height.astype(np.float64)
    if wrap:
        gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5
        gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    else:
        gy, gx = np.gradient(h)
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx / norm, ny / norm, nz / norm], axis=-1)
    return n * 0.5 + 0.5


def periodic_noise(shape, scale, seed):
    rng = np.random.default_rng(seed)
    h, w = shape
    coarse = rng.random((max(2, h // scale), max(2, w // scale)))
    img = Image.fromarray((coarse * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.array(img, dtype=np.float64) / 255.0


def fbm(shape, seed):
    return (0.55 * periodic_noise(shape, 64, seed) + 0.27 * periodic_noise(shape, 24, seed + 1)
            + 0.13 * periodic_noise(shape, 10, seed + 2) + 0.05 * periodic_noise(shape, 4, seed + 3))


def wood_texture(name, dark=False, planks=7):
    h = w = 1024
    yy, xx = np.mgrid[0:h, 0:w]
    px = w / planks
    plank_id = np.floor(xx / px).astype(int)
    local_x = xx - plank_id * px
    edge = np.minimum(local_x, px - 1 - local_x)
    seam = np.exp(-(edge / 2.6) ** 2)
    # Staggered end joints for each plank.
    joint = np.zeros((h, w), dtype=bool)
    for j in range(planks):
        offset = (j * 251) % h
        for y in (offset, (offset + 460) % h):
            joint |= (plank_id == j) & (np.abs(yy - y) < 2)
    seam = np.maximum(seam, joint.astype(float))
    phase = (xx / 15.0 + 4.0 * fbm((h, w), 100 + int(dark)) + plank_id * 1.9)
    grain = (0.5 + 0.5 * np.sin(phase + 2.2 * np.sin(yy / 31.0)))
    grain = grain ** 2.2
    fiber = fbm((h, w), 200 + int(dark))
    grain = 0.68 * grain + 0.32 * fiber
    if dark:
        base_a = np.array([0.24, 0.105, 0.052])
        base_b = np.array([0.43, 0.225, 0.11])
    else:
        base_a = np.array([0.55, 0.32, 0.14])
        base_b = np.array([0.83, 0.58, 0.29])
    tone = 0.5 + 0.5 * np.sin(plank_id * 2.3 + 0.8)
    color = base_a[None, None, :] * (1 - grain[..., None]) + base_b[None, None, :] * grain[..., None]
    color *= (0.88 + 0.20 * tone[..., None])
    color *= (1.0 - 0.58 * seam[..., None])
    color += 0.03 * (periodic_noise((h, w), 6, 333)[..., None] - 0.5)
    save_rgb(name + "_albedo.png", color)
    height = 0.65 * grain + 0.35 * fbm((h, w), 400) - 0.8 * seam
    save_rgb(name + "_normal.png", normal_from_height(height, 1.7))

wood_texture("wood_floor", dark=False, planks=8)
wood_texture("wood_walnut", dark=True, planks=5)


def rug_texture():
    size = 1024
    ss = 2
    S = size * ss
    img = Image.new("RGB", (S, S), (232, 221, 199))
    d = ImageDraw.Draw(img)
    navy = (28, 48, 65)
    teal = (25, 108, 112)
    terra = (198, 89, 43)
    ochre = (222, 164, 65)
    cream = (238, 229, 211)
    # Border.
    d.rectangle([0, 0, S, S], outline=navy, width=20 * ss)
    d.rectangle([12 * ss, 12 * ss, S - 12 * ss, S - 12 * ss], outline=terra, width=36 * ss)
    d.rectangle([36 * ss, 36 * ss, S - 36 * ss, S - 36 * ss], outline=ochre, width=10 * ss)
    d.rectangle([50 * ss, 50 * ss, S - 50 * ss, S - 50 * ss], outline=teal, width=22 * ss)
    # Zigzag border band inside.
    margin = 84 * ss
    step = 52 * ss
    pts = []
    for i, x in enumerate(range(margin, S - margin + 1, step)):
        y = margin + (0 if i % 2 == 0 else 32 * ss)
        pts.append((x, y))
    d.line(pts, fill=navy, width=7 * ss, joint="curve")
    # Three large concentric diamond medallions.
    centers = [(S * 0.28, S * 0.30), (S * 0.72, S * 0.30), (S * 0.50, S * 0.70)]
    for cx, cy in centers:
        for frac, color in ((0.26, navy), (0.22, terra), (0.17, cream), (0.13, teal), (0.075, ochre), (0.03, navy)):
            r = frac * S
            d.polygon([(cx, cy - r), (cx + r * 0.78, cy), (cx, cy + r), (cx - r * 0.78, cy)], fill=color)
    # Corner chevrons.
    for cx, cy in ((S * 0.16, S * 0.16), (S * 0.84, S * 0.16), (S * 0.16, S * 0.84), (S * 0.84, S * 0.84)):
        for k, color in ((0, teal), (28 * ss, terra), (56 * ss, ochre)):
            r = (70 - k / ss * 0.25) * ss
            d.arc([cx - r, cy - r, cx + r, cy + r], 0, 360, fill=color, width=11 * ss)
    # small field diamonds
    for gx in range(4):
        for gy in range(4):
            cx = (0.18 + gx * 0.215) * S
            cy = (0.18 + gy * 0.215) * S
            r = 16 * ss
            if 0.22 * S < cx < 0.78 * S and 0.2 * S < cy < 0.8 * S:
                d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=terra)
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float64) / 255.0
    weave = (np.sin(np.arange(size)[None, :] * 2 * np.pi * 240 / size)
             * np.sin(np.arange(size)[:, None] * 2 * np.pi * 240 / size))
    arr *= (0.95 + 0.045 * weave[..., None])
    arr += 0.025 * (periodic_noise((size, size), 6, 77)[..., None] - 0.5)
    save_rgb("rug_albedo.png", arr)
    height = 0.45 * weave + 0.35 * fbm((size, size), 555) + 0.20 * periodic_noise((size, size), 12, 556)
    save_rgb("rug_normal.png", normal_from_height(height, 1.35))


rug_texture()


def fabric_texture(name, base_rgb, seed=600):
    size = 512
    yy, xx = np.mgrid[0:size, 0:size]
    weave = np.sin(xx * 2 * np.pi * 64 / size) * np.sin(yy * 2 * np.pi * 64 / size)
    diagonal = np.sin((xx + yy) * 2 * np.pi * 32 / size)
    fuzz = fbm((size, size), seed)
    color = np.array(base_rgb)[None, None, :] * (0.82 + 0.16 * fuzz[..., None] + 0.07 * weave[..., None])
    save_rgb(name + "_albedo.png", color)
    height = 0.65 * weave + 0.25 * diagonal + 0.25 * fuzz
    save_rgb(name + "_normal.png", normal_from_height(height, 1.7))


fabric_texture("fabric_mustard", [0.78, 0.48, 0.11], seed=601)
fabric_texture("fabric_teal", [0.08, 0.28, 0.31], seed=602)


def plaster_normal():
    size = 512
    height = 0.55 * fbm((size, size), 700) + 0.45 * periodic_noise((size, size), 6, 701)
    save_rgb("plaster_normal.png", normal_from_height(height, 0.55))


plaster_normal()


def vase_textures():
    w = h = 512
    arr = np.zeros((h, w, 3))
    cream = np.array([0.93, 0.86, 0.73])
    terra = np.array([0.78, 0.31, 0.13])
    teal = np.array([0.09, 0.32, 0.35])
    ochre = np.array([0.85, 0.57, 0.16])
    bands = [(0.00, 0.12, terra), (0.12, 0.18, cream), (0.18, 0.33, teal),
             (0.33, 0.40, cream), (0.40, 0.56, ochre), (0.56, 0.62, cream),
             (0.62, 0.80, terra), (0.80, 0.86, cream), (0.86, 1.00, teal)]
    for v0, v1, color in bands:
        y0, y1 = int(v0 * h), int(v1 * h)
        arr[y0:y1] = color
    # Cream diamond motifs on a couple of bands.
    img = Image.fromarray((arr * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for cy in (int(0.255 * h), int(0.90 * h)):
        for x in range(32, w, 64):
            d.polygon([(x, cy - 16), (x + 16, cy), (x, cy + 16), (x - 16, cy)], fill=(238, 228, 208))
    arr = np.array(img, dtype=np.float64) / 255.0
    arr *= (0.96 + 0.08 * fbm((h, w), 800)[..., None])
    save_rgb("vase_albedo.png", arr)
    height = 0.35 * periodic_noise((h, w), 4, 801) + 0.15 * np.abs(np.sin(np.arange(h)[:, None] / h * np.pi * 9))
    save_rgb("vase_normal.png", normal_from_height(height, 1.2))


vase_textures()


def poster_art():
    w, h = 768, 1024
    img = Image.new("RGB", (w, h), (238, 229, 211))
    d = ImageDraw.Draw(img)
    navy = (28, 48, 65)
    teal = (25, 108, 112)
    terra = (198, 89, 43)
    ochre = (222, 164, 65)
    # Composition: rising sun/arch, geometric blocks and lines.
    cream = (238, 229, 211)
    d.ellipse([120, 120, 650, 650], fill=ochre)
    d.rectangle([120, 385, 650, 760], fill=cream)
    d.pieslice([130, 220, 650, 760], 180, 360, fill=navy)
    d.rectangle([0, 760, w, 820], fill=terra)
    d.rectangle([90, 820, 360, 960], fill=navy)
    d.rectangle([390, 860, 650, 960], fill=teal)
    d.polygon([(120, 880), (250, 650), (380, 880)], fill=cream)
    d.line([(80, 80), (688, 80)], fill=navy, width=8)
    d.line([(80, 945), (688, 945)], fill=navy, width=8)
    for x in range(450, 700, 50):
        d.ellipse([x, 680, x + 24, 704], fill=terra)
    arr = np.array(img, dtype=np.float64) / 255.0
    grain = periodic_noise((h, w), 6, 900)[..., None]
    arr *= (0.955 + 0.09 * grain)
    save_rgb("poster_art.png", arr)
    save_rgb("poster_normal.png", normal_from_height(0.3 * grain[..., 0], 0.4))


poster_art()

print("wrote", len(list(OUT.glob("*.png"))), "textures to", OUT)
