"""Assemble clean paper figures from the Blender-room results."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "blender_room"
OUT = ROOT / "docs" / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FONT = "C:/Windows/Fonts/segoeuib.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def panel_label(image, text):
    draw = ImageDraw.Draw(image, "RGBA")
    fnt = font(29)
    bbox = draw.textbbox((0, 0), text, font=fnt)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle((12, 12, 12 + w + 18, 12 + h + 14), fill=(255, 255, 255, 215))
    draw.text((21, 17), text, fill=(18, 34, 48), font=fnt)
    return image


def room_check():
    names = ["view_a.png", "view_b.png", "overlay_reference_b.png", "overlay_estimate_b.png"]
    labels = ["(a) View A (source)", "(b) View B (target)",
              "(c) Reference pose overlay", "(d) SHOMEI estimate overlay"]
    pw, ph, gap, margin = 1000, 750, 14, 16
    canvas = Image.new("RGB", (margin * 2 + pw * 2 + gap, margin * 2 + ph * 2 + gap), "white")
    for index, (name, label) in enumerate(zip(names, labels)):
        img = Image.open(SRC / name).convert("RGB").resize((pw, ph), Image.LANCZOS)
        panel_label(img, label)
        col, row = index % 2, index // 2
        canvas.paste(img, (margin + col * (pw + gap), margin + row * (ph + gap)))
    canvas.save(OUT / "room_check.png")
    print("saved", OUT / "room_check.png", canvas.size)


def room_matches():
    img = Image.open(SRC / "matches_clean.png").convert("RGB")
    img.save(OUT / "room_matches.png")
    print("saved", OUT / "room_matches.png", img.size)


if __name__ == "__main__":
    room_check()
    room_matches()
