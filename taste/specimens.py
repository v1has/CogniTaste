"""Original square specimens. No external images, downloaded fonts, or user data."""

import hashlib
import itertools
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SUBJECTS = ("leaf", "cup", "moon", "fish", "tent", "pear")
STYLES = ("paper", "pulse", "ink", "mint")
DOMAINS = ("cover", "web")
PALETTES = [
    ("#f1e7d5", "#25221e", "#b05239"),
    ("#321449", "#fff0ce", "#ff7048"),
    ("#162532", "#f7efe1", "#95bbd1"),
    ("#cee8da", "#134538", "#488b64"),
]
ROOT = Path("work/specimens")


def title(draw, at, word, mono, color):
    font = ImageFont.load_default(size=32)
    if mono:
        for i, char in enumerate(word):
            draw.text(
                (at[0] + i * 27, at[1]),
                char,
                font=font,
                fill=color,
                stroke_width=1,
                stroke_fill=color,
            )
    else:
        draw.text(at, word, font=font, fill=color)


def symbol(draw, subject, x, y, ink, accent):
    def points(coords):
        return [(x + a, y + b) for a, b in coords]

    if subject == "leaf":
        draw.polygon(
            points([(0, 60), (10, 25), (35, 8), (84, 0), (72, 37), (44, 63)]),
            fill=accent,
        )
        draw.line(points([(0, 67), (60, 20)]), fill=ink, width=4)
    elif subject == "cup":
        draw.ellipse((x + 46, y + 14, x + 81, y + 48), outline=ink, width=6)
        draw.rounded_rectangle((x, y + 10, x + 59, y + 60), radius=10, fill=accent)
        draw.line(points([(0, 65), (73, 65)]), fill=ink, width=4)
    elif subject == "moon":
        draw.pieslice((x, y, x + 70, y + 70), 45, 315, fill=accent)
        for a, b in [(70, 8), (82, 23), (75, 56)]:
            draw.ellipse((x + a, y + b, x + a + 5, y + b + 5), fill=ink)
    elif subject == "fish":
        draw.ellipse((x, y + 14, x + 65, y + 57), fill=accent)
        draw.polygon(points([(57, 34), (83, 10), (83, 61)]), fill=accent)
        draw.ellipse((x + 12, y + 28, x + 18, y + 34), fill=ink)
    elif subject == "tent":
        draw.polygon(points([(0, 65), (38, 2), (83, 65)]), fill=accent)
        draw.polygon(points([(25, 65), (40, 35), (54, 65)]), fill=ink)
    else:
        draw.ellipse((x + 19, y + 8, x + 54, y + 53), fill=accent)
        draw.ellipse((x + 7, y + 31, x + 68, y + 70), fill=accent)
        draw.line(points([(37, 16), (45, 0)]), fill=ink, width=5)


def render(subject, style, domain, change="base"):
    s = STYLES.index(style)
    palette = (s + (change == "palette")) % len(PALETTES)
    bg, ink, accent = PALETTES[palette]
    mono = bool(s % 2) ^ (change == "type")
    right = (s >= 2) ^ (change == "layout")
    x = 132 if right else 27
    im = Image.new("RGB", (256, 256), bg)
    d = ImageDraw.Draw(im)
    small = ImageFont.load_default(size=12)
    if domain == "web":
        d.rectangle((0, 0, 255, 29), fill=ink)
        d.text((12, 6), "Index   /   Editions", font=small, fill=bg)
        d.rounded_rectangle((17, 217, 85, 240), radius=9, outline=ink, width=2)
        d.text((28, 220), "Explore", font=small, fill=ink)
    else:
        d.rectangle((10, 10, 245, 245), outline=ink, width=2)
        d.text((18, 218), "FIELD SERIES    /    VOL. 01", font=small, fill=ink)
    symbol(d, subject, x, 58, ink, accent)
    title(d, (23, 149), subject.upper(), mono, ink)
    d.line((24, 199, 232, 199), fill=accent, width=2 + (change == "subtle"))
    return im


def generate():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject, style, domain in itertools.product(SUBJECTS, STYLES, DOMAINS):
        changes = ["base"]
        if style == "paper" and domain == "cover":
            changes += ["palette", "type", "layout", "subtle"]
        for change in changes:
            key = "-".join([subject, style, domain, change])
            im = render(subject, style, domain, change)
            im.save(ROOT / (key + ".png"))
            rows.append(
                dict(
                    id=key,
                    subject=subject,
                    style=style,
                    domain=domain,
                    change=change,
                    rgb_sha256=hashlib.sha256(im.tobytes()).hexdigest(),
                )
            )
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "specimens.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    sheet = Image.new("RGB", (256 * 4, 256 * 2))
    for i, style in enumerate(STYLES):
        for j, (subject, domain) in enumerate([("leaf", "cover"), ("tent", "web")]):
            sheet.paste(render(subject, style, domain), (i * 256, j * 256))
    sheet.save(out / "specimens.png")
    return rows


if __name__ == "__main__":
    generate()
