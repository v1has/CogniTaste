"""Deterministic family-disjoint dataset and counterfactual groups."""

import colorsys
import hashlib
import itertools
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from taste.specimens import SUBJECTS, symbol

from .assets import BASE, FONT_FILES, FONTS, MATERIALS

OUT = BASE / "data"
IMAGES = Path("work/aesthetic-v0/images")
DOMAINS = ("type", "palette", "material", "composition", "components", "web")
AXES = ("font", "color", "layout", "texture")
VARIANTS = ("base", "semantic", *AXES, "other", "color-match")
FAMILIES = ("sidecar", "broadside", "index", "folio", "carton")
FONT_NAMES = tuple(FONT_FILES)


@lru_cache(maxsize=150)
def face(family, size):
    return ImageFont.truetype(str(FONTS / family / FONT_FILES[family]), size)


def recipes(seed):
    rng = random.Random(seed)
    dims = []
    for _ in AXES:
        levels = list(range(8)) * 2
        rng.shuffle(levels)
        dims.append(levels)
    return [dict(zip(AXES, values)) for values in zip(*dims)]


def pigment(n):
    # Background lightness and saturation vary independently of type and placement.
    h, s, l = [
        (30, 0.30, 0.92),
        (220, 0.35, 0.16),
        (96, 0.33, 0.82),
        (347, 0.50, 0.88),
        (267, 0.31, 0.26),
        (55, 0.53, 0.87),
        (167, 0.39, 0.18),
        (9, 0.52, 0.83),
    ][n]

    def rgb(h, l, s):
        return tuple(round(v * 255) for v in colorsys.hls_to_rgb((h % 360) / 360, l, s))

    return (
        rgb(h, l, s),
        rgb(h + 18, 0.13 if l > 0.5 else 0.94, 0.24),
        rgb(h + 138, 0.36 if l > 0.5 else 0.67, 0.61),
    )


@lru_cache(maxsize=32)
def surface(k, seed):
    rng = np.random.default_rng(seed)
    if k in MATERIALS:
        path = BASE / "materials" / (MATERIALS[k] + "_diff_1k.jpg")
        with Image.open(path) as src:
            # Nonoverlapping source tiles across structural families.
            f = seed - 70
            x, y = (f % 3) * 320, (f // 3) * 320
            a = np.asarray(
                src.convert("L").crop((x, y, x + 320, y + 320)).resize((272, 272)),
                np.float32,
            )
        return np.clip((a - a.mean()) / max(a.std(), 1), -2.5, 2.5)
    y, x = np.mgrid[:272, :272]
    fine = rng.normal(0, 0.13, x.shape)
    patterns = [
        np.sin(x * 0.31 + y * 0.08),
        np.sin(y * 0.41) * np.cos(x * 0.56),
        np.sin((x + y) * 0.26),
        np.sin(x * 0.06 + 3 * np.sin(y * 0.042)),
        rng.normal(0, 0.8, x.shape),
        np.where((x % 14 < 3) & (y % 14 < 3), 2, -0.25),
        np.sin(np.hypot(x - 107, y - 150) * 0.26),
        ((x // 9 + y // 9) % 2) * 1.6 - 0.8,
    ]
    return (patterns[k] + fine).astype(np.float32)


def scaffold(im, family, ink, accent):
    d = ImageDraw.Draw(im)
    if family == 0:
        d.rectangle((0, 0, 27, 271), fill=ink)
        for y in (25, 41, 57):
            d.line((8, y, 19, y), fill=accent, width=2)
        return 38, 14, 222, 242
    if family == 1:
        d.rectangle((0, 0, 271, 30), fill=accent)
        d.line((10, 248, 260, 248), fill=ink, width=3)
        return 14, 41, 244, 195
    if family == 2:
        d.rectangle((9, 9, 262, 262), outline=ink, width=3)
        d.line((17, 37, 254, 37), fill=ink)
        d.text((19, 16), "INDEX    /    STUDIO", font=face("ibmplexmono", 11), fill=ink)
        return 22, 48, 228, 197
    if family == 3:
        d.rectangle((0, 220, 271, 271), fill=ink)
        d.text(
            (18, 233),
            "Field notes    /    Edition",
            font=face("ibmplexmono", 12),
            fill=accent,
        )
        return 14, 11, 244, 197
    d.polygon([(0, 0), (104, 0), (0, 83)], fill=accent)
    d.line((19, 248, 252, 248), fill=ink, width=4)
    return 29, 48, 213, 187


def render(domain, family, p, subject):
    bg, ink, accent = pigment(p["color"])
    # Every intervention uses exactly the same seed as its anchor.
    noise = surface(p["texture"], 70 + family)
    amp = 29 if domain == "material" else 11
    im = Image.fromarray(
        np.uint8(np.clip(np.array(bg) + amp * noise[:, :, None], 0, 255))
    )
    x, y, w, h = scaffold(im, family, ink, accent)
    d = ImageDraw.Draw(im)
    family_name = FONT_NAMES[p["font"]]
    layout = p["layout"]
    inset = (layout % 4) * 7
    left = x + inset
    right = x + w - 1
    top = y + (layout // 4) * 12
    flip = layout % 2
    small = face(family_name, 14)
    large = face(family_name, 31)
    label = subject.upper()

    def text(pos, s, font=small, color=ink):
        d.text(pos, s, font=font, fill=color)

    def motif(xx, yy):
        symbol(d, subject, int(xx), int(yy), ink, accent)

    def tiled(box):
        a, b, c, e = box
        d.rectangle(box, outline=ink, width=1)
        tile = np.uint8(
            np.clip(
                np.array(accent) + 42 * noise[: e - b - 1, : c - a - 1, None], 0, 255
            )
        )
        im.paste(Image.fromarray(tile), (a + 1, b + 1))

    mx = left if flip else right - 86
    tx = left if not flip else right - 100
    if family in (2, 3):
        # Distinct body structures for held-out families, in addition to distinct frames.
        variant = family == 3
        if domain == "web":
            if variant:
                d.rectangle((x, y, x + 38, y + h), fill=ink)
                for j in range(4):
                    d.ellipse(
                        (x + 12, y + 12 + 30 * j, x + 21, y + 21 + 30 * j), fill=bg
                    )
                xx = x + 45 + inset // 2
                text((xx, top), label, large)
                text((xx, top + 43), "Activity overview")
                for j in range(8):
                    hh = 15 + (j * 19 + layout * 7) % 52
                    d.rectangle(
                        (xx + 16 * j, top + 126 - hh, xx + 16 * j + 9, top + 126),
                        fill=accent,
                    )
                text(
                    (xx, top + 145),
                    "Recent activity   /   View all",
                    face(family_name, 11),
                )
            else:
                text((left, top), label + "  /  STORE", face(family_name, 20))
                for j in range(4):
                    xx = left + (j % 2) * 95
                    yy = top + 38 + (j // 2) * 66
                    tiled((xx, yy, xx + 84, yy + 35))
                    text((xx, yy + 38), "Object  " + str(j + 1), face(family_name, 11))
        elif domain == "components":
            text((left, top), label, large)
            if variant:
                for j, word in enumerate(("Alerts", "Sync", "History")):
                    yy = top + 48 + 36 * j
                    text((left, yy), word)
                    d.rounded_rectangle(
                        (right - 50, yy, right - 4, yy + 21), radius=10, fill=accent
                    )
                    cx = right - 20 if j % 2 else right - 43
                    d.ellipse((cx, yy + 3, cx + 15, yy + 18), fill=bg)
            else:
                for j, word in enumerate(("Daily", "Weekly", "Monthly")):
                    yy = top + 47 + j * 37
                    d.ellipse((left, yy, left + 18, yy + 18), outline=ink, width=2)
                    if j == layout % 3:
                        d.ellipse((left + 4, yy + 4, left + 14, yy + 14), fill=accent)
                    text((left + 28, yy - 2), word)
        elif domain == "type":
            if variant:
                text((left, top), "Ag", face(family_name, 80))
                text((left, top + 99), label, large)
                text((left, top + 147), "Numbers    0123456789")
            else:
                for j, sz in enumerate((12, 20, 29, 38)):
                    text(
                        (left, top + [1, 25, 61, 105][j]), label, face(family_name, sz)
                    )
        elif domain == "palette":
            text((left, top), label, large)
            for j in range(4):
                c = tuple(
                    round(a * (1 - j / 3) + b * j / 3) for a, b in zip(ink, accent)
                )
                if variant:
                    xx = left + 23 * j
                    d.ellipse(
                        (xx, top + 44 + 8 * j, xx + 69, top + 113 + 8 * j),
                        fill=c,
                        outline=bg,
                        width=2,
                    )
                else:
                    d.rectangle(
                        (left, top + 45 + j * 28, right - 9 * j, top + 69 + j * 28),
                        fill=c,
                    )
        elif domain == "material":
            if variant:
                mask = Image.new("L", (117, 117))
                ImageDraw.Draw(mask).ellipse((0, 0, 116, 116), fill=255)
                tile = Image.fromarray(
                    np.uint8(
                        np.clip(np.array(accent) + 52 * noise[:117, :117, None], 0, 255)
                    )
                )
                im.paste(tile, (left, top), mask)
                text((left, top + 125), label, large)
            else:
                text((left, top), label, large)
                for j in range(3):
                    xx = left + j * 57
                    tiled((xx, top + 52 + j * 8, xx + 47, top + 155 - j * 9))
        else:
            if variant:
                d.polygon(
                    [(left, top + 5), (right, top + 75), (left, top + 149)], fill=accent
                )
                text((left + 8, top + 63), label, large, bg)
            else:
                for j in range(4):
                    xx = left + j * 30
                    yy = top + 12 + j * 20
                    d.rectangle((xx, yy, xx + 64, yy + 43), outline=ink, width=2)
                text((left, top + 124), label, large)
        return im
    if domain == "type":
        text((left, top), label, large)
        text((left, top + 49), "Aa Rg 019", face(family_name, 33))
        text((left, top + 102), "Form and counterform", small)
        d.line((left, top + 139, right, top + 139), fill=accent, width=2 + layout % 3)
        text((left, top + 151), "a b c    1 2 3", small)
    elif domain == "palette":
        text((left, top), label, large)
        for i in range(5):
            c = tuple(round(a * (1 - i / 4) + b * i / 4) for a, b in zip(ink, accent))
            ww = (right - left) // 5
            yy = top + 53 + (i % 2) * inset
            d.rounded_rectangle(
                (left + i * ww, yy, left + (i + 1) * ww - 3, yy + 69),
                radius=layout % 4 * 3,
                fill=c,
            )
        text((left, top + 155), "Pigment study  /  05")
    elif domain == "material":
        text((left, top), label, large)
        tiled((left, top + 49, right, top + 132))
        text((left, top + 142), "Surface sample")
    elif domain == "composition":
        motif(mx, top + 16)
        d.ellipse((tx, top + 70, tx + 49, top + 119), outline=ink, width=3)
        d.line((left, top + 133, right, top + 104), fill=accent, width=4)
        text((left, top + 141), label, large)
    elif domain == "components":
        text((left, top), label, large)
        d.rounded_rectangle(
            (left, top + 48, right, top + 124),
            radius=3 + layout * 2,
            outline=ink,
            width=2,
        )
        text((left + 9, top + 55), "Volume")
        d.line((left + 12, top + 101, right - 13, top + 101), fill=ink, width=3)
        thumb = left + 24 + (layout * 13)
        d.ellipse((thumb - 6, top + 95, thumb + 6, top + 107), fill=accent)
        d.rounded_rectangle(
            (tx, top + 137, tx + 95, top + 172), radius=3 + layout, fill=ink
        )
        text((tx + 9, top + 144), "Apply", small, bg)
    elif domain == "web":
        text((left, top), "Archive    Shop    About", face(family_name, 12))
        d.line((left, top + 20, right, top + 20), fill=ink)
        motif(mx, top + 29)
        text((tx, top + 50), label, face(family_name, 21))
        d.rounded_rectangle((tx, top + 84, tx + 67, top + 105), radius=4, fill=ink)
        text((tx + 4, top + 85), "Explore", face(family_name, 12), bg)
        for i in range(3):
            ww = (right - left) // 3
            box = (left + ww * i, top + 122, left + ww * (i + 1) - 5, top + 152)
            tiled(box)
        text(
            (left, top + 161), "Journal    /    All collections", face(family_name, 11)
        )
    else:
        d.rounded_rectangle(
            (left, top, right, top + 165), radius=7, outline=ink, width=3
        )
        text((left + 9, top + 8), "Botanical collection", small)
        motif(mx, top + 39)
        text((left + 8, top + 111), label, large)
        for i in range(15):
            xx = right - 58 + i * 3
            d.line((xx, top + 143, xx, top + 157), fill=ink, width=1 + i % 2)
    return im


def records():
    for family in range(5):
        split = ["train", "train", "validation", "test", "domain"][family]
        # Domain holdout uses test recipes to support matched cross-domain retrieval.
        book = recipes(
            {"train": 1103, "validation": 2203, "test": 3301, "domain": 3301}[split]
        )
        for di, domain in enumerate(DOMAINS if family < 4 else ("packaging",)):
            for i, p in enumerate(book):
                subject = (di + i + family) % len(SUBJECTS)
                alt = {
                    k: (v + 1 + (i + j) % 6) % 8 for j, (k, v) in enumerate(p.items())
                }
                group = f"{domain}-{FAMILIES[family]}-{i}"
                for variant in VARIANTS:
                    a = dict(p)
                    if variant in AXES:
                        a[variant] = alt[variant]
                    if variant == "other":
                        a.update(alt)
                    if variant == "color-match":
                        a.update(alt, color=p["color"])
                    s = SUBJECTS[(subject + (variant == "semantic")) % len(SUBJECTS)]
                    yield dict(
                        id=f"{group}-{variant}",
                        group=group,
                        template=f"{domain}/{FAMILIES[family]}",
                        family=family,
                        split=split,
                        domain=domain,
                        recipe=i,
                        variant=variant,
                        params=a,
                        subject=s,
                        font_source=FONT_NAMES[a["font"]],
                        texture_source=MATERIALS.get(a["texture"], "procedural"),
                        texture_seed=70 + family,
                        source="cognitaste-procedural-v0",
                    )


def load():
    return [json.loads(s) for s in (OUT / "manifest.jsonl").read_text().splitlines()]


def generate():
    OUT.mkdir(exist_ok=True, parents=True)
    IMAGES.mkdir(exist_ok=True, parents=True)
    rows = []
    thumbs = []
    sample = {}
    for r in records():
        im = render(r["domain"], r["family"], r["params"], r["subject"])
        r["rgb_sha256"] = hashlib.sha256(im.tobytes()).hexdigest()
        rows.append(r)
        thumbs.append(
            np.asarray(
                im.resize((16, 16), Image.Resampling.BOX), dtype=np.float32
            ).ravel()
            / 255
        )
        im.save(IMAGES / (r["id"] + ".png"))
        if (
            r["variant"] == "base"
            and r["recipe"] < 4
            and (r["family"] == r["recipe"] or r["domain"] == "packaging")
        ):
            sample[r["domain"], r["recipe"]] = im.resize((136, 136))
    # Full cross-split nearest-neighbor screen on color and spatial thumbnails.
    from scipy.spatial.distance import cdist

    t = np.stack(thumbs)
    splits = np.array([r["split"] for r in rows])
    audit = {}
    for a, b in itertools.combinations(dict.fromkeys(splits), 2):
        ia, ib = np.where(splits == a)[0], np.where(splits == b)[0]
        dist = cdist(t[ia], t[ib], "euclidean") / np.sqrt(t.shape[1])
        m, n = np.unravel_index(np.argmin(dist), dist.shape)
        audit[f"{a}/{b}"] = dict(
            min_rgb_rmse=float(dist[m, n]), ids=[rows[ia[m]]["id"], rows[ib[n]]["id"]]
        )
        if dist[m, n] < 0.035:
            raise ValueError(f"Near duplicate across splits: {audit}")
    if len(set(r["rgb_sha256"] for r in rows)) != len(rows):
        raise ValueError("Duplicate stimulus")
    (OUT / "manifest.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    )
    (OUT / "split-audit.json").write_text(json.dumps(audit, indent=2))
    sheet = Image.new("RGB", (4 * 136, 7 * 158), "white")
    draw = ImageDraw.Draw(sheet)
    for j, domain in enumerate((*DOMAINS, "packaging")):
        for i in range(4):
            sheet.paste(sample[domain, i], (i * 136, j * 158 + 20))
        draw.text((5, j * 158 + 1), domain, fill="black")
    sheet.save(OUT / "examples.jpg", quality=90)
    print("Generated", len(rows), "verified specimens", flush=True)


if __name__ == "__main__":
    generate()
