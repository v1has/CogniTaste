"""Exploratory: fuse perceptual, colour, structural and text-anchored design descriptors.

Reads completed commissioning packets and writes only inside them (an explore/ folder) and
to the chosen output directory. Nothing here was frozen before the responses, so every
result is post hoc and must be reported as exploratory.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.stats import binomtest

from taste.aesthetic import Aesthetic
from taste.encode import Onnx, Pixels, unit
from taste.retrieval import rank_vector

PROMPTS = {
    "typography": [
        "a design with a large serif headline",
        "a design with a bold condensed sans-serif headline",
        "a design with an all-caps headline",
        "a design with small, quiet typography",
        "a design with elegant classical lettering",
        "a design with a vertical stack of words",
    ],
    "layout": [
        "a layout with a full-bleed picture",
        "a layout with the image beside a text column",
        "a framed picture on a plain background",
        "a layout with a big headline above the picture",
        "a layout with two images side by side",
        "a headline in a box over the image",
        "a layout with generous empty space",
        "a dense, crowded layout",
    ],
    "colour": [
        "a design on a dark background",
        "a design on a light cream background",
        "a warm colour palette",
        "a cool blue colour palette",
        "a high contrast design",
        "a muted pastel palette",
        "a green colour scheme",
        "a pink and burgundy colour scheme",
    ],
    "mood": [
        "a minimal design",
        "a bold, loud design",
        "an elegant, refined design",
        "a playful design",
        "a traditional, classical design",
        "a modern, contemporary design",
        "a calm, quiet design",
        "a dramatic design",
    ],
    "imagery": [
        "a painting",
        "a ceramic vessel photographed on grey",
        "a woven textile",
        "a sculpture",
        "a black and white etching",
        "a landscape",
        "an animal",
        "people",
    ],
}
PHRASES = [p for group in PROMPTS.values() for p in group]
FROZEN = ("clip-mid4", "aladin", "csd")
PERCEPTUAL = (
    "clip-mid4",
    "aladin",
    "csd",
    "edges",
    "colour",
    "clip-image",
    "siglip-image",
    "described",
)
COMBOS = {
    "frozen style trio": ("clip-mid4", "aladin", "csd"),
    "structure + colour": ("edges", "colour"),
    "image + text descriptors": ("clip-image", "described"),
    "all perceptual": PERCEPTUAL,
    "all perceptual + factors": PERCEPTUAL + ("factors",),
}
LAMBDA = 1.0  # Fixed before looking at fitted results; features are standardised first.


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def packet_rows(path):
    spec = json.loads((path / "study.json").read_text())
    key = json.loads((path / "key.json").read_text())
    cal = read(path / "calibration.csv")
    if (path / "reserve.csv").exists():
        cal += [r for r in read(path / "reserve.csv") if r["label"]]
    held = read(path / "held-out.csv")
    repeated = {b for _, b in key["repeats"]}
    pairs = [
        dict(r, packet=path.name, project=key["assets"][r["left"]]["project"])
        for r in held
        if int(r["trial"]) not in repeated and r["choice"] in ("left", "right")
    ]
    return spec, key, cal, pairs


def blocks(path, key):
    """Per-image vectors for every representation, cached under the packet's explore/."""
    cache = path / "explore" / "blocks.npz"
    refs = sorted(key["assets"])
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if list(z["refs"]) == refs:
                return {k: dict(zip(refs, z[k])) for k in z.files if k != "refs"}
    images = []
    for ref in refs:
        with Image.open(path / ref) as im:
            images.append(im.convert("RGB"))
    out = {}
    for name in FROZEN:
        with np.load(path / f"{name}.npz", allow_pickle=False) as z:
            vec = dict(zip(z["refs"], z["vectors"]))
        out[name] = np.stack([vec[r] for r in refs])
    out["edges"] = np.stack([Aesthetic(color=False).images([im])[0] for im in images])
    out["colour"] = Pixels("palette").images(images)
    clip = Onnx("clip-fp32")
    out["clip-image"] = np.concatenate(
        [clip.images(images[i : i + 16]) for i in range(0, len(images), 16)]
    )
    sims = out["clip-image"] @ clip.texts(PHRASES).T
    # Standardise each phrase across this packet so no phrase dominates by its base rate.
    out["described-raw"] = (sims - sims.mean(0)) / (sims.std(0) + 1e-9)
    out["described"] = unit(out["described-raw"])
    siglip = Onnx("siglip-int8")
    out["siglip-image"] = np.concatenate(
        [siglip.images(images[i : i + 16]) for i in range(0, len(images), 16)]
    )
    factors = np.zeros((len(refs), 14), np.float32)
    for i, r in enumerate(refs):
        factors[i, key["assets"][r]["layout"]] = 1
        factors[i, 8 + key["assets"][r]["palette"]] = 1
    out["factors"] = unit(factors)
    out["factors-raw"] = factors
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, refs=refs, **out)
    return {k: dict(zip(refs, v)) for k, v in out.items()}


def fused(vec, names):
    refs = list(vec[names[0]])
    parts = [unit(np.stack([vec[n][r] for r in refs])) for n in names]
    return dict(zip(refs, unit(np.concatenate(parts, axis=1))))


def memory_scores(vectors, cal, pair):
    mem = [
        dict(
            id=r["image"],
            context=r["context"],
            vector=vectors[r["image"]],
            label=int(r["label"]),
        )
        for r in cal
    ]
    a, b = [
        rank_vector(vectors[pair[k]], mem, context=pair["context"])
        for k in ("left", "right")
    ]
    return None if a["score"] is None or b["score"] is None else a["score"] - b["score"]


def credit(gap, choice):
    if gap is None:
        return None
    if abs(gap) < 1e-9:
        return 0.5
    return float((gap > 0) == (choice == "left"))


def zero_fit(data):
    """Same memory rule as the frozen study, applied to each representation."""
    names = {n: (n,) for n in PERCEPTUAL + ("factors",)} | COMBOS
    rows = []
    for label, combo in names.items():
        per = {}
        for name, (spec, key, cal, pairs, vec) in data.items():
            v = fused(vec, combo)
            per[name] = [credit(memory_scores(v, cal, p), p["choice"]) for p in pairs]
        rows.append((label, per))
    return rows


def fit(x, y):
    """L2 logistic regression without intercept on mirrored pairs."""
    x2, y2 = np.concatenate([x, -x]), np.concatenate([y, 1 - y])

    def loss(w):
        z = x2 @ w
        return np.sum(np.logaddexp(0, z) - y2 * z) + LAMBDA * w @ w

    def grad(w):
        p = 1 / (1 + np.exp(-(x2 @ w)))
        return x2.T @ (p - y2) + 2 * LAMBDA * w

    return minimize(loss, np.zeros(x.shape[1]), jac=grad, method="L-BFGS-B").x


def pair_features(data):
    """One row per decisive primary pair across packets, with named feature groups."""
    rows = []
    for name, (spec, key, cal, pairs, vec) in data.items():
        for p in pairs:
            stack = []
            for b in PERCEPTUAL:
                g = memory_scores(vec[b], cal, p)
                stack.append(0.0 if g is None else g)
            f = vec["factors-raw"][p["left"]] - vec["factors-raw"][p["right"]]
            d = vec["described-raw"][p["left"]] - vec["described-raw"][p["right"]]
            brief = float(p["context"].startswith("Choose the arts"))
            rows.append(
                dict(
                    group=(name, p["project"]),
                    y=float(p["choice"] == "left"),
                    stack=np.array(stack),
                    factors=f,
                    factors_by_brief=np.concatenate([f * (1 - brief), f * brief]),
                    described=d,
                )
            )
    return rows


MODELS = {
    "memory-score stack (8 representations)": ("stack",),
    "design factors (layout + palette)": ("factors",),
    "design factors per brief": ("factors_by_brief",),
    "text-anchored descriptors": ("described",),
    "stack + factors": ("stack", "factors"),
    "stack + descriptors": ("stack", "described"),
}


def matrix(rows, parts):
    return np.stack([np.concatenate([r[k] for k in parts]) for r in rows])


def cross_validate(rows):
    """Leave one project out: both pairs of a project are predicted from all others."""
    y = np.array([r["y"] for r in rows])
    groups = [r["group"] for r in rows]
    out = {}
    for label, parts in MODELS.items():
        x = matrix(rows, parts)
        hits = []
        for g in dict.fromkeys(groups):
            test = np.array([h == g for h in groups])
            sd = x[~test].std(0) + 1e-9
            # Centre on zero so a missing difference still means no preference.
            w = fit(x[~test] / sd, y[~test])
            z = (x[test] / sd) @ w
            hits += [
                0.5 if abs(v) < 1e-9 else float((v > 0) == t)
                for v, t in zip(z, y[test])
            ]
        out[label] = hits
    return out


def interpret(rows):
    """Fit on everything once, only to describe which directions the model leans on."""
    y = np.array([r["y"] for r in rows])
    notes = {}
    for part, names in (
        ("stack", list(PERCEPTUAL)),
        (
            "factors",
            [f"layout {i}" for i in range(8)] + [f"palette {i}" for i in range(6)],
        ),
        ("described", PHRASES),
    ):
        x = matrix(rows, (part,))
        sd = x.std(0) + 1e-9
        w = fit(x / sd, y)
        order = np.argsort(-np.abs(w))
        notes[part] = [(names[i], round(float(w[i]), 3)) for i in order[:10]]
    return notes


def summary(hits):
    vals = [h for h in hits if h is not None]
    if not vals:
        return "n/a", 0, None
    k = sum(vals)
    p = binomtest(int(round(k)), len(vals), 0.5, alternative="greater").pvalue
    return f"{k:g}/{len(vals)}", len(vals), p


def main(packets, out):
    data = {}
    for path in packets:
        spec, key, cal, pairs = packet_rows(path)
        data[path.name] = (spec, key, cal, pairs, blocks(path, key))
        print(path.name, len(pairs), "decisive primary pairs", flush=True)
    lines = [
        "EXPLORATORY. Post hoc analysis of completed packets; nothing here was frozen.",
        "",
    ]
    lines.append(
        "A. Zero-fit memory rule (frozen-study scoring applied to each representation)"
    )
    lines.append(
        f"{'representation':34} "
        + "  ".join(f"{n:>20}" for n in data)
        + f"  {'pooled':>10}  p(one-sided)"
    )
    zf = zero_fit(data)
    for label, per in zf:
        pooled = [h for n in data for h in per[n]]
        s, _, p = summary(pooled)
        lines.append(
            f"{label:34} "
            + "  ".join(f"{summary(per[n])[0]:>20}" for n in data)
            + f"  {s:>10}  {'' if p is None else f'{p:.3f}'}"
        )
    rows = pair_features(data)
    lines += [
        "",
        f"B. Fitted, leave-one-project-out across {len(rows)} pairs ({len({r['group'] for r in rows})} projects)",
    ]
    for label, hits in cross_validate(rows).items():
        s, _, p = summary(hits)
        lines.append(f"{label:42} {s:>8}  p={p:.3f}")
    lines += [
        "",
        "C. Directions of the full-data fits (descriptive only, not validated)",
    ]
    for part, items in interpret(rows).items():
        lines.append(f"{part}: " + "; ".join(f"{n} {w:+.2f}" for n, w in items))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packets", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("private/fusion"))
    args = p.parse_args()
    main(args.packets, args.out)
