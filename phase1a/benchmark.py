"""Evaluate design-factor retrieval separately from subject retrieval. Higher cosine wins."""

import argparse
import csv
import hashlib
from collections import defaultdict

import numpy as np

from .dataset import AXES, OUT, load
from .extract import NAMES, PANEL, RESULTS, selected


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare(a, b):
    return 0.5 if abs(a - b) < 1e-6 else float(a > b)


def evaluate(
    name, vectors, rows, splits=("validation", "test", "domain"), recipes=PANEL
):
    groups = defaultdict(dict)
    for r in rows:
        gallery_needed = "domain" in splits and r["split"] == "test"
        if r["recipe"] not in recipes or (
            r["split"] not in splits and not gallery_needed
        ):
            continue
        if r["id"] not in vectors:
            raise ValueError(f"Missing {name} vector for {r['id']}")
        groups[r["group"]][r["variant"]] = r
    anchors = [
        g["base"]
        for g in groups.values()
        if "base" in g and g["base"]["split"] in splits
    ]
    reference = [
        r
        for g in groups.values()
        for role, r in g.items()
        if role in ("base", "semantic")
    ]
    trials = []
    for a in anchors:
        g = groups[a["group"]]
        if len(g) != 8:
            raise ValueError(f"Incomplete group {a['group']}")
        q = vectors[a["id"]]
        sim = {k: float(q @ vectors[r["id"]]) for k, r in g.items()}
        row = dict(
            model=name,
            split=a["split"],
            domain=a["domain"],
            anchor=a["id"],
            fixed_style_win=compare(sim["semantic"], sim["other"]),
            three_cues_win=compare(sim["color"], sim["color-match"]),
            semantic_delta=1 - sim["semantic"],
        )
        for k in AXES:
            row[k + "_delta"] = 1 - sim[k]
            row[k + "_over_subject"] = compare(sim["semantic"], sim[k])
        # Packaging uses the other test domains as gallery. Validation never uses test.
        gallery_split = "test" if a["split"] == "domain" else a["split"]
        # Both candidates have the same other subject, template and palette for
        # each noncolor axis. Only one has the query's original target property.
        families = [
            other
            for other in groups.values()
            if other["base"]["split"] == gallery_split
            and other["base"]["domain"] != a["domain"]
            and other["base"]["recipe"] == a["recipe"]
            and other["base"]["subject"] != a["subject"]
        ]
        for k in AXES:
            comparisons = [
                compare(
                    float(q @ vectors[f["base"]["id"]]), float(q @ vectors[f[k]["id"]])
                )
                for f in families
            ]
            if not comparisons:
                raise ValueError("Empty controlled gallery")
            row[k + "_transfer_win"] = float(np.mean(comparisons))
        row["noncolor_win"] = float(
            np.mean([row[k + "_transfer_win"] for k in ("font", "layout", "texture")])
        )
        pool = [
            r
            for r in reference
            if r["split"] == gallery_split and r["domain"] != a["domain"]
        ]
        for target, exclude in [("recipe", "subject"), ("subject", "recipe")]:
            candidates = [r for r in pool if r[exclude] != a[exclude]]
            truth = np.array([r[target] == a[target] for r in candidates])
            if not truth.any():
                raise ValueError(f"No eligible {target} match for {a['id']}")
            similarities = np.array([q @ vectors[r["id"]] for r in candidates])
            # Expected top-1 credit under uniformly broken numerical ties.
            first = similarities >= similarities.max() - 1e-6
            row[target + "_hit"] = float(truth[first].mean())
            row[target + "_chance"] = float(truth.mean())
            row[target + "_neighbor"] = candidates[int(similarities.argmax())]["id"]
        trials.append(row)
    return trials


def summarize(trials):
    grouped = defaultdict(list)
    for r in trials:
        grouped[r["model"], r["split"]].append(r)
    summary = []
    for (model, split), rs in grouped.items():
        numeric = [k for k, v in rs[0].items() if isinstance(v, float)]
        summary.append(
            dict(
                model=model,
                split=split,
                anchors=len(rs),
                **{k: float(np.mean([r[k] for r in rs])) for k in numeric},
            )
        )
    return summary


def cached(name):
    expected = hashlib.sha256(
        (OUT / "manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    with np.load(RESULTS / (name + ".npz"), allow_pickle=False) as z:
        if str(z["manifest"]) != expected:
            raise ValueError(f"Stale cache for {name}")
        return dict(zip(z["ids"], z["vectors"], strict=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    args = p.parse_args()
    rows = [r for r in load() if selected(r)]
    trials = [r for model in args.models for r in evaluate(model, cached(model), rows)]
    write(RESULTS / "trials.csv", trials)
    write(RESULTS / "summary.csv", summarize(trials))
