"""Recompute all quality comparisons from the archived vectors without model weights."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .encode import unit
from .retrieval import rank_vector
from .specimens import ROOT, SUBJECTS

OUT = Path("results")
LIKES = {"library": {"paper", "mint"}, "concert": {"pulse", "ink"}}
STRATEGIES = [
    "raw",
    "nearest",
    "centroid",
    "context-centroid",
    "clusters",
    "context-knn",
]


def dump(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def win(a, b):
    return 0.5 if abs(a - b) < 1e-6 else float(a > b)


def perception(name, v, rows):
    sims = np.clip(v @ v.T, -1, 1)
    base = [i for i, r in enumerate(rows) if r["change"] == "base"]
    data, probes = [], []
    for i in base:
        r = rows[i]
        for cross in (False, True):
            pool = [j for j in base if (rows[j]["domain"] != r["domain"]) == cross]
            style = [
                j
                for j in pool
                if rows[j]["style"] == r["style"] and rows[j]["subject"] != r["subject"]
            ]
            subject = [
                j
                for j in pool
                if rows[j]["style"] != r["style"] and rows[j]["subject"] == r["subject"]
            ]
            scores = [
                win(sims[i, a], sims[i, b])
                for a, b in itertools.product(style, subject)
            ]
            candidates = style + subject
            best = max(candidates, key=lambda k: sims[i, k])
            data.append(
                dict(
                    encoder=name,
                    anchor=r["id"],
                    cross_domain=int(cross),
                    triplets=len(scores),
                    style_win=np.mean(scores),
                    top=rows[best]["id"],
                    margin=float(sims[i, style].mean() - sims[i, subject].mean()),
                )
            )
        for j, p in enumerate(rows):
            if p["change"] != "base" and all(
                r[k] == p[k] for k in ("style", "subject", "domain")
            ):
                probes.append(
                    dict(
                        encoder=name,
                        anchor=r["id"],
                        change=p["change"],
                        distance=float(1 - sims[i, j]),
                    )
                )
    return data, probes


def task(name, v, rows):
    # First three subjects supply feedback. The other three are query-only.
    calibration = [
        i
        for i, r in enumerate(rows)
        if r["subject"] in SUBJECTS[:3]
        and r["change"] == "base"
        and r["domain"] == "cover"
    ]
    test = [
        i
        for i, r in enumerate(rows)
        if r["subject"] in SUBJECTS[3:] and r["change"] == "base"
    ]
    memories = [
        dict(
            id=rows[i]["id"],
            context=ctx,
            label=1 if rows[i]["style"] in styles else -1,
            vector=v[i],
        )
        for ctx, styles in LIKES.items()
        for i in calibration
    ]
    scores = []
    for scenario in (
        "single-context",
        "reversed-contexts",
        "sparse",
        "stale",
        "updated",
    ):
        contexts = ["library"] if scenario != "reversed-contexts" else list(LIKES)
        mem = (
            memories
            if scenario == "reversed-contexts"
            else [m for m in memories if m["context"] == "library"]
        )
        if scenario == "sparse":
            mem = [m for m in mem if m["id"].startswith("leaf-")][:2]
        if scenario == "updated":
            mem = [dict(m, label=-m["label"]) for m in mem]
        for ctx in contexts:
            for i in test:
                r = rows[i]
                truth = int(r["style"] in LIKES[ctx])
                if scenario in ("updated", "stale"):
                    truth = 1 - truth
                for method in STRATEGIES:
                    result = rank_vector(v[i], mem, method, ctx)
                    scores.append(
                        dict(
                            encoder=name,
                            scenario=scenario,
                            context=ctx,
                            method=method,
                            id=r["id"],
                            domain=r["domain"],
                            subject=r["subject"],
                            liked=truth,
                            score=result["score"],
                            abstain=int(result["reason"] is not None),
                        )
                    )
    return scores


def summarize(scores):
    fields = ["encoder", "scenario", "context", "method", "domain"]

    def key(row):
        return tuple(row[k] for k in fields)

    out = []
    for k, items in itertools.groupby(sorted(scores, key=key), key=key):
        items = list(items)
        pairs = [
            (p, n)
            for p in items
            for n in items
            if p["subject"] == n["subject"] and p["liked"] and not n["liked"]
        ]
        decided, all_wins = [], []
        for p, n in pairs:
            if p["score"] is None or n["score"] is None:
                continue
            val = win(p["score"], n["score"])
            all_wins.append(val)
            if not (p["abstain"] or n["abstain"]):
                decided.append(val)
        out.append(
            dict(
                zip(fields, k),
                pairs=len(pairs),
                forced_win=np.mean(all_wins) if all_wins else "",
                coverage=len(decided) / len(pairs),
                selective_win=np.mean(decided) if decided else "",
            )
        )
    return out


def main():
    rows = json.loads((OUT / "specimens.json").read_text())
    vectors = {}
    grounding = []
    for name in [
        "palette",
        "contrast",
        "spatial",
        "pixels",
        "clip-int8",
        "clip-fp32",
        "siglip-int8",
    ]:
        with np.load(OUT / (name + ".npz"), allow_pickle=False) as archive:
            if list(archive["ids"]) != [r["id"] for r in rows]:
                raise ValueError("Vector rows differ from the specimen manifest")
            vectors[name] = archive["images"]
            if "texts" in archive:
                sim = vectors[name] @ archive["texts"].T
                for i, r in enumerate(rows):
                    grounding.append(
                        dict(
                            encoder=name,
                            id=r["id"],
                            subject=r["subject"],
                            predicted=SUBJECTS[int(sim[i].argmax())],
                        )
                    )
    vectors["hybrid"] = unit(
        np.concatenate([vectors["clip-int8"], vectors["pixels"]], axis=1)
    )
    # A perfect subject identifier isolates what pure semantic retrieval can achieve.
    vectors["subject-oracle"] = np.eye(len(SUBJECTS))[
        np.array([SUBJECTS.index(r["subject"]) for r in rows])
    ]
    data, probes, scores, conflicts = [], [], [], []
    for name, v in vectors.items():
        perf, probe = perception(name, v, rows)
        data += perf
        probes += probe
        scores += task(name, v, rows)
        # Counterbalance subject in both choices. The query borrows pulse's palette
        # while retaining paper's lettering and composition.
        index = {r["id"]: i for i, r in enumerate(rows)}
        for source, target in itertools.permutations(SUBJECTS, 2):
            q = v[index[f"{source}-paper-cover-palette"]]
            structure = float(v[index[f"{target}-paper-cover-base"]] @ q)
            color = float(v[index[f"{target}-pulse-cover-base"]] @ q)
            conflicts.append(
                dict(
                    encoder=name,
                    source=source,
                    target=target,
                    structure=structure,
                    palette=color,
                    structure_win=win(structure, color),
                )
            )
    # Same preference tasks for fixed random rankings and a manual fixed paper/mint style rule.
    rng = np.random.default_rng(2026)
    for row in list(scores):
        if row["encoder"] == "subject-oracle" and row["method"] == "raw":
            style = row["id"].split("-")[1]
            for name, value in [
                ("random", rng.random()),
                ("manual", float(style in LIKES["library"])),
            ]:
                scores.append(
                    dict(row, encoder=name, method=name, score=value, abstain=0)
                )
    dump("perception.csv", data)
    dump("palette-conflicts.csv", conflicts)
    dump("interventions.csv", probes)
    dump("preference-scores.csv", scores)
    dump("preference-summary.csv", summarize(scores))
    dump("text-grounding.csv", grounding)
    fp, q = vectors["clip-fp32"], vectors["clip-int8"]

    def top(v):
        sim = v @ v.T
        np.fill_diagonal(sim, -np.inf)
        return sim.argmax(axis=1)

    a, b = top(fp), top(q)
    dump(
        "quantization.csv",
        [
            dict(
                id=r["id"],
                paired_cos=float(fp[i] @ q[i]),
                fp_neighbor=rows[a[i]]["id"],
                q_neighbor=rows[b[i]]["id"],
            )
            for i, r in enumerate(rows)
        ],
    )
    if ROOT.exists():
        # Show matched candidate pools for one concrete cross-domain retrieval failure or success.
        query = "fish-paper-cover-base"
        canvas = Image.new("RGB", (4 * 192, 222), "white")
        draw = ImageDraw.Draw(canvas)
        for col, name in enumerate(["query", "clip-int8", "siglip-int8", "hybrid"]):
            match = (
                query
                if col == 0
                else next(
                    r["top"]
                    for r in data
                    if r["encoder"] == name
                    and r["anchor"] == query
                    and r["cross_domain"]
                )
            )
            with Image.open(ROOT / (match + ".png")) as im:
                canvas.paste(im.resize((192, 192)), (col * 192, 0))
            draw.text((col * 192 + 4, 195), name, fill="black")
            draw.text((col * 192 + 4, 208), match, fill="black")
        canvas.save(OUT / "retrieval.png")


if __name__ == "__main__":
    main()
