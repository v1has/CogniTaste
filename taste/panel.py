"""Create and score a private, blinded, single-participant calibration packet."""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np

from .encode import unit
from .retrieval import rank_vector
from .specimens import DOMAINS, ROOT, STYLES, SUBJECTS


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare(path, seed):
    rng = random.Random(seed)
    if path.exists():
        raise ValueError(
            "Choose a new packet directory to preserve existing responses."
        )
    rows = json.loads(Path("results/specimens.json").read_text())
    ids = [r["id"] for r in rows if r["change"] == "base"]
    rng.shuffle(ids)
    mapping = {key: f"images/{i:03}.png" for i, key in enumerate(ids, 1)}
    sources = [ROOT / (k + ".png") for k in ids]
    if not all(p.is_file() for p in sources):
        raise ValueError("Run python -m taste.specimens before preparing a packet")
    (path / "images").mkdir(parents=True)
    for k, src in zip(ids, sources, strict=True):
        shutil.copyfile(src, path / mapping[k])
    cal, held = [], []
    for ctx in ("library", "concert"):
        for subject in SUBJECTS[:3]:
            for style in STYLES:
                cal.append(
                    dict(
                        context=ctx,
                        image=mapping[f"{subject}-{style}-cover-base"],
                        label="",
                    )
                )
        for subject in SUBJECTS[3:]:
            for domain in DOMAINS:
                styles = list(STYLES)
                rng.shuffle(styles)
                for s, t in [styles[:2], styles[2:]]:
                    held.append(
                        dict(
                            context=ctx,
                            left=mapping[f"{subject}-{s}-{domain}-base"],
                            right=mapping[f"{subject}-{t}-{domain}-base"],
                            choice="",
                        )
                    )
    rng.shuffle(cal)
    rng.shuffle(held)
    originals = list(held)
    repeats = []
    for original in rng.sample(originals, 4):
        twin = dict(original, left=original["right"], right=original["left"])
        repeats.append((original, twin))
        held.append(twin)
    rng.shuffle(held)
    for i, row in enumerate(held):
        row["trial"] = i + 1
    key = dict(
        mapping=mapping,
        seed=seed,
        repeats=[(a["trial"], b["trial"]) for a, b in repeats],
    )
    (path / "key.json").write_text(json.dumps(key, indent=2))
    write_rows(path / "calibration.csv", cal)
    write_rows(path / "held-out.csv", held)


def score(path, additional=None, output_file="scored.csv"):
    def read(name):
        with (path / name).open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    key = json.loads((path / "key.json").read_text())
    lookup = {file: id for id, file in key["mapping"].items()}
    cal, held = read("calibration.csv"), read("held-out.csv")
    if any(r["label"] not in ("-1", "0", "1") for r in cal):
        raise ValueError("Complete every calibration label with -1, 0 or 1")
    if any(r["choice"] not in ("left", "right", "tie", "skip") for r in held):
        raise ValueError("Complete every held-out choice with left, right, tie or skip")
    by_trial = {int(r["trial"]): r for r in held}
    excluded = {b for a, b in key["repeats"]}

    def chosen(row):
        return row.get(row["choice"], row["choice"])

    consistency = [
        chosen(by_trial[a]) == chosen(by_trial[b])
        for a, b in key["repeats"]
        if "skip" not in [by_trial[a]["choice"], by_trial[b]["choice"]]
    ]
    print("Repeat agreement:", sum(consistency), "/", len(consistency))
    vectors = {}
    for name in ("pixels", "clip-int8"):
        with np.load(Path("results") / (name + ".npz")) as f:
            vectors[name] = dict(zip(f["ids"], f["images"], strict=True))
    vectors["hybrid"] = {
        i: unit(np.concatenate([v, vectors["clip-int8"][i]]))
        for i, v in vectors["pixels"].items()
    }
    if additional:
        vectors.update(additional)
    records = []
    for name, emb in vectors.items():
        mem = [
            dict(
                id=r["image"],
                context=r["context"],
                label=int(r["label"]),
                vector=emb[lookup[r["image"]]],
            )
            for r in cal
        ]
        for r in held:
            if int(r["trial"]) in excluded:
                continue
            a, b = [
                rank_vector(emb[lookup[r[s]]], mem, context=r["context"])
                for s in ("left", "right")
            ]
            decision = "abstain"
            if (
                a["reason"] is None
                and b["reason"] is None
                and abs(a["score"] - b["score"]) >= 0.015
            ):
                decision = "left" if a["score"] > b["score"] else "right"
            records.append(
                dict(
                    encoder=name,
                    trial=r["trial"],
                    context=r["context"],
                    actual=r["choice"],
                    decision=decision,
                )
            )
    write_rows(path / output_file, records)
    for name in vectors:
        eligible = [
            r
            for r in records
            if r["encoder"] == name and r["actual"] in ("left", "right")
        ]
        decided = [r for r in eligible if r["decision"] != "abstain"]
        print(
            name,
            "correct / answered / decisive judgments:",
            sum(r["actual"] == r["decision"] for r in decided),
            len(decided),
            len(eligible),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "score"])
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, default=9327)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.directory, args.seed)
    else:
        score(args.directory)
