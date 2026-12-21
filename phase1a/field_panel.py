"""Prepare and score a local, blinded commissioning study."""

import argparse
import csv
import hashlib
import json
import random
import secrets
from pathlib import Path

import numpy as np
from PIL import Image

from taste.panel import write_rows
from taste.retrieval import rank_vector

from .encoders import encoder
from .field_designs import BRIEFS, PROJECTS, PROJECTS_V2, design

# Per brief: projects for calibration, for the sign-gated reserve and for held-out pairs.
STUDIES = {
    "real-commissions-v1": dict(
        projects=PROJECTS,
        calibration=3,
        reserve=0,
        heldout=6,
        repeats=2,
        models=("clip-mid4", "aladin", "csd"),
        sources=Path("work/fresh-panel"),
    ),
    "real-commissions-v2": dict(
        projects=PROJECTS_V2,
        calibration=3,
        reserve=2,
        heldout=12,
        repeats=2,
        models=("clip-mid4", "aladin", "csd", "edges"),
        sources=Path("work/fresh-panel-02"),
    ),
}
CURRENT = "real-commissions-v2"
MODELS = STUDIES[CURRENT]["models"]
RESERVE_RULE = (
    "After the first calibration stage, reserve designs for a brief are shown in their fixed "
    "order only while that brief has no liked or no disliked design. Unshown reserve designs "
    "stay blank and are not used. Answered reserve designs join the calibration memory."
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def order_digest(rows, field):
    return hashlib.sha256(
        json.dumps(
            [{k: str(v) for k, v in r.items() if k != field} for r in rows],
            sort_keys=True,
        ).encode()
    ).hexdigest()


def lacking(cal, reserve):
    """Briefs that still need a reserve design: no like or no dislike, and reserve left."""
    signs = {}
    for r in cal + reserve:
        signs.setdefault(r["context"], set()).add(r["label"])
    return {
        r["context"]
        for r in reserve
        if not r["label"] and not {"1", "-1"} <= signs[r["context"]]
    }


def prepare(path, sources=None, study=CURRENT, seed=None):
    cfg = STUDIES[study]
    projects, sources = cfg["projects"], sources or cfg["sources"]
    per = cfg["calibration"] + cfg["reserve"] + cfg["heldout"]
    if len(projects) != per * len(BRIEFS):
        raise ValueError(f"{study} needs {per * len(BRIEFS)} projects")
    if path.exists():
        raise ValueError("A fresh packet directory is required")
    src = {r["id"]: r for r in json.loads((sources / "sources.json").read_text())}
    for ident, _, _ in projects:
        if (
            src[ident]["share_license_status"] != "CC0"
            or digest(sources / (ident + ".jpg")) != src[ident]["sha256"]
        ):
            raise ValueError(f"Unverified source {ident}")
    seed = secrets.randbits(64) if seed is None else seed
    rng = random.Random(seed)
    (path / "images").mkdir(parents=True)
    ids = list(range(100, 100 + 4 * len(projects)))
    rng.shuffle(ids)
    cal, reserve, held = [], [], []
    assets = {}
    for i, proj in enumerate(projects):
        ctx, idx = divmod(i, per)
        role = (
            "calibration"
            if idx < cfg["calibration"]
            else "reserve"
            if idx < cfg["calibration"] + cfg["reserve"]
            else "heldout"
        )
        calibrating = role != "heldout"
        with Image.open(sources / (proj[0] + ".jpg")) as f:
            art = f.convert("RGB")
        styles = list(range(4)) if calibrating else list(range(4, 8))
        rng.shuffle(styles)
        palette = rng.sample(range(6), 3)
        group = []
        for j, style in enumerate(styles):
            ref = f"images/{ids.pop()}.png"
            # One palette-matched pair and one contrasting pair per test project.
            col = palette[j % 3] if calibrating else palette[max(0, j - 1)]
            design(art, proj, ctx, style, col, i + 1).save(path / ref)
            assets[ref] = dict(
                project=proj[0],
                headline=proj[1],
                role=role,
                layout=style,
                palette=col,
                sha256=digest(path / ref),
            )
            if calibrating:
                rows = cal if role == "calibration" else reserve
                rows.append(dict(context=BRIEFS[ctx], image=ref, label=""))
            group.append(ref)
        if not calibrating:
            for a, b in (group[:2], group[2:]):
                if rng.randrange(2):
                    a, b = b, a
                held.append(dict(context=BRIEFS[ctx], left=a, right=b, choice=""))
    rng.shuffle(cal)
    if reserve:
        rng.shuffle(reserve)
    rng.shuffle(held)
    primaries = held.copy()
    repeats = []
    for ctx in BRIEFS:
        pool = [r for r in primaries if r["context"] == ctx]
        for orig in rng.sample(pool, cfg["repeats"]):
            twin = dict(orig, left=orig["right"], right=orig["left"])
            repeats.append((orig, twin))
            held.append(twin)
    while True:
        rng.shuffle(held)
        for i, r in enumerate(held, 1):
            r["trial"] = i
        if all(abs(a["trial"] - b["trial"]) >= 6 for a, b in repeats):
            break
    # Count the first presentation as primary, regardless of its left/right orientation.
    matches = [sorted([a["trial"], b["trial"]]) for a, b in repeats]
    write_rows(path / "calibration.csv", cal)
    if reserve:
        write_rows(path / "reserve.csv", reserve)
    write_rows(path / "held-out.csv", held)
    key = dict(seed=seed, study=study, assets=assets, sources=src, repeats=matches)
    (path / "key.json").write_text(json.dumps(key, indent=2))
    protocol = dict(
        study=study,
        models=cfg["models"],
        calibration=order_digest(cal, "label"),
        heldout=order_digest(held, "choice"),
        key_sha256=digest(path / "key.json"),
        primary="On primary left/right judgments compare signed contextual top-two mean-cosine differences. Exact ties split credit. Missing sign: unavailable.",
        secondary="Selective decision requires both Phase 0 evidence gates (.55 similarity, .015 absolute score) and a .015 pair margin.",
        exclusions="Repeated presentations, ties and skips are excluded from accuracy. Report repeat consistency, coverage and common answered pairs.",
    )
    if reserve:
        protocol.update(
            reserve=order_digest(reserve, "label"), reserve_rule=RESERVE_RULE
        )
    (path / "study.json").write_text(json.dumps(protocol, indent=2))


def cache(path):
    key = json.loads((path / "key.json").read_text())
    protocol = json.loads((path / "study.json").read_text())
    refs = sorted(key["assets"])
    for name in protocol["models"]:
        net = encoder(name)
        vectors = []
        for ref in refs:
            if digest(path / ref) != key["assets"][ref]["sha256"]:
                raise ValueError(ref)
            with Image.open(path / ref) as im:
                vectors.append(net.images([im])[0])
        np.savez_compressed(
            path / (name + ".npz"), refs=refs, vectors=np.stack(vectors)
        )
        del net
        print(name, len(refs), "ready", flush=True)
    protocol["cache_sha256"] = {
        m: digest(path / (m + ".npz")) for m in protocol["models"]
    }
    (path / "study.json").write_text(json.dumps(protocol, indent=2))


def score(path):
    spec = json.loads((path / "study.json").read_text())
    cal, held = read(path / "calibration.csv"), read(path / "held-out.csv")
    reserve = read(path / "reserve.csv") if "reserve" in spec else []
    if (
        any(r["label"] not in ("1", "0", "-1") for r in cal)
        or any(r["label"] not in ("", "1", "0", "-1") for r in reserve)
        or any(r["choice"] not in ("left", "right", "tie", "skip") for r in held)
        or lacking(cal, reserve)
    ):
        raise ValueError("Finish both stages before scoring")
    if (
        order_digest(cal, "label"),
        order_digest(held, "choice"),
        digest(path / "key.json"),
    ) != (spec["calibration"], spec["heldout"], spec["key_sha256"]) or (
        reserve and order_digest(reserve, "label") != spec["reserve"]
    ):
        raise ValueError("Packet order or provenance differs from the frozen study")
    key = json.loads((path / "key.json").read_text())
    trials = {int(r["trial"]): r for r in held}
    repeated = {b for _, b in key["repeats"]}
    references = cal + [r for r in reserve if r["label"]]

    def selection(r):
        return r.get(r["choice"], r["choice"])

    consistency = [
        selection(trials[a]) == selection(trials[b])
        for a, b in key["repeats"]
        if "skip" not in (trials[a]["choice"], trials[b]["choice"])
    ]
    results = []
    for name in spec["models"]:
        p = path / (name + ".npz")
        if digest(p) != spec["cache_sha256"][name]:
            raise ValueError("Frozen vectors changed")
        with np.load(p, allow_pickle=False) as z:
            vec = dict(zip(z["refs"], z["vectors"], strict=True))
        mem = [
            dict(
                id=r["image"],
                context=r["context"],
                vector=vec[r["image"]],
                label=int(r["label"]),
            )
            for r in references
        ]
        for n, r in trials.items():
            if n in repeated:
                continue
            a, b = [
                rank_vector(vec[r[k]], mem, context=r["context"])
                for k in ("left", "right")
            ]
            gap = (
                None
                if a["score"] is None or b["score"] is None
                else a["score"] - b["score"]
            )
            forced = (
                "unavailable"
                if gap is None
                else "tie"
                if abs(gap) < 1e-6
                else "left"
                if gap > 0
                else "right"
            )
            selective = (
                forced
                if gap is not None
                and abs(gap) >= 0.015
                and not (a["reason"] or b["reason"])
                else "abstain"
            )
            results.append(
                dict(
                    encoder=name,
                    trial=n,
                    context=r["context"],
                    actual=r["choice"],
                    forced=forced,
                    selective=selective,
                    margin=gap,
                )
            )
    write_rows(path / "scored.csv", results)
    eligible = [r for r in results if r["actual"] in ("left", "right")]
    common = set.intersection(
        *[
            {
                r["trial"]
                for r in eligible
                if r["encoder"] == m and r["selective"] != "abstain"
            }
            for m in spec["models"]
        ]
    )

    def tally(rows, field):
        return f"{sum(0.5 if r[field] == 'tie' else int(r[field] == r['actual']) for r in rows):g}/{len(rows)}"

    lines = [
        f"Reversed-repeat agreement: {sum(consistency)}/{len(consistency)}",
        "Correct / evaluated pairs. Ties and skips in your primary choices are excluded.",
        "",
    ]
    for ctx in dict.fromkeys(r["context"] for r in references):
        labels = [r["label"] for r in references if r["context"] == ctx]
        lines.append(
            f"{ctx} References: {labels.count('1')} liked, {labels.count('-1')} disliked, {labels.count('0')} neutral."
        )
    lines.append("")
    for m in spec["models"]:
        e = [r for r in eligible if r["encoder"] == m]
        lines.append(
            f"{m}: forced {tally([r for r in e if r['forced'] != 'unavailable'], 'forced')}; selective {tally([r for r in e if r['selective'] != 'abstain'], 'selective')} of {len(e)} decisive pairs; shared answered pairs {tally([r for r in e if r['trial'] in common], 'selective')}."
        )
    primaries = len(trials) - len(repeated)
    lines.append(
        f"\nThis is one participant across {primaries} primary pairs. Pairs within a project are related."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "cache", "score"])
    p.add_argument("packet", type=Path)
    p.add_argument("--study", choices=sorted(STUDIES), default=CURRENT)
    p.add_argument("--sources", type=Path, help="defaults to the study's source folder")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.packet, args.sources, args.study)
    elif args.action == "cache":
        cache(args.packet)
    else:
        print(score(args.packet))
