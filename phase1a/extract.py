"""Measure each configuration in its own process and cache raw embeddings by ID."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from PIL import Image

from .dataset import IMAGES, OUT, load
from .encoders import encoder

RESULTS = Path("phase1a/results")
NAMES = (
    "pixels",
    "edges",
    "mixed",
    "clip-int8",
    "clip-final",
    "clip-mid4",
    "aladin",
    "csd",
)
PANEL = (0, 3, 6, 9)


def selected(r):
    return r["split"] != "train" and r["recipe"] in PANEL


def extract(name, full=False):
    RESULTS.mkdir(exist_ok=True)
    start = perf_counter()
    model = encoder(name)
    init = perf_counter() - start
    rows = load()
    if not full and name not in ("clip-final",):
        rows = [r for r in rows if selected(r)]
    timings = []
    vec = []
    for r in rows:
        with Image.open(IMAGES / (r["id"] + ".png")) as src:
            im = src.convert("RGB")
        if hashlib.sha256(im.tobytes()).hexdigest() != r["rgb_sha256"]:
            raise ValueError(r["id"])
        start = perf_counter()
        v = model.images([im])[0]
        timings.append((perf_counter() - start) * 1000)
        if not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v), 1, atol=0.001):
            raise ValueError("Invalid embedding")
        vec.append(v)
    peak = psutil.Process().memory_info()
    if sys.platform == "win32":
        rss = peak.peak_wset
    else:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    np.savez_compressed(
        RESULTS / (name + ".npz"),
        ids=[r["id"] for r in rows],
        vectors=np.stack(vec),
        manifest=hashlib.sha256(
            (OUT / "manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    )
    stats = dict(
        name=name,
        count=len(rows),
        dim=len(vec[0]),
        init_s=init,
        median_ms=float(np.median(timings[1:])),
        p95_ms=float(np.percentile(timings[1:], 95)),
        peak_mib=rss / 2**20,
        platform=platform.platform(),
        timings_ms=timings,
    )
    (RESULTS / (name + ".json")).write_text(json.dumps(stats))
    print(
        name,
        len(rows),
        round(stats["median_ms"], 2),
        "ms",
        round(stats["peak_mib"]),
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=NAMES)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    extract(args.name, args.full)
