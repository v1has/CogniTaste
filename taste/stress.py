"""Probe abstention with actual off-distribution images and sparse/contradictory evidence."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .encode import Onnx, Pixels
from .evaluate import dump
from .retrieval import rank_vector
from .specimens import ROOT


def main():
    probes = {
        name: Image.new("RGB", (256, 256), color)
        for name, color in [("flat-gray", "#777777"), ("familiar-cream", "#f1e7d5")]
    }
    rng = np.random.default_rng(17)
    probes["noise"] = Image.fromarray(
        rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    )
    with Image.open(ROOT / "fish-paper-web-base.png") as im:
        probes["held-out-web"] = im.copy()
    rows = json.loads(Path("results/specimens.json").read_text())
    out = []
    for name in ("clip-int8", "siglip-int8", "pixels"):
        encoder = Pixels(name) if name == "pixels" else Onnx(name)
        with np.load(Path("results") / (name + ".npz")) as archive:
            memories = [
                dict(
                    vector=v,
                    id=r["id"],
                    label=1 if r["style"] in ("paper", "mint") else -1,
                    context="library",
                )
                for r, v in zip(rows, archive["images"], strict=True)
                if r["subject"] == "leaf"
                and r["domain"] == "cover"
                and r["change"] == "base"
            ]
        for key, im in probes.items():
            q = encoder.images([im])[0]
            for scenario, context, mem in [
                ("known", "library", memories),
                ("unknown-context", "shop", memories),
                ("positive-only", "library", memories[:1]),
                (
                    "contradictory-copies",
                    "library",
                    memories
                    + [
                        dict(m, id="copy-" + m["id"], label=-m["label"])
                        for m in memories
                    ],
                ),
            ]:
                result = rank_vector(q, mem, context=context)
                out.append(
                    dict(
                        encoder=name,
                        query=key,
                        scenario=scenario,
                        score=result["score"],
                        reason=result["reason"],
                    )
                )
    dump("stress.csv", out)


if __name__ == "__main__":
    main()
