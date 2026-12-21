"""Post-hoc control for the subject name written on every original specimen."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .encode import Onnx, Pixels, unit
from .evaluate import dump, perception
from .specimens import PALETTES, ROOT, STYLES


def main():
    rows = [
        r
        for r in json.loads(Path("results/specimens.json").read_text())
        if r["change"] == "base"
    ]
    images = []
    for r in rows:
        with Image.open(ROOT / (r["id"] + ".png")) as source:
            im = source.copy()
        ImageDraw.Draw(im).rectangle(
            (17, 144, 238, 191), fill=PALETTES[STYLES.index(r["style"])][0]
        )
        images.append(im)
    scores = []
    blocks = {}
    for name in ("clip-int8", "siglip-int8", "pixels", "hybrid"):
        if name == "hybrid":
            vectors = unit(
                np.concatenate([blocks["clip-int8"], blocks["pixels"]], axis=1)
            )
        else:
            enc = Pixels(name) if name == "pixels" else Onnx(name)
            vectors = np.concatenate([enc.images([im]) for im in images])
        blocks[name] = vectors
        scores += perception(name, vectors, rows)[0]
    dump("without-subject-lettering.csv", scores)


if __name__ == "__main__":
    main()
