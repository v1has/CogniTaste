"""Portable lossless pixel packs for reruns across FreeType/rasterizer builds."""

import argparse
import hashlib
from collections import defaultdict

import numpy as np
from PIL import Image

from .dataset import IMAGES, OUT, load


def run(action):
    families = defaultdict(lambda: defaultdict(list))
    for row in load():
        families[row["template"]][row["group"]].append(row)
    dest = OUT / "pixels"
    dest.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True, parents=True)
    for template, groups in families.items():
        file = dest / (template.replace("/", "-") + ".npz")
        if action == "pack":
            arrays = {}
            for group, rows in groups.items():
                images = []
                for r in rows:
                    with Image.open(IMAGES / (r["id"] + ".png")) as im:
                        arr = np.asarray(im.convert("RGB"))
                    if hashlib.sha256(arr.tobytes()).hexdigest() != r["rgb_sha256"]:
                        raise ValueError(r["id"])
                    images.append(arr)
                stack = np.stack(images)
                stack[1:] ^= stack[0]
                arrays[group] = stack
            np.savez_compressed(file, **arrays)
        else:
            with np.load(file, allow_pickle=False) as archive:
                for group, rows in groups.items():
                    stack = archive[group]
                    stack[1:] ^= stack[0]
                    for arr, r in zip(stack, rows, strict=True):
                        if hashlib.sha256(arr.tobytes()).hexdigest() != r["rgb_sha256"]:
                            raise ValueError(r["id"])
                        if action == "unpack":
                            Image.fromarray(arr).save(IMAGES / (r["id"] + ".png"))
    print(action, "complete", len(families), "template packs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["pack", "verify", "unpack"])
    run(p.parse_args().action)
