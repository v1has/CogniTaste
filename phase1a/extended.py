"""Check whether a four-recipe panel hides shortcuts across all sixteen recipes."""

import hashlib

from PIL import Image

from .benchmark import cached, evaluate, summarize, write
from .dataset import IMAGES, load
from .encoders import encoder
from .extract import RESULTS


def main():
    rows = [r for r in load() if r["split"] in ("test", "domain")]
    scores = []
    for name in ("pixels", "edges", "mixed", "clip-final"):
        if name == "clip-final":
            vectors = cached(name)
        else:
            model = encoder(name)
            vectors = {}
            for r in rows:
                with Image.open(IMAGES / (r["id"] + ".png")) as im:
                    if hashlib.sha256(im.tobytes()).hexdigest() != r["rgb_sha256"]:
                        raise ValueError(r["id"])
                    vectors[r["id"]] = model.images([im])[0]
        scores += evaluate(
            name, vectors, rows, splits=("test", "domain"), recipes=range(16)
        )
    write(RESULTS / "extended-trials.csv", scores)
    write(RESULTS / "extended-summary.csv", summarize(scores))


if __name__ == "__main__":
    main()
