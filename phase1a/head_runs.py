"""Reproduce the six inexpensive universal fits on CPU and retain public metrics."""

from pathlib import Path

from .extract import RESULTS
from .train import main

if __name__ == "__main__":
    for mode in ("projection", "triplet"):
        for seed in (19, 37, 71):
            main(mode, seed=seed)
            run = f"{mode}-{seed}"
            dest = RESULTS / "trained" / run
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("metrics.json", "trials.csv"):
                (dest / name).write_bytes(
                    (Path("work/training") / run / name).read_bytes()
                )
