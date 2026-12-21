"""Optional local-only replay of a completed packet. No universal training."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

from taste.panel import score

from .encoders import encoder


def replay(path):
    for filename, field, allowed in [
        ("calibration.csv", "label", {"-1", "0", "1"}),
        ("held-out.csv", "choice", {"left", "right", "tie", "skip"}),
    ]:
        with (path / filename).open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows or any(r[field] not in allowed for r in rows):
            raise ValueError("Finish the packet before scoring")
    key = json.loads((path / "key.json").read_text())
    extras = {}
    for name in ("edges", "mixed", "clip-mid4", "aladin", "csd"):
        net = encoder(name)
        extra = {}
        for identifier, relative in key["mapping"].items():
            with Image.open(path / relative) as im:
                extra[identifier] = net.images([im])[0]
        extras[name] = extra
        del net
    score(path, additional=extras, output_file="phase1a-scored.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("packet", type=Path)
    replay(p.parse_args().packet)
