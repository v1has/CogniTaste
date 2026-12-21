"""Download chosen CC0 artworks from a candidate list and record their digests."""

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

HOST = "openaccess-cdn.clevelandart.org"
# The CDN rejects urllib's default agent; a generic research client name is enough.
AGENT = "CogniTaste-research/1.0"


def fetch(dest, ids, candidates):
    pool = {
        r["id"]: r
        for group in json.loads(candidates.read_text()).values()
        for r in group
    }
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for ident in ids:
        row = dict(pool[ident])
        url = urllib.parse.urlsplit(row["image_web"])
        if row["share_license_status"] != "CC0" or (url.scheme, url.hostname) != (
            "https",
            HOST,
        ):
            raise ValueError(f"Not an open-access CC0 image: {ident}")
        file = dest / f"{ident}.jpg"
        if not file.exists():
            part = file.with_suffix(".part")
            req = urllib.request.Request(
                row["image_web"], headers={"User-Agent": AGENT}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                part.write_bytes(r.read())
            with Image.open(part) as im:
                if im.format != "JPEG":
                    raise ValueError(f"Unexpected image format for {ident}")
                im.verify()
            part.replace(file)
        row["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        rows.append(row)
        print(ident, file.stat().st_size, flush=True)
    (dest / "sources.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("ids", nargs="+")
    p.add_argument(
        "--candidates", type=Path, default=Path("work/fresh-panel/candidates.json")
    )
    args = p.parse_args()
    fetch(args.dest, args.ids, args.candidates)
