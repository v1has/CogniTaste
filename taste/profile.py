"""Single-file local preference store. Feedback is authoritative; vectors are disposable."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .aesthetic import Aesthetic
from .encode import Onnx, Pixels
from .models import MODELS, VARIANTS
from .retrieval import rank_vector

DIMENSIONS = {
    "clip-int8": 512,
    "clip-fp32": 512,
    "siglip-int8": 768,
    "pixels": 656,
    "edges": 384,
    "mixed": 896,
    "clip-mid4": 1536,
}


def space(name):
    if name in VARIANTS:
        repo, rev = MODELS[VARIANTS[name][0]]
        return f"{repo}@{rev}/{name}/rgb-pool-unit-v1"
    if name == "pixels":
        return "cognitaste/pixels@1/rgb-hist-grid-unit"
    if name in ("edges", "mixed"):
        return f"cognitaste/{name}@1/128px-hog-lbp-unit"
    if name == "clip-mid4":
        from phase1a.assets import CLIP_REV

        return f"openai/clip-vit-base-patch32@{CLIP_REV}/fp32-block4-patch-mean-std-unit-v1"
    raise ValueError(name)


class Profile:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        version = self.db.execute("pragma user_version").fetchone()[0]
        existing = self.db.execute(
            "select name from sqlite_master where type='table'"
        ).fetchall()
        if version not in (0, 1) or (version == 0 and existing):
            self.close()
            raise ValueError(f"Unsupported profile version {version}")
        self.db.executescript("""
          BEGIN IMMEDIATE;
          CREATE TABLE IF NOT EXISTS feedback(seq INTEGER PRIMARY KEY, asset TEXT NOT NULL,
            context TEXT NOT NULL, label INTEGER NOT NULL CHECK(label IN (-1,0,1)), at TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS cache(asset TEXT NOT NULL, space TEXT NOT NULL, dim INTEGER NOT NULL,
            vector BLOB NOT NULL, PRIMARY KEY(asset,space));
          PRAGMA user_version=1;
          COMMIT;
        """)

    def close(self):
        self.db.close()

    def _cache(self, asset, name, vector):
        vector = np.asarray(vector, dtype="<f4")
        if (
            vector.ndim != 1
            or not np.isfinite(vector).all()
            or not np.isclose(np.linalg.norm(vector), 1, atol=1e-4)
        ):
            raise ValueError("Expected a finite unit vector")
        if len(vector) != DIMENSIONS[name]:
            raise ValueError("Unexpected encoder dimension")
        self.db.execute(
            "insert or replace into cache values(?,?,?,?)",
            (asset, space(name), len(vector), vector.tobytes()),
        )

    def rebuild(self, asset, name, vector):
        with self.db:
            if not self.db.execute(
                "select 1 from feedback where asset=? limit 1", (asset,)
            ).fetchone():
                raise ValueError("No feedback matches this original file's digest")
            self._cache(asset, name, vector)

    def record(self, asset, context, label, name, vector):
        with self.db:
            self._cache(asset, name, vector)
            self.db.execute(
                "insert into feedback(asset,context,label,at) values(?,?,?,?)",
                (asset, context, label, datetime.now(timezone.utc).isoformat()),
            )

    def memories(self, name):
        rows = self.db.execute(
            """
          WITH latest AS (SELECT asset,context,max(seq) seq FROM feedback GROUP BY asset,context)
          SELECT f.asset,f.context,f.label,c.dim,c.vector FROM latest
          JOIN feedback f ON latest.seq=f.seq LEFT JOIN cache c ON c.asset=f.asset AND c.space=?
          WHERE f.label!=0 ORDER BY f.seq""",
            (space(name),),
        )
        memories = []
        for asset, ctx, label, dim, blob in rows:
            if blob is None:
                raise ValueError(
                    f"Rebuild the {name} cache from the original for {asset}"
                )
            v = np.frombuffer(blob, dtype="<f4")
            if (
                len(v) != dim
                or dim != DIMENSIONS[name]
                or not np.isclose(np.linalg.norm(v), 1, atol=1e-4)
            ):
                raise ValueError("Invalid cache entry")
            memories.append(dict(id=asset, context=ctx, label=label, vector=v))
        return memories


def main():
    p = argparse.ArgumentParser()
    p.add_argument("profile", type=Path)
    p.add_argument("--encoder", choices=DIMENSIONS, default="pixels")
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("feedback")
    f.add_argument("context")
    f.add_argument("label", type=int, choices=[-1, 0, 1])
    f.add_argument("image", type=Path)
    sub.add_parser("rebuild").add_argument("image", type=Path)
    q = sub.add_parser("rank")
    q.add_argument("context")
    q.add_argument("images", type=Path, nargs="+")
    args = p.parse_args()
    args.profile.parent.mkdir(parents=True, exist_ok=True)
    if args.encoder in ("edges", "mixed"):
        enc = Aesthetic(color=args.encoder == "mixed")
    elif args.encoder == "clip-mid4":
        from phase1a.encoders import TorchEncoder

        enc = TorchEncoder(args.encoder)
    else:
        enc = Pixels("pixels") if args.encoder == "pixels" else Onnx(args.encoder)
    with closing(Profile(args.profile)) as store:
        if args.action in ("feedback", "rebuild"):
            data = args.image.read_bytes()
            with Image.open(BytesIO(data)) as im:
                vector = enc.images([im])[0]
            asset = hashlib.sha256(data).hexdigest()
            if args.action == "feedback":
                store.record(asset, args.context, args.label, args.encoder, vector)
            else:
                store.rebuild(asset, args.encoder, vector)
            print(asset)
        else:
            memories = store.memories(args.encoder)
            records = []
            for path in args.images:
                with Image.open(path) as im:
                    result = rank_vector(
                        enc.images([im])[0], memories, context=args.context
                    )
                records.append(dict(candidate=str(path), **result))
            records.sort(
                key=lambda r: (
                    r["reason"] is None,
                    r["score"] if r["score"] is not None else -3,
                ),
                reverse=True,
            )
            print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
