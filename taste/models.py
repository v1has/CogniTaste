"""Fetch only pinned public inference assets. Inference never calls the network."""

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = {
    "clip": (
        "Xenova/clip-vit-base-patch32",
        "6b7c523703ae26e39be4b03774966f8571c7f523",
    ),
    "siglip": (
        "Xenova/siglip-base-patch16-224",
        "4649052661e53c7000355844105f8a1792088239",
    ),
}
VARIANTS = {
    "clip-fp32": ("clip", ""),
    "clip-int8": ("clip", "_quantized"),
    "siglip-int8": ("siglip", "_quantized"),
}


def paths(variant):
    family, suffix = VARIANTS[variant]
    repo, revision = MODELS[family]
    base = Path(".models") / repo / revision
    names = [f"onnx/{tower}_model{suffix}.onnx" for tower in ("vision", "text")]
    return base, names + [
        "tokenizer.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
    ]


def download(task):
    repo, rev, base, item = task
    dest = base / item["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    def valid(path):
        if not path.exists() or path.stat().st_size != item["size"]:
            return False
        with path.open("rb") as stream:
            if "lfs" in item:
                return (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == item["lfs"]["oid"]
                )
            data = stream.read()
            return (
                hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                == item["oid"]
            )

    if valid(dest):
        return
    for attempt in range(3):
        try:
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{item['path']}?download=true&attempt={time.time_ns()}"
            with urllib.request.urlopen(url, timeout=90) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            if not valid(tmp):
                raise ValueError(f"Incomplete or incorrect asset {dest}")
            tmp.replace(dest)
            print(f"{dest.name} {item['size']} bytes verified", flush=True)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", choices=VARIANTS, nargs="+")
    args = parser.parse_args()
    tasks = {}
    for variant in args.variants:
        repo, rev = MODELS[VARIANTS[variant][0]]
        base, names = paths(variant)
        url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
        with urllib.request.urlopen(url, timeout=45) as response:
            tree = {i["path"]: i for i in json.load(response)}
        for name in names:
            tasks[base / name] = (repo, rev, base, tree[name])
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, tasks.values()))


if __name__ == "__main__":
    main()
