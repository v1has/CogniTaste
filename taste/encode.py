"""Batched pixel encoders with unit-length outputs. All inputs are local."""

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np
import psutil
from PIL import Image

from .models import VARIANTS, paths
from .specimens import ROOT, SUBJECTS


class Encoder(Protocol):
    def images(self, images: list[Image.Image]) -> np.ndarray: ...


def unit(x):
    a = np.asarray(x, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class Pixels:
    def __init__(self, kind):
        self.kind = kind

    def images(self, images):
        result = []
        for image in images:
            rgb = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32)
            bins = rgb.astype(int) // 32
            palette = unit(
                np.sqrt(
                    np.bincount(
                        (
                            64 * bins[:, :, 0] + 8 * bins[:, :, 1] + bins[:, :, 2]
                        ).ravel(),
                        minlength=512,
                    )
                )
            )
            gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32) / 255
            contrast = unit(np.sqrt(np.histogram(gray, bins=16, range=(0, 1))[0]))
            # Local edge density in each direction responds to type and composition.
            gradients = [
                np.abs(np.diff(gray, axis=i, prepend=np.take(gray, [0], axis=i)))
                for i in (0, 1)
            ]
            layout = unit(
                np.concatenate(
                    [
                        g.reshape(8, 16, 8, 16).mean(axis=(1, 3)).ravel()
                        for g in gradients
                    ]
                )
            )
            features = {
                "palette": palette,
                "contrast": contrast,
                "spatial": layout,
                "pixels": np.concatenate([palette, contrast, layout]),
            }
            result.append(features[self.kind])
        return unit(result)


class Onnx:
    def __init__(self, name, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.family = VARIANTS[name][0]
        base, names = paths(name)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.vision, self.text = [
            ort.InferenceSession(
                str(base / n), opts, providers=["CPUExecutionProvider"]
            )
            for n in names[:2]
        ]
        self.config = json.loads((base / names[3]).read_text())
        self.tokenizer = Tokenizer.from_file(str(base / names[2]))
        self.length = 77 if self.family == "clip" else 64
        self.tokenizer.enable_truncation(max_length=self.length)
        if self.family == "siglip":
            self.tokenizer.enable_padding(
                length=self.length, pad_id=1, pad_token="</s>"
            )
        else:
            self.tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")

    def images(self, images):
        config = self.config
        batch = []
        for image in images:
            image = image.convert("RGB")
            size = config["size"]
            if "shortest_edge" in size:
                w, h = image.size
                side = size["shortest_edge"]
                dims = (
                    (side, int(side * h / w)) if w <= h else (int(side * w / h), side)
                )
            else:
                dims = (size["width"], size["height"])
            image = image.resize(dims, resample=config["resample"])
            if config.get("do_center_crop"):
                w, h = config["crop_size"]["width"], config["crop_size"]["height"]
                x, y = (dims[0] - w) // 2, (dims[1] - h) // 2
                image = image.crop((x, y, x + w, y + h))
            rgb = np.asarray(image, dtype=np.float32) * config["rescale_factor"]
            batch.append(
                ((rgb - config["image_mean"]) / config["image_std"]).transpose(2, 0, 1)
            )
        return self.run(
            self.vision, {"pixel_values": np.array(batch, dtype=np.float32)}, "image"
        )

    @staticmethod
    def run(session, feeds, modality):
        names = [o.name for o in session.get_outputs()]
        output = next(
            (n for n in [modality + "_embeds", "pooler_output"] if n in names), None
        )
        if output is None:
            raise ValueError(f"No pooled embedding among {names}")
        return unit(session.run([output], feeds)[0])

    def texts(self, strings):
        items = self.tokenizer.encode_batch(strings)
        arrays = {
            "input_ids": [t.ids for t in items],
            "attention_mask": [t.attention_mask for t in items],
        }
        feeds = {
            i.name: np.array(arrays[i.name], dtype=np.int64)
            for i in self.text.get_inputs()
        }
        return self.run(self.text, feeds, "text")


def timed(fn):
    start = perf_counter()
    value = fn()
    return value, (perf_counter() - start) * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "name", choices=[*VARIANTS, "palette", "contrast", "spatial", "pixels"]
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    rows = json.loads(Path("results/specimens.json").read_text())
    images = []
    for row in rows:
        with Image.open(ROOT / (row["id"] + ".png")) as im:
            images.append(im.convert("RGB"))
        if hashlib.sha256(images[-1].tobytes()).hexdigest() != row["rgb_sha256"]:
            raise ValueError("Image differs from manifest")
    neural = args.name in VARIANTS
    encoder, init = timed(
        lambda: Onnx(args.name, args.threads) if neural else Pixels(args.name)
    )
    _, first = timed(lambda: encoder.images(images[:1]))
    singles = [timed(lambda: encoder.images([im]))[1] for im in images[:9]]
    batches, batch_vectors = [], []
    for i in range(0, len(images), args.batch):
        v, ms = timed(lambda: encoder.images(images[i : i + args.batch]))
        batch_vectors.append(v)
        batches.append(ms)
    # Dynamic quantization can use activation ranges from other batch members.
    # Quality comparisons use the same single-image inference path as profile queries.
    batched = np.concatenate(batch_vectors)
    matrix = (
        np.concatenate([encoder.images([im]) for im in images]) if neural else batched
    )
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    payload = {
        "ids": [r["id"] for r in rows],
        "images": matrix,
        "batch_single_cos": np.sum(batched * matrix, axis=1),
    }
    text_ms, sizes = [], {}
    if neural:
        prompts = [f"an illustration of a {s}" for s in SUBJECTS]
        payload["texts"] = encoder.texts(prompts)
        payload["prompts"] = prompts
        text_ms = [timed(lambda: encoder.texts([s]))[1] for s in prompts]
        base, names = paths(args.name)
        sizes = {n: (base / n).stat().st_size for n in names}
    proc = psutil.Process()
    if sys.platform == "win32":
        peak = proc.memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    stats = dict(
        encoder=args.name,
        dimensions=matrix.shape[1],
        batch=args.batch,
        threads=args.threads,
        init_ms=init,
        first_image_ms=first,
        single_ms=singles,
        batch_ms=batches,
        text_ms=text_ms,
        peak_rss_bytes=peak,
        asset_bytes=sizes,
        images_per_s=len(images) * 1000 / sum(batches),
        platform=platform.platform(),
        python=platform.python_version(),
        ram_bytes=psutil.virtual_memory().total,
        packages={
            n: version(n)
            for n in ["numpy", "pillow", "onnxruntime", "tokenizers", "psutil"]
        },
    )
    np.savez_compressed(out / (args.name + ".npz"), **payload)
    (out / (args.name + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
    print(
        args.name,
        matrix.shape,
        round(np.median(singles), 1),
        "ms",
        round(peak / 2**20),
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
