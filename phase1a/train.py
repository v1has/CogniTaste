"""Universal representation experiments. Training consumes only generated factor labels."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .assets import CACHE, CLIP_REV
from .benchmark import cached, evaluate, summarize, write
from .dataset import AXES, IMAGES, OUT, load
from .encoders import encoder, pixels
from .extract import selected


class Adapter(nn.Module):
    """Low-rank update to one frozen linear projection."""

    def __init__(self, original, rank=4):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, rank, bias=False)
        self.up = nn.Linear(rank, original.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = 2.0

    def forward(self, x):
        return self.original(x) + self.scale * self.up(self.down(x))


class Head(nn.Module):
    def __init__(self, width, supervised):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 128)
        )
        if supervised:
            self.labels = nn.Linear(128, len(AXES) * 8)

    def forward(self, x):
        return F.normalize(self.project(x), dim=-1)


def lora_model():
    from transformers import CLIPVisionModelWithProjection

    model = CLIPVisionModelWithProjection.from_pretrained(
        CACHE / "clip", local_files_only=True
    )
    model.requires_grad_(False)
    for layer in model.vision_model.encoder.layers[-2:]:
        layer.self_attn.q_proj = Adapter(layer.self_attn.q_proj)
        layer.self_attn.v_proj = Adapter(layer.self_attn.v_proj)
    return model


def triples(rows, rng):
    groups = {}
    by_recipe = {}
    for r in rows:
        if r["split"] != "train":
            raise ValueError("Training split required")
        groups.setdefault(r["group"], {})[r["variant"]] = r
        if r["variant"] in ("base", "semantic"):
            by_recipe.setdefault(r["recipe"], []).append(r)
    output = []
    for g in groups.values():
        a = g["base"]
        candidates = [
            p
            for p in by_recipe[a["recipe"]]
            if p["template"] != a["template"] and p["subject"] != a["subject"]
        ]
        p = rng.choice(candidates) if rng.random() < 0.5 else g["semantic"]
        n = g[rng.choice([*AXES, "other", "color-match"])]
        output.append((a, p, n))
    rng.shuffle(output)
    return output


def main(
    mode,
    seed=19,
    epochs=4,
    batch=32,
    device="cpu",
    smoke=False,
    out=Path("work/training"),
    teacher="aladin",
):
    if epochs < 1 or batch < 1:
        raise ValueError("Use positive batch size and epoch count")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA runtime unavailable")
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = random.Random(seed)
    rows = load()
    train = [r for r in rows if r["split"] == "train"]
    if mode == "distill" and smoke:
        train = random.Random(seed).sample(train, max(batch, 2))
    evaluation = [r for r in rows if selected(r)]
    source = None
    targets = None
    if mode == "lora":
        model = lora_model()
    else:
        source = cached("mixed" if mode == "distill" else "clip-final")
        if mode == "distill":
            targets = cached(teacher)
            if smoke:
                for cache, name in [(source, "mixed"), (targets, teacher)]:
                    missing = [r for r in train if r["id"] not in cache]
                    if missing:
                        net = encoder(name)
                        for r in missing:
                            with Image.open(IMAGES / (r["id"] + ".png")) as im:
                                cache[r["id"]] = net.images([im])[0]
                        del net
            if any(r["id"] not in targets for r in train):
                raise ValueError(
                    f"Generate full teacher cache using phase1a.extract {teacher} --full"
                )
        if any(r["id"] not in source for r in train):
            raise ValueError("Generate full inputs with phase1a.extract mixed --full")
        model = Head(len(next(iter(source.values()))), supervised=mode == "projection")
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=2e-4 if mode == "lora" else 1e-3)

    def embed(items):
        if source is not None:
            x = torch.from_numpy(np.stack([source[r["id"]] for r in items])).to(device)
            return model(x)
        images = []
        for r in items:
            with Image.open(IMAGES / (r["id"] + ".png")) as im:
                images.append(pixels(im))
        return F.normalize(
            model(torch.from_numpy(np.stack(images)).to(device)).image_embeds, dim=-1
        )

    @torch.no_grad()
    def metrics(splits):
        subset = [r for r in evaluation if r["split"] in splits]
        model.eval()
        vectors = {}
        for i in range(0, len(subset), batch):
            part = subset[i : i + batch]
            vectors.update(
                zip([r["id"] for r in part], embed(part).cpu().numpy(), strict=True)
            )
        return evaluate(mode, vectors, subset, splits)

    best = -1.0
    weights = None
    history = []
    for epoch in range(epochs):
        model.train()
        if mode in ("projection", "distill"):
            items = train.copy()
            rng.shuffle(items)
        else:
            items = triples(train, rng)
        losses = []
        for i in range(0, len(items), batch):
            part = items[i : i + batch]
            optim.zero_grad()
            if mode == "projection":
                z = embed(part)
                logits = model.labels(z * 8).reshape(-1, 8)
                labels = torch.tensor(
                    [r["params"][k] for r in part for k in AXES], device=device
                )
                loss = F.cross_entropy(logits, labels)
            elif mode == "distill":
                z = embed(part)
                target = torch.from_numpy(
                    np.stack([targets[r["id"]] for r in part])
                ).to(device)
                loss = F.mse_loss(z @ z.T, target @ target.T)
            else:
                a, p, n = (embed(list(group)) for group in zip(*part))
                loss = F.relu(0.15 + (a * n).sum(1) - (a * p).sum(1)).mean()
            loss.backward()
            optim.step()
            losses.append(float(loss.detach().cpu()))
            if smoke:
                print(
                    mode,
                    "CPU/GPU smoke",
                    round(losses[-1], 5),
                    len(part),
                    "training items",
                )
                return
        validation = summarize(metrics(("validation",)))[0]
        # Select by two independent proxy tasks, before inspecting any test choices.
        objective = (validation["noncolor_win"] + validation["three_cues_win"]) / 2
        history.append(
            dict(epoch=epoch + 1, loss=float(np.mean(losses)), validation=validation)
        )
        if objective > best:
            best = objective
            weights = {
                k: v.detach().cpu().clone()
                for k, v in model.named_parameters()
                if v.requires_grad
            }
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in weights:
                p.copy_(weights[k].to(device))
    destination = out / f"{mode}-{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    trials = metrics(("test", "domain"))
    write(destination / "trials.csv", trials)
    summary = summarize(trials)
    checkpoint = destination / "universal.pt"
    torch.save(weights, checkpoint)
    meta = dict(
        mode=mode,
        seed=seed,
        epochs=epochs,
        batch=batch,
        device=device,
        clip_revision=CLIP_REV,
        manifest_sha256=hashlib.sha256(
            (OUT / "manifest.jsonl").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        weights_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        trainable=sum(p.numel() for p in params),
        teacher=teacher if mode == "distill" else None,
        history=history,
        held_out=summary,
    )
    (destination / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(
        mode,
        seed,
        [(r["split"], r["recipe_hit"], r["three_cues_win"]) for r in summary],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["projection", "triplet", "lora", "distill"])
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=Path("work/training"))
    p.add_argument("--teacher", choices=["aladin", "csd"], default="aladin")
    main(**vars(p.parse_args()))
