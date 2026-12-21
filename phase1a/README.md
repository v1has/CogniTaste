# Phase 1A · Comparative aesthetic retrieval

[Findings](FINDINGS.md) · [Dataset and licenses](DATASET.md) · [Pretrained model review](REPRESENTATIONS.md) · [Training and Colab](TRAINING.md) · [Experiment log](LOG.md)

![Original research specimens across seven design categories](data/examples.jpg)

## Reproduce from the repository root

Use Python 3.12 inside an activated virtual environment. On the reference Windows machine use the CPU wheels first. The research packages extend the original local CLI and SQLite store.

```text
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r phase1a/requirements.txt
python -m phase1a.bundle verify
python -m phase1a.benchmark
```

This rechecks every packaged RGB image and regenerates the main summary and per-anchor results from committed embeddings without contacting a model service. To use the exact images on any platform, run `python -m phase1a.bundle unpack`. There is one NumPy archive per template. Each group contains the first image followed by its XOR differences from the first raster. Unpacking verifies RGB digests before writing conventional PNGs under `work/`. The total packed size is about 173 MB.

To recreate the dataset from the individual source resources, run `python -m phase1a.dataset`. Font rasterization can vary across Pillow/FreeType builds. Check the regenerated manifest against the committed version before comparing old caches. If intentionally building a different corpus, regenerate all dependent embeddings. To reproduce source acquisition, run `python -m phase1a.assets fonts materials`. [Dataset provenance lock](assets.lock.json)

### Remeasure the frozen encoders

```text
python -m phase1a.bundle unpack
python -m taste.models clip-int8
python -m phase1a.assets clip aladin csd
python -m phase1a.extract pixels
python -m phase1a.extract edges
python -m phase1a.extract mixed
python -m phase1a.extract clip-int8
python -m phase1a.extract clip-mid4
python -m phase1a.extract clip-final
python -m phase1a.extract aladin
python -m phase1a.extract csd
python -m phase1a.benchmark
python -m phase1a.extended
```

Model acquisition needs internet once. Each model runs locally in its own process. The reference protocol uses one image per call and four neural inference threads. FP32 final CLIP caches all 3,200 images for head training. Other models cache a matched 416-image panel by default; `--full` expands to the whole corpus. Raw `.npz` files contain IDs, normalized image vectors and the manifest digest. Per-model JSON includes individual timings. [Raw results and training runs](results/)

The reference machine was an i5-1334U with 16 GB RAM, running Windows 11 and Python 3.12.10. For the full regression suite generate the Phase 0 working specimens first, then run `python -m unittest discover -s tests -v`. Relative paths in research commands assume the repository root.

Run `python -m phase1a.head_runs` to reproduce the three-seed projection and triplet fits on CPU. Run `python -m phase1a.tables` to rebuild the readable comparison tables. The exact measured package versions are in [windows.lock](windows.lock).

### Personal calibration

`python -m taste.calibrate private/phase1` serves an existing packet at [127.0.0.1:8765](http://127.0.0.1:8765/). The local server saves directly to the existing CSVs in their original order. After completion, `python -m phase1a.personal private/phase1` optionally replays the five frozen alternatives against those same choices. It writes a separate local score file, uses the original images, and performs no fitting. Any such reuse of an already-scored holdout is exploratory. [Original calibration protocol](../docs/human-pilot.md)
