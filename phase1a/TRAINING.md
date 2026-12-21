# Universal training experiments

Start with the frozen comparisons. A successful training run must improve the ability to match typography, composition and texture when color offers no clue, and should retain useful cross-domain retrieval. Continue serving semantic queries from the separate frozen CLIP space. Per-person feedback stays in the existing versioned SQLite store. See [research findings](FINDINGS.md) and [the model comparison](REPRESENTATIONS.md).

| Notebook | Inputs, objective and output | Resource budget for this 3,200-image corpus |
|---|---|---|
| [Projection](notebooks/projection.ipynb) | Frozen 512-D CLIP cache → 128-D normalized vector. Predict the four known generator attributes with a linear classifier. Four epochs, batch 32. | CPU recommended. Roughly 7 MB of uncompressed input vectors. Allow 1 GB process RAM and 1–5 minutes after setup. |
| [Triplet](notebooks/triplet.ipynb) | Same frozen cache and output size. Positive pairs share a recipe with a changed subject or a different template. Negatives include single-cue edits and broader changes. Four epochs, batch 32. | CPU recommended. Similar disk and memory to projection. Allow 1–5 minutes after setup. |
| [LoRA](notebooks/lora.ipynb) | Rank-four updates to Q and V in the last two CLIP visual blocks. The original weights stay frozen. Train with the triplet objective. Save only trainable weights and metadata. | Planning estimate on a T4-class GPU, batch four: 3–6 GB VRAM, 5–30 minutes for four epochs plus validation. Approximately 0.61 GB for the downloaded upstream CLIP file. The CPU smoke pass fits the reference laptop. |
| [Distillation](notebooks/distill.ipynb) | Learn a 128-D head over cheap image descriptors to match a teacher's pairwise similarities. A full run requires teacher and student caches for the training split. Select the teacher using validation evidence before investing in it. | The supplied ALADIN extraction path uses CPU even in a GPU runtime. Allow 10–30 minutes for full teacher extraction, plus 1–5 minutes for the small head. Student cache ~11.5 MB, teacher cache ~3.3 MB uncompressed. For commercial deployment clarify teacher-weight terms first. |

These are planning ranges, not Colab measurements. They exclude package downloads, startup and queueing. Reserve about 3 GB of disk for a CPU notebook and 8–12 GB for a CUDA environment, depending on the runtime's existing packages. Repository source includes per-template lossless image bundles. Unpacking produces about 170–250 MB of PNGs. Rates, GPU assignment and compute-unit consumption depend on the runtime and subscription. No fixed credit cost is asserted. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

## Reproducibility and selection

The notebooks check out an immutable experiment snapshot in a fresh runtime and use a Python 3.12 virtual environment. Cached-input runs need no external checkpoint. Pixel-level runs unpack exact published rasters and verify their RGB digest; pinned source assets and the generator can also rebuild them. Each notebook prints frozen baselines before its training cell. LoRA and distillation default to a single optimizer-step smoke check. Full runs require changing the experiment flag. GPU execution additionally requires choosing and approving the runtime yourself.

The CLI entry point is `python -m phase1a.train MODE --device cpu --epochs 4 --batch 32 --seed 19`. Use batch four for LoRA. Full distillation needs `python -m phase1a.extract mixed --full` and a full teacher cache, e.g. `python -m phase1a.extract aladin --full`. Specify `--teacher csd` if using that teacher and cache. Outputs go to `work/training/MODE-SEED` and include trainable weights, their digest, dataset identity, validation history, held-out metrics and per-anchor trials.

The baseline hypotheses and four-factor weights are research choices. The test panel has already informed this investigation. Freeze the next candidate and thresholds before evaluating genuinely unseen layouts and new human judgments. Treat alternative seeds as sensitivity checks on one fixed split. They are not independent replications of the aesthetic task.

## Preference memory

The intermediate readout is available through the normal profile commands with `--encoder clip-mid4`. It uses the pinned FP32 checkpoint, a 1,536-dimensional versioned space, and the same signed feedback and cache-rebuild operations as the other encoders. Select `--encoder clip-int8` separately for semantic retrieval.

Phase 0 space IDs and the schema remain readable. The CLI also accepts `--encoder edges` (384-D grayscale) and `--encoder mixed` (896-D including a color block). Use the existing `rebuild` operation with original assets. Old feedback remains authoritative across both spaces. Scores and nearest examples from different spaces must be computed separately. A deployed universal head needs a distinct space identifier containing its weight digest, base revision, preprocessing, pooling and normalization version. Experimental heads are saved outside the store, so changing an experiment cannot silently reinterpret past feedback. [Profile specification](../docs/profile.md)
