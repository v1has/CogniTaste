# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research codebase, not a product. It tests whether a person's visual taste can be remembered as signed examples (like / dislike / neutral, scoped to a context) and retrieved by cosine similarity in some image-embedding space. Everything runs offline on CPU. The reference machine is an i5-1334U laptop with 16 GB RAM, Windows 11, and Python 3.12.10. The docs (`README.md`, `EXPERIMENTS.md`, `docs/`, `phase1a/*.md`) are part of the deliverable. They report measured numbers and decisions, so keep them consistent with any code or result change.

- **Phase 0** (`taste/`): generated specimens (6 subjects × 4 styles), ONNX CLIP/SigLIP plus hand-made pixel features, the local SQLite profile, and a blinded personal-calibration packet.
- **Phase 1A** (`phase1a/`): a deterministic 3,200-image controlled dataset across seven design categories, comparisons of frozen style encoders (CLIP variants, ALADIN, CSD, edges/pixels/mixed), cheap universal heads trained with torch, and Colab notebooks.

## Commands

Run everything from the repository root: modules use repo-relative paths such as `results/`, `work/`, `.models/`, and `phase1a/data`. Activate `.venv` (`.\.venv\Scripts\Activate.ps1`) so that `python` is the interpreter in that environment.

```powershell
python -m pip install -r requirements.txt                    # Phase 0 (numpy, Pillow, onnxruntime, tokenizers, psutil)
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r phase1a/requirements.txt            # Phase 1A (adds torch, transformers, scipy)
```

Tests use stdlib `unittest`, not pytest. Generate the Phase 0 specimens before running the full suite:

```powershell
python -m taste.specimens
python -m unittest discover -s tests -v
python -m unittest tests.test_phase0.StoreTests.test_validation_and_rollback   # single test
```

`tests/test_phase1a.py` checks the committed manifest, the font/material hashes, and the cached `phase1a/results/*.npz`. It fails if any of these drift.

Ruff 0.11.13 is installed in `.venv` but is not in the requirements. There is no config file, so ruff uses its defaults. Lint and format the `.py` files with `ruff check --exclude "*.ipynb" .` and `ruff format --exclude "*.ipynb" .`. All `.py` files are already format-clean. The only existing lint findings are two E741 warnings in `phase1a/dataset.py`, Leave those alone, because any edit to that file risks changing the generated dataset. Do not run ruff on the notebooks. They are compact on purpose and pinned (see below).

Reproduce results from committed vectors (no weights or network needed):

```powershell
python -m taste.evaluate          # Phase 0 tables -> results/*.csv
python -m phase1a.bundle verify   # check packed rasters against the manifest
python -m phase1a.benchmark       # Phase 1A summary/trials from phase1a/results/*.npz
python -m phase1a.tables          # rebuild phase1a/results/tables.md
```

Fresh inference needs the pinned model assets, which are downloaded once into `.models/`: `python -m taste.models clip-int8 ...` and `python -m phase1a.assets clip aladin csd`. After that, `reproduce.py` (Phase 0) or `python -m phase1a.extract NAME [--full]` (Phase 1A, one process per model) runs inference. `python -m phase1a.train MODE --device cpu --epochs 4 --batch 32 --seed 19` and `python -m phase1a.head_runs` run the training heads. See `phase1a/README.md` and `phase1a/TRAINING.md` for the full sequences.

Local tools that work on private data:

- `python -m taste.profile DB [--encoder NAME] feedback|rank|rebuild ...` is the preference store CLI.
- `python -m taste.panel prepare|score private/<dir>` prepares or scores a blinded calibration packet.
- `python -m taste.calibrate private/phase1` serves that packet at http://127.0.0.1:8765/ and writes answers back into its CSVs.
- `python -m phase1a.field_panel prepare|cache|score PACKET [--study real-commissions-v1|v2]` runs the blinded commissioning studies. `STUDIES` in `field_panel.py` defines each version's projects (`PROJECTS` or `PROJECTS_V2` in `field_designs.py`), its calibration/reserve/held-out split, its models and its source folder (`work/fresh-panel`, `work/fresh-panel-02`, filled by `python -m phase1a.field_sources DEST IDS...`). Changes must keep v1's random draws identical: `prepare(..., seed=key["seed"])` regenerates `private/real-designs-01` byte for byte. Serve packets with `python -m taste.calibrate private/real-designs-0N --port 8766` or `8767`. When `study.json` names a `real-commissions-*` study, `Packet.field_study` switches the UI to full-size image links and makes `/results` return `field_panel.score`. A packet with `reserve.csv` gets a gated stage, "Calibration, continued", which shows reserve rows only while a brief lacks a like or a dislike (`field_panel.lacking` mirrors the rule for scoring). Scoring refuses any packet whose order, key or caches differ from the hashes frozen in `study.json`. Never change the protocol after the packet is answered.
- `python -m phase1a.fusion private/real-designs-01 private/real-designs-02` is a post hoc exploration of fused representations and explicit design factors. It caches blocks in each packet's `explore/` and writes `private/fusion/report.txt`. Its results are exploratory, never confirmatory.
- Personal scores stay in `private/`. Repo docs record only the method and how the study was run (see `phase1a/LOG.md`).
- `python -m phase1a.personal private/phase1` replays a completed packet against frozen encoders.

## Architecture: key invariants

**Feedback is authoritative, vectors are disposable** (`taste/profile.py`). The SQLite store has two tables. `feedback` is append-only, with labels in {-1, 0, 1}; the latest label per (asset, context) wins, and 0 clears a memory. `cache` holds vectors keyed by `(asset, space)`. A *space ID* (`space()`) identifies one embedding space and includes the model repo@revision, the preprocessing, and the pooling. Querying a space with no cached vectors raises "Rebuild". `rebuild` re-embeds the original asset files and never touches feedback. Any new encoder or trained head needs its own space ID that includes its weight digest, plus an entry in `DIMENSIONS`. Scores from different spaces are never compared. The schema version is `PRAGMA user_version` (currently 1); a change must keep older profiles readable.

**Retrieval** (`taste/retrieval.py`): `rank_vector` scores a unit query as (preferred-side vote − rejected-side vote), by default from the two nearest neighbours in the same context. It returns the auditable evidence for both signs. It abstains (`score=None` or a `reason`) when either sign has no evidence, when the best match is weak (< 0.55), or when the evidence is indistinct (|score| < 0.015). Phase 1A panels reuse this same function.

**Encoders**: `taste/encode.py` contains the ONNX CLIP/SigLIP towers (`Onnx`) and `Pixels`. `taste/aesthetic.py` contains the HOG/LBP-style "edges"/"mixed" features. `phase1a/encoders.py:encoder(name)` dispatches to all of them, plus the torch models (clip-mid4/final, ALADIN) and CSD via onnxruntime. Every output is unit-normalized. Torch and transformers are imported lazily inside the classes, so the Phase 0 code paths run without them.

**Network and model assets**: only `taste/models.py` and `phase1a/assets.py` touch the network. They fetch pinned revisions and verify sizes and SHA-256 digests. Inference loads only local files (`local_files_only=True`, `.models/`). Keep this separation.

**Phase 1A data pipeline**: `phase1a/dataset.py` generates the corpus deterministically from committed OFL fonts (`phase1a/fonts`) and CC0 materials (`phase1a/materials`, hashed in `assets.lock.json`). Each group has a `base` image, a `semantic` variant (subject changed), and one variant per design axis in which exactly that axis changes. The split is family-disjoint and audited in `data/split-audit.json`. FreeType builds rasterize slightly differently, so the canonical pixels are the per-template lossless packs in `phase1a/data/pixels/*.npz`; `python -m phase1a.bundle unpack` writes verified PNGs to `work/aesthetic-v0/images`. Embedding caches in `phase1a/results/*.npz` record the manifest digest (computed on LF line endings). Regenerating the manifest invalidates every dependent cache. `PANEL` in `extract.py` fixes the 416-image comparison panel. Personal judgments never enter training objectives.

**Colab notebooks** (`phase1a/notebooks/*.ipynb`) clone the GitHub repo and `git checkout --detach REF`, asserting a specific commit. After a change that a notebook depends on, update its `REF` to the new snapshot.

## Privacy and data

`private/` (personal packets and profiles), `work/` (generated images, training outputs), and `.models/` (weights) are git-ignored and must stay local. Never commit their contents, and never move personal data into `results/`. `.gitattributes` keeps `manifest.jsonl`, `assets.lock.json`, and the notebooks at LF line endings and marks fonts, materials, and `.npz` files as binary. Hashes depend on this.
