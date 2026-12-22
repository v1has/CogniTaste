# CogniTaste · Taste Engine research

**Start with [where the evidence stands](docs/current-state.md)**, a one-page summary of every phase and what is still unknown.

**Phase 1A** compares frozen style encoders, CLIP patch statistics and lightweight alternatives on a 3,200-image controlled dataset. It includes local CPU results, universal training experiments and four Colab notebooks. [Research guide](phase1a/README.md) · [Findings](phase1a/FINDINGS.md) · [Dataset](phase1a/DATASET.md)

For an existing private calibration packet, run `python -m taste.calibrate private/phase1` and open [the local browser interface](http://127.0.0.1:8765/).

## Phase 0

An offline experiment in remembering a person's visual preferences through signed examples, context and exact retrieval. It runs on a CPU and fits the reference i5 laptop. All reported judgments are simulated or derived from the specimen generator.

**Finding:** CLIP and SigLIP retrieved the illustrated subject in every original subject-versus-style triplet. Adding simple pixel features recovered the composite style, but the hybrid followed a borrowed palette in all 30 conflict comparisons. This justifies testing contextual memory with a person before building an agent service.

| Start here | Contents |
|---|---|
| [Experiment findings](docs/findings.md) | Controlled comparisons, failure cases, CPU measurements and development decision |
| [Prior art and checkpoints](docs/prior-art.md) | Personalized aesthetics, retrieval, direct product overlap and license review |
| [Taste Layer specification](docs/profile.md) | Portable profile, migration, signed evidence and proposed agent contract |
| [Personal pilot](docs/human-pilot.md) | Blinded calibration, held-out choices, baselines and scoring |
| [Experiment log](EXPERIMENTS.md) · [Raw results](results/) | Decisions, specimen manifest, embeddings, per-call timers and per-candidate scores |

![Example of subject and style retrieval](results/retrieval.png)

## Reproduce

Run from the repository root with 64-bit CPython 3.12. The measured environment used 3.12.10. In the commands below, `python` is the interpreter inside the activated virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m taste.specimens
python -m unittest discover -s tests -v
python -m taste.evaluate
```

On macOS or Linux, create the environment with `python3.12 -m venv .venv` and activate it with `source .venv/bin/activate`. If the Windows launcher is unavailable, invoke the installed Python 3.12 executable directly. The four commands after activation are cross-platform. The pinned top-level packages are in `requirements.txt`. The exact measured Windows dependency set is in [requirements-windows.lock](requirements-windows.lock).

The commands above regenerate the original PNGs, run the tests and recompute the main comparison tables from committed vectors. No weights, credentials or paid API are needed for that path. For fresh CPU inference:

```text
python -m taste.models clip-int8 clip-fp32 siglip-int8
python reproduce.py
```

The first command downloads two towers per variant from pinned revisions and verifies sizes and digests. Allow approximately 1 GB of disk space for model assets plus space for the environment. Subsequent runs of `reproduce.py` work offline and overwrite the benchmark outputs in `results/`. It uses a separate process for each timing run. For one encoder, use `python -m taste.encode clip-int8`. For the masked-title and unfamiliar-input controls alone, use `python -m taste.lettering` and `python -m taste.stress`.

### Try the local profile

```text
python -m taste.profile private/demo.sqlite feedback library 1 work/specimens/leaf-paper-cover-base.png
python -m taste.profile private/demo.sqlite feedback library -1 work/specimens/leaf-pulse-cover-base.png
python -m taste.profile private/demo.sqlite rank library work/specimens/fish-paper-web-base.png work/specimens/fish-pulse-web-base.png
```

The default uses pixel features. For a different encoder, place `--encoder clip-int8` after the database path and before the operation. Use `rebuild IMAGE` with the same original files to populate a new space without changing feedback. Candidate output includes scores, both signs of evidence and any reason to abstain. The SQLite store and originals stay local.

### Prepare a personal evaluation

```text
python -m taste.panel prepare private/phase1
```

Preparation requires a new directory and leaves all responses blank. Follow the [pilot instructions](docs/human-pilot.md) for labeling and scoring. Personal packets, profiles, model weights and generated working images are ignored by Git.
