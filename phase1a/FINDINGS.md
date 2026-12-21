# What transferred across designs?

**Use fourth-block CLIP patch statistics as the next frozen aesthetic baseline, alongside quantized CLIP for semantic search. Defer paid fine-tuning until a new human holdout can distinguish the alternatives.** The intermediate representation matched the three noncolor cues against a conflicting palette in 21 of 24 held-out template trials, at 34.51 ms per image. It also had weaknesses: only 60% layout transfer and only 2/4 wins on packaging conflicts. The style-specific encoders were better at recognizing a font under controlled conditions.

## Frozen representations on unseen templates

| Encoder | Font transfer | Layout transfer | Texture transfer | Three cues over color | Subject retrieval | Median CPU |
|---|---:|---:|---:|---:|---:|---:|
| Phase 0 pixels | 47.5% | 56.7% | 78.3% | 0/24 | 20.8% | 1.40 ms |
| Grayscale gradients + local binary patterns | 60.0% | 46.7% | 100% | 24/24 | 16.7% | 1.52 ms |
| Same features plus color | 59.2% | 45.0% | 98.3% | 17/24 | 16.7% | 1.86 ms |
| Quantized CLIP final | 66.7% | 50.8% | 61.7% | 15/24 | 100% | 25.55 ms |
| FP32 CLIP final | 80.0% | 48.3% | 67.5% | 15/24 | 100% | 95.93 ms |
| FP32 CLIP block four | 62.5% | 60.0% | 100% | 21/24 | 20.8% | 34.51 ms |
| ALADIN-ViT | 94.2% | 60.0% | 93.3% | 0/24 | 16.7% | 218.15 ms |
| CSD ViT-L/14 | 100% | 51.7% | 91.7% | 4/24 | 83.3% | 1,151.39 ms |

**Detecting a cue and giving it priority are different abilities.** CSD identified the correct font in every paired transfer comparison on the held-out templates. When color and the other three attributes disagreed, it favored color in 20/24 trials. ALADIN likewise recognized typography yet always followed the matching palette in that conflict. A grayscale descriptor can win the conflict by discarding chroma while scoring below chance on layout transfer. No single column measures usefulness to a person. [Full results, including validation and packaging](results/tables.md)

**The intermediate readout trades semantics for visual structure.** On the four-recipe test panel, its cross-domain recipe retrieval was 24/24 and subject retrieval was 5/24. Quantized final CLIP retrieved the correct subject in 24/24 cases. This supports keeping separately identifiable aesthetic and semantic caches. A downstream agent can choose the relevant evidence for the task. CSD retained substantial subject information even in its style head, so the distinction is empirical, not an architectural guarantee.

**The small panel can exaggerate apparent success.** On the sixteen-recipe extension, pixel recipe retrieval fell from 100% to 85.4% on unseen templates, and still yielded 0% noncolor conflict wins. The mixed descriptor reached 97.9% recipe retrieval with only 45.8% conflict wins. On packaging the grayscale descriptor fell from 75% to 43.8% recipe retrieval when the gallery grew. Heavy models were evaluated on the matched four-recipe panel only. [Expanded trial results](results/extended-summary.csv)

## What the metrics count

- The common panel comprises 416 images, grouped into 52 anchors with seven controlled variants each. Validation and template test each use four recipes across six domains. Packaging has four anchors in one unseen domain. All methods share the same gallery within each condition.
- **Recipe retrieval at rank one** asks whether the nearest design from another domain uses the same four-factor recipe, excluding the query subject. **Subject retrieval at rank one** excludes the query recipe. These are two different retrieval tasks. For a test anchor, chance under its candidate pool averages about 26.5% for recipe and 16.7% for subject. Tied neighbors receive fractional credit.
- **Single-cue transfer** compares two candidates drawn in the same other domain with the same other subject. One matches the query's recipe; in the other, only the target property changes. Noncolor comparisons thus hold palette constant. The reported rate averages candidate comparisons per anchor, then anchors. The noncolor mean gives equal weight to font, layout and texture. Per-anchor files also give raw within-template cosine movement and sensitivity relative to a semantic edit.
- **Conflict** compares an image that changes only color with one that preserves only color. Both show the query subject in the same template. A win means that the three other generator attributes outweighed palette. A human may prefer either design. Counts describe repeated template experiments; they are not independent participant trials. [Raw measurements](results/trials.csv)
- **CPU** measurements used singleton images in fresh processes on the i5-1334U, Windows 11, 16 GB RAM. Latency includes preprocessing and inference after decoding; the median and P95 exclude the first call. Peak process working set includes loading, memory arenas and cached output vectors. Brief background verification jobs overlapped portions of the runs, and power state was uncontrolled. Block four peaked at 535 MiB, ALADIN at 896 MiB and CSD at 2,049 MiB. Physical 4 GB deployment and GPU timings were not measured.

## Does training earn its cost?

Using the same frozen final CLIP cache, the supervised projection achieved 76.5% mean noncolor transfer across three seeds, up from 65.3% for unmodified FP32 final CLIP. Its conflict score averaged 52.8%, below both final CLIP (62.5%) and block four (87.5%). Triplet training averaged 60.2% noncolor transfer; subject retrieval ranged from 16.7% to 83.3%. The objectives had different numbers of optimizer updates: projection sees all training images each epoch, triplet sees one triplet per training group. This tests the supplied low-cost recipes rather than an equal-update loss ablation. [Per-seed histories and trials](results/trained)

**Training strategy.** Carry frozen block four, cheap grayscale features and a written preference brief into a new evaluation. Include palette-matched opponents, layout-only decisions and genuinely different page types. If those choices reveal a repeatable deficit, first try a cheap supervised head on intermediate features with balanced cue sampling and an equal-update loss comparison. Reserve LoRA for evidence that frozen features consistently discard an important distinction. Consider distillation only when a slower teacher beats the cheaper alternatives on that specific distinction and its terms permit the intended use. LoRA and distillation each completed a real CPU optimizer-step smoke test. Their full-scale quality and GPU budgets remain unmeasured.

## Evidence boundary

The corpus includes required categories and exact provenance, but still has only six named subjects, square canvases, eight fonts and a single held-out packaging grammar. Text often spells out the subject. The same bounded vocabulary of material and color levels recurs across splits. All aesthetic targets in the public benchmark are procedural. Test results informed this investigation; freeze the next decision rule before collecting a fresh, permissioned holdout. The private packet can measure an individual's decisions separately. It never enters the universal training code.
