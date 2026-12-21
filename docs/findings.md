# Phase 0 findings

**Run a blinded personal pilot before building the product.** On the reference laptop, local retrieval is feasible. The difficult question is which visual differences the individual cares about. A palette histogram got every composite-style comparison right, then followed the borrowed palette in every conflict trial. The hybrid inherited that failure. The pilot should compare a simple contextual reference memory against a person's written rules and include examples where color and typography disagree.

## What the images test

The generator crosses six illustrated subjects, four styles and two domains (booklet covers and square web views). Each of the 48 base images has an original geometric illustration and a written subject name. The styles differ in background, ink, accent, lettering weight/tracking and placement. There are 24 additional variants of the paper cover, changing just the palette, lettering, horizontal illustration placement or thickness of one rule by one pixel. Pillow supplies the same bundled font on each run. Source pixels are hashed in the [manifest](../results/specimens.json).

![Four styles shown as covers and web views](../results/specimens.png)

For each base anchor, compare another subject in the same style to the same subject in another style. Both candidates come from the same domain as each other. Repeat within and across domains. Each domain condition has 48 anchors × 5 alternative subjects × 3 alternative styles = 720 dependent triplets. A tie counts as half a win. This is an exhaustive descriptive statistic for these templates. Treating the 720 comparisons as independent human judgments would greatly overstate precision.

| Visual representation | Same domain, style wins | Across domains, style wins | Structure wins when palette conflicts |
|---|---:|---:|---:|
| CLIP B/32 FP32 | 0% | 0% | 0/30 |
| CLIP B/32 quantized | 0% | 0% | 0/30 |
| SigLIP B/16 quantized | 0% | 0% | 0/30 |
| Color histogram | 100% | 100% | 0/30 |
| Luminance histogram | 100% | 99.6% | 0/30 |
| Spatial edge density | 67.2% | 66.4% | 21/30 |
| Three pixel features together | 100% | 100% | 0/30 |
| Equal-weight CLIP + pixel features | 100% | 100% | 0/30 |

The conflict probe changes a paper cover to the pulse palette. Both retrieval candidates depict the same *other* subject. Paper and pulse use the same illustration placement, so the discriminating structural cue here is the original title weight and tracking. The other candidate matches the borrowed colors. The table records which cue wins. A person may reasonably choose either. The 30 comparisons reuse six queries. [Per-anchor results](../results/perception.csv) · [Conflict trials](../results/palette-conflicts.csv)

**Subject lettering mattered.** All three neural encoders matched the correct subject prompt on 48/48 base images with visible titles. Removing just the title region raised quantized CLIP's style wins to 39.7% within-domain and 28.2% across domains. Quantized SigLIP reached 1.1% and 2.1%. The hybrid stayed at 100% in both. Some of the original semantic advantage came from the rendered words. The unlettered experiment also removes a typography cue. [Title-removal control](../results/without-subject-lettering.csv) · [Six-prompt sanity check](../results/text-grounding.csv)

![A fish cover retrieved as a fish web view by both neural encoders and as a similarly styled leaf web view by the hybrid](../results/retrieval.png)

### Single-factor sensitivity

Mean cosine distance from the original paper cover, averaged over six subjects. Larger values indicate greater movement in that encoder's space. Absolute distances across encoders have different scales. A nonzero distance alone gives no evidence that a change is perceptually important.

| Encoder | Palette | Lettering | Placement | 1 px rule |
|---|---:|---:|---:|---:|
| CLIP FP32 | .04698 | .00829 | .00542 | .00043 |
| CLIP quantized | .08767 | .02071 | .02025 | .01383 |
| SigLIP quantized | .02924 | .01059 | .00877 | .00337 |
| Pixel features | .54332 | .00812 | .01881 | .00198 |
| Hybrid | .31550 | .01442 | .01953 | .00791 |

Quantization moved subtle edits disproportionately in this CLIP export. Across the 72 identical input files, FP32 versus quantized single-image vectors had mean cosine .9530 and minimum .9205. Their nearest other specimen agreed for 48/72 images. On quantized CLIP, the minimum cosine between the batch-of-four and singleton versions of the same image was .9659. Cache keys must distinguish precision and input batching policy. The quality tables use singleton embeddings. [Interventions](../results/interventions.csv) · [Neighbor changes](../results/quantization.csv)

## Simulated preference retrieval

A fictional library brief likes paper and mint. A concert brief likes pulse and ink. The two preferred styles in each context exercise multiple modes. Labels derive from the generator. Calibration uses covers of leaf, cup and moon. Test images use fish, tent and pear across both domains. Pairs always share subject and domain. Twelve candidate pairs per context per domain compare one liked style against one disliked style. The reversed-context condition has 48 pairs. The held-out imagery shares templates and palettes with calibration.

The raw-memory baseline subtracts mean similarity to negative examples from mean similarity to positive examples. Nearest uses the closest example on each side. Centroid normalizes each signed mean. Clustering finds up to two spherical centers per sign with farthest-pair initialization and uses the closest center. Contextual variants filter by exact task context before scoring. Contextual neighbors average the best two examples per sign. Fusion concatenates normalized neural and pixel blocks with equal weight. The subject oracle uses only a perfect subject identifier. The manual rule always prefers paper and mint in both contexts.

| Representation and strategy | Forced pairwise win, reversed contexts | Pairs answered |
|---|---:|---:|
| Seeded random ranking | 43.8% | 100% |
| Manual fixed preference rule | 50% | 100% |
| Perfect subject ID, contextual neighbors | 50% | 0% |
| Pixels, pooled raw / nearest / centroid / clusters | 50% each | 0% each |
| Pixels, contextual centroids | 100% | 100% |
| Pixels, contextual neighbors | 100% | 100% |
| Quantized CLIP, contextual neighbors | 100% | 58.3% |
| Quantized SigLIP, contextual neighbors | 100% | 8.3% |
| Hybrid, contextual neighbors | 100% | 100% |

A pair counts as answered when both candidate scores pass the evidence gates. Forced rankings ignore those gates. Identical positive and negative sets cancel for pooled methods in the reversed-context construction. In the single-context condition, even signed means over pixels scored 100%. There is no reason here to persist clusters. Neural encoders recovered weak style signals when both choices shared a subject, despite preferring subject matches in the triplet task. Similarity to an anchor and preference ranking answer different questions. [Candidate scores](../results/preference-scores.csv) · [Results by domain, method and scenario](../results/preference-summary.csv)

With just one positive and one negative calibration example, pixel neighbors answered 37.5% of pairs and hybrid neighbors answered 62.5%. After a simulated complete reversal of taste, stale pixel memories gave 0% forced wins at full coverage. Replacing the signed judgments restored 100%. This tests explicit updates. It leaves passive change detection open.

**Abstention failed on plausible-looking outliers.** With four leaf-cover memories, pixels accepted a solid cream swatch as preferred (score +.369). CLIP accepted a flat gray swatch and abstained on a genuine held-out web design. SigLIP abstained on all three artificial outliers in this tiny probe. Unknown contexts, positive-only memory and exactly balanced contradictory copies triggered abstention. The fixed .55 reference-similarity and .015 signed-margin gates are engineering heuristics. Their coverage varies sharply by encoder. [Stress cases](../results/stress.csv)

## CPU measurements

Intel Core i5-1334U, Windows 11, 16.8 GB physical RAM, Python 3.12.10, ONNX Runtime 1.22.1 CPUExecutionProvider. One fresh process per configuration. Both towers remain resident. Initialization includes runtime import and session/tokenizer construction after images are decoded. Single-image time is the median of nine warm calls, including preprocessing. Text time is the median of six warm singleton prompts. Throughput covers 72 images in batches of four. Peak working set includes the Python process, decoded specimens, both towers and runtime buffers. Asset size sums local verified graphs and processor/tokenizer files in decimal MB. These are one-machine measurements, with uncontrolled OS page cache and power state.

| Encoder | Assets, MB | Dimensions | Init, ms | Image, ms | Images/s | Text, ms | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLIP B/32 FP32 | 608.0 | 512 | 1,116 | 47.71 | 24.39 | 7.57 | 1,196 |
| CLIP B/32 quantized | 155.8 | 512 | 622 | 19.92 | 54.44 | 3.18 | 392 |
| SigLIP B/16 quantized | 213.4 | 768 | 703 | 95.49 | 10.55 | 26.85 | 583 |
| Pixel features | 0 | 656 | <1 | 0.77 | 1,011 | — | 59 |

The one-thread, batch-one quantized CLIP run used 388 MiB peak, 34.59 ms per warm image and 29.50 images/s. Reducing threads and batch size changed latency more than peak memory in this setup. A 4 GB machine must also fit its OS, other applications and page cache. Process working set on the i5 supports trying the quantized model there. Startup, paging and sustained throughput on an actual 4 GB host remain unmeasured. Prefer the pixel-only path when a task needs only color and composition cues. [Raw per-call timings and environment](../results) · [One-thread run](../results/one-thread/clip-int8.json)

## Decision and unresolved questions

1. Run the prepared single-person pilot locally. Keep positive, negative and neutral events with their task context. Exact retrieval over this small history makes each answer inspectable. Use CLIP for semantic reference search and keep a separate pixel-only score available for comparison.
2. Before a product decision, collect personally meaningful, permissioned examples across genuinely different forms: editorial spreads, web screens, packaging and interiors. Counterbalance palette, subject, text and composition independently. Include designs with similar palettes and opposite judgments. Larger numbers of template variants cannot supply this evidence.
3. Measure how often a simple written preference rule matches each held-out choice. Keep a fixed hybrid only if it adds repeatable value over that rule and pixels on the hard cases. Investigate type-specific features or a style-trained encoder only if the errors cluster around those cues.
4. Establish whether recency, unseen contexts and unfamiliar subjects can be distinguished from contradictory feedback. Human tie rates and repeat agreement should constrain any claims about confidence. Calibrate thresholds on separate judgments before reporting probabilities.
5. Test whether a downstream agent chooses better designs from signed references and short observed descriptors. The experiment measured retrieval and latency. It has no human preference labels, downstream LLM evaluation, physical 4 GB run, or evidence that the product should ship.
