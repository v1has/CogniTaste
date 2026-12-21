# CogniTaste Aesthetic Dataset v0

3,200 lossless RGB renders, 272 × 272, defined by 400 counterfactual groups. Each group contains eight images. The canonical manifest records the generator ID, split, template, domain, factor levels, texture seed, font family, material source, subject and a SHA-256 of the decoded RGB raster. Image path is `work/aesthetic-v0/images/<id>.png`. Generator code, factor lookup tables and exact source files are versioned together. [Manifest](data/manifest.jsonl) · [Examples](data/examples.jpg) · [Source lock](assets.lock.json)

## Collection and provenance

| Source | Assets and transformations | Terms |
|---|---|---|
| Google Fonts, revision `ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9` | Eight unchanged TTFs cover serif, sans, condensed display, script, blackletter and monospace. The file of each family and its original copyright notice are distributed together. The renderer uses the shipped default variation coordinates. | SIL Open Font License 1.1. Read the OFL.txt accompanying each font. [Source collection](https://github.com/google/fonts/tree/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl) · [Font notices](fonts) |
| Poly Haven | Original 1K diffuse maps for wood planks, brown mud and dry rock. Each family samples a separate non-overlapping tile. Samples are converted to luminance, standardized, clipped and recolored to disentangle material from palette. | CC0 1.0. Exact file URLs and hashes are in the lock. [Wood](https://polyhaven.com/a/wood_planks) · [Mud](https://polyhaven.com/a/brown_mud) · [Rock](https://polyhaven.com/a/rock_boulder_dry) · [License](https://polyhaven.com/license) |
| CogniTaste generator | Original motifs, lettering arrangements, control groups, palette studies, page layouts, packaging graphics and five mathematical texture patterns. No websites or screenshots from third parties. | Repository-generated research specimens. The fonts and material sources retain their own terms. No additional project-wide license is inferred. |

The collection command downloads only enumerated files and checks them against the pinned hashes. The bundled source assets allow offline regeneration. To extend the collection, register the resource, license and immutable identity in the collector, then regenerate the corpus and its split audit. Weights are acquired separately and are excluded from the dataset.

## Controlled design

Each split design uses seeded permutations with two occurrences of each of eight levels per axis across sixteen base recipes. A recipe combines typeface, color palette, layout and texture. Independent single-factor interventions break the base associations. Layout can change spacing, offset, alignment or position depending on the template. Each domain exposes the factors differently. For example a web view has navigation and controls, while a material study emphasizes surface detail.

For each base, the semantic partner changes only the named subject, and the four isolated variants each change one visual parameter. The other-style image changes all four. The color-match foil preserves the original palette and changes the other three. Texture seeds stay fixed within a group. Subject can be communicated through words, illustration, or both. This split of causes is defined by the generator. Human viewers may perceive some edits as imperceptible and others as interacting changes.

| Split | Structure | Images |
|---|---|---:|
| Train | Sidecar and broadside families in six domains | 1,536 |
| Validation | Index family, including scale ladders, radio lists and storefronts | 768 |
| Template test | Folio family, including type monograms, toggle lists and dashboard web views | 768 |
| Domain test | Carton packaging, a separate domain and family | 128 |

A whole counterfactual group and every instance of its template belong to exactly one split. The same subject vocabulary, fonts and palette levels intentionally recur. The packaging split reuses the test recipe definitions so there is a known cross-domain match in the test gallery. Source imagery for materials is cropped by family. The generator rejects duplicate RGB digests and screens every pair across splits at 16 × 16 spatial RGB resolution, rejecting normalized RMS distance below .035. This catches very close raster variants under this operational definition. It cannot certify perceptual novelty under arbitrary crops, recoloring or layout transformations. The recorded nearest pair in each split combination can be regenerated for review. [Split audit](data/split-audit.json)

The six development categories are type specimens, palette studies, material samples, compositions, UI components and complete miniature web views. Packaging supplies the seventh category. Scale, subject vocabulary and page structure are still constrained. Screens are square, designed components lack interaction, and most specimens contain text. The data do not represent the distribution of real websites, the full range of material appearance, or anyone's personal preferences.
