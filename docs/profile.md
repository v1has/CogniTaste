# Taste Layer format, version 1

The implemented interchange unit is a closed SQLite 3 database with `PRAGMA user_version=1`. A single owner can copy it between local machines and inspect it with ordinary SQLite tools. One file represents one person's profile. For a live backup use SQLite's backup API. Close the writer before copying the database as a file.

| Table | Fields and meaning |
|---|---|
| `feedback` | `seq` integer primary key gives the local append order. `asset` is lowercase SHA-256 of the original file bytes. `context` is a caller-supplied UTF-8 task-context identifier. `label` is -1 (rejected), 0 (neutral), or +1 (preferred). `at` is an ISO 8601 UTC timestamp with offset. |
| `cache` | Primary key is `(asset, space)`. `dim` is vector length. `vector` is little-endian IEEE 754 float32, L2 normalized, exactly four bytes per dimension. This is a derived table. |

The most recent event by sequence for an asset and context supplies its active label. Neutral clears active signed evidence and remains in history. Different contexts can disagree. A retry of the same judgment may append another historical event, but active evidence still counts once. Voting twice for a near-duplicate file remains possible. The prototype does not merge independently edited profile copies.

**Encoder identity.** Neural space IDs contain the Hugging Face repository, immutable revision, precision variant and the versioned RGB/preprocess/pool/normalize pipeline. The v1 profile path processes one image at a time with the pinned requirements. CLIP spaces are 512-dimensional and SigLIP is 768-dimensional. The handcrafted v1 space has 656 components (512 color, 16 luminance and 128 spatial). Similar dimensionality is insufficient for compatibility. A pipeline change that alters coordinates requires a new space ID. [Registry](../taste/models.py) · [Encoding](../taste/encode.py) · [Store implementation](../taste/profile.py)

**Migration.** Keep original files in an optional owner-managed directory and resolve by digest. A future bundle can include `originals/<digest>` plus source, rights, note and consent metadata in a manifest. The current CLI keeps only the digest, context, events and vectors. Rebuild the target cache for each active asset using the original bytes and the new encoder. Rebuild verifies the input digest against an existing feedback asset and adds a separate cache entry without relabeling. An unavailable original prevents that asset's migration. Ranking fails explicitly on incomplete target caches. Old spaces remain readable with their corresponding runtime. Clusters are computed on demand. A persistent extension would need the space ID, algorithm version, parameters and active event IDs to invalidate stale clusters.

**Ownership and privacy.** No account or telemetry is required for inference. The profile is ordinary unencrypted SQLite. Feedback, contexts and embeddings can reveal preferences. Keep profiles and optional originals in owner-controlled storage. The repository ignores `private/`. Destroying only a cache entry leaves the feedback and any backups intact. Multi-device sync, encryption, managed deletion and recovery of missing originals are outside this experimental implementation.

## Agent interaction contract

The local CLI implements feedback and candidate scoring. A proposed transport-neutral request adds a task description, context, one image or a candidate list, and an optional feedback event. Example values below illustrate the proposed shape.

```json
{"operation":"rank","task":"Pick a cover for a quiet reading series",
 "context":"library","candidates":[{"id":"A","reference":"local:A"},{"id":"B","reference":"local:B"}],
 "return":["ranking","preferred","rejected","observations"]}
```

An adapter resolves references locally, computes each candidate in one selected space and returns candidate IDs, signed similarity differences, evidence and any abstention reason. The task string supplies an explanation for the downstream agent. The prototype requires an explicit context and does not infer one from prose. For one image the same operation retrieves evidence. Feedback takes one asset, a context and a ternary label. A proposed response for insufficient evidence is:

```json
{"candidate":"A","score":null,"reason":"missing signed evidence",
 "preferred":[],"rejected":[],"observations":[]}
```

For scored inputs the CLI returns up to three positive and three negative asset IDs with cosine similarity. Scores with a reason are diagnostic only. An adapter can attach local thumbnails when the owner supplies originals and brief observed descriptors such as dominant colors or position. Label those as measurements. A retrieved cream example does not establish that cream caused the user to like it. Return both signs and context so an agent can cite examples and explain disagreement.

| Payload | Who can use it | Testable limitation |
|---|---|---|
| References and signed events | A vision-capable agent can compare the actual designs. | Costs context space and requires access to originals. |
| Short observed descriptors plus reference IDs | A text agent can reason about specific cues and cite evidence. | Color is easy to describe and already caused systematic errors. |
| Raw vectors with space ID | A numerical consumer can reproduce retrieval. | Coordinates have no stable human-readable meaning for an ordinary chat model. |

The recommended pilot payload is signed references plus concise observations and an explicit abstention. Compare it with references alone and a text-only personal brief on the same blinded briefs. Measure design-choice agreement, unsupported preference claims and whether cited references actually support the choice. No downstream-agent trial was run in Phase 0.
