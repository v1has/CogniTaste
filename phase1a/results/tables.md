# Measured Phase 1A comparisons

Values in the retrieval tables are percentages. Each method uses the same anchors and candidate pools within a panel.

## Validation families

| Encoder | Queries | Recipe R@1 | Subject R@1 | Font | Color | Layout | Texture | Noncolor mean | Conflict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pixels | 24 | 100.0 | 4.2 | 62.9 | 100.0 | 71.7 | 90.8 | 75.1 | 0.0 |
| edges | 24 | 87.5 | 20.8 | 67.5 | 66.2 | 62.5 | 97.5 | 75.8 | 100.0 |
| mixed | 24 | 100.0 | 8.3 | 65.8 | 100.0 | 61.7 | 95.8 | 74.4 | 20.8 |
| clip-int8 | 24 | 91.7 | 100.0 | 50.8 | 72.5 | 49.2 | 76.7 | 58.9 | 75.0 |
| clip-final | 24 | 70.8 | 100.0 | 55.0 | 86.7 | 40.0 | 80.8 | 58.6 | 79.2 |
| clip-mid4 | 24 | 100.0 | 4.2 | 70.8 | 100.0 | 68.3 | 100.0 | 79.7 | 58.3 |
| aladin | 24 | 100.0 | 20.8 | 85.8 | 100.0 | 55.8 | 99.2 | 80.3 | 33.3 |
| csd | 24 | 100.0 | 95.8 | 69.2 | 100.0 | 64.2 | 98.3 | 77.2 | 20.8 |

## Unseen templates

| Encoder | Queries | Recipe R@1 | Subject R@1 | Font | Color | Layout | Texture | Noncolor mean | Conflict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pixels | 24 | 100.0 | 20.8 | 47.5 | 100.0 | 56.7 | 78.3 | 60.8 | 0.0 |
| edges | 24 | 75.0 | 16.7 | 60.0 | 93.3 | 46.7 | 100.0 | 68.9 | 100.0 |
| mixed | 24 | 100.0 | 16.7 | 59.2 | 100.0 | 45.0 | 98.3 | 67.5 | 70.8 |
| clip-int8 | 24 | 70.8 | 100.0 | 66.7 | 80.0 | 50.8 | 61.7 | 59.7 | 62.5 |
| clip-final | 24 | 62.5 | 100.0 | 80.0 | 89.2 | 48.3 | 67.5 | 65.3 | 62.5 |
| clip-mid4 | 24 | 100.0 | 20.8 | 62.5 | 100.0 | 60.0 | 100.0 | 74.2 | 87.5 |
| aladin | 24 | 100.0 | 16.7 | 94.2 | 100.0 | 60.0 | 93.3 | 82.5 | 0.0 |
| csd | 24 | 95.8 | 83.3 | 100.0 | 100.0 | 51.7 | 91.7 | 81.1 | 16.7 |

## Unseen packaging domain

| Encoder | Queries | Recipe R@1 | Subject R@1 | Font | Color | Layout | Texture | Noncolor mean | Conflict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pixels | 4 | 100.0 | 0.0 | 65.0 | 100.0 | 85.0 | 80.0 | 76.7 | 0.0 |
| edges | 4 | 75.0 | 0.0 | 65.0 | 90.0 | 60.0 | 100.0 | 75.0 | 100.0 |
| mixed | 4 | 100.0 | 0.0 | 65.0 | 100.0 | 65.0 | 100.0 | 76.7 | 50.0 |
| clip-int8 | 4 | 100.0 | 100.0 | 60.0 | 75.0 | 45.0 | 70.0 | 58.3 | 100.0 |
| clip-final | 4 | 75.0 | 100.0 | 75.0 | 55.0 | 40.0 | 55.0 | 56.7 | 100.0 |
| clip-mid4 | 4 | 100.0 | 0.0 | 65.0 | 100.0 | 75.0 | 100.0 | 80.0 | 50.0 |
| aladin | 4 | 100.0 | 25.0 | 70.0 | 100.0 | 65.0 | 90.0 | 75.0 | 0.0 |
| csd | 4 | 100.0 | 100.0 | 95.0 | 100.0 | 65.0 | 85.0 | 81.7 | 25.0 |

## CPU inference

| Encoder | Images | Dimensions | Init s | Median ms | P95 ms | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| pixels | 416 | 656 | 0.00 | 1.40 | 2.15 | 47 |
| edges | 416 | 384 | 0.00 | 1.52 | 1.95 | 46 |
| mixed | 416 | 896 | 0.00 | 1.86 | 2.40 | 48 |
| clip-int8 | 416 | 512 | 0.76 | 25.55 | 31.85 | 375 |
| clip-final | 3200 | 512 | 4.72 | 95.93 | 140.75 | 753 |
| clip-mid4 | 416 | 1536 | 4.11 | 34.51 | 41.39 | 535 |
| aladin | 416 | 256 | 5.53 | 218.15 | 280.30 | 896 |
| csd | 416 | 768 | 1.67 | 1151.39 | 2013.03 | 2049 |

## Universal heads

Held-out template performance over seeds 19, 37 and 71. Values are the mean and the range across runs.

| Objective | Recipe R@1 | Noncolor | Conflict | Subject R@1 |
| --- | --- | --- | --- | --- |
| projection | 91.7 (87.5–95.8) | 76.5 (75.8–77.2) | 52.8 (50.0–58.3) | 23.6 (16.7–33.3) |
| triplet | 65.3 (58.3–75.0) | 60.2 (57.2–63.9) | 52.8 (45.8–62.5) | 40.3 (16.7–83.3) |
