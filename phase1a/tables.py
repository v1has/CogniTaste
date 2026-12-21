"""Generate readable tables from archived trial summaries and local profiles."""

import csv
import json
from statistics import mean

from .extract import NAMES, RESULTS


def display_table(headers, data):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [headers, ["---"] * len(headers), *data]
    )


def main():
    with (RESULTS / "summary.csv").open(newline="") as f:
        summary = list(csv.DictReader(f))
    output = [
        "# Measured Phase 1A comparisons",
        "Values in the retrieval tables are percentages. Each method uses the same anchors and candidate pools within a panel.",
    ]
    for split, heading in [
        ("validation", "Validation families"),
        ("test", "Unseen templates"),
        ("domain", "Unseen packaging domain"),
    ]:
        output.append("## " + heading)
        rs = [r for r in summary if r["split"] == split]
        data = [
            [
                r["model"],
                r["anchors"],
                *[
                    f"{100 * float(r[k]):.1f}"
                    for k in (
                        "recipe_hit",
                        "subject_hit",
                        "font_transfer_win",
                        "color_transfer_win",
                        "layout_transfer_win",
                        "texture_transfer_win",
                        "noncolor_win",
                        "three_cues_win",
                    )
                ],
            ]
            for r in rs
        ]
        output.append(
            display_table(
                [
                    "Encoder",
                    "Queries",
                    "Recipe R@1",
                    "Subject R@1",
                    "Font",
                    "Color",
                    "Layout",
                    "Texture",
                    "Noncolor mean",
                    "Conflict",
                ],
                data,
            )
        )
    output.append("## CPU inference")
    stats = [json.loads((RESULTS / (n + ".json")).read_text()) for n in NAMES]
    output.append(
        display_table(
            [
                "Encoder",
                "Images",
                "Dimensions",
                "Init s",
                "Median ms",
                "P95 ms",
                "Peak MiB",
            ],
            [
                [
                    r["name"],
                    r["count"],
                    r["dim"],
                    f"{r['init_s']:.2f}",
                    f"{r['median_ms']:.2f}",
                    f"{r['p95_ms']:.2f}",
                    round(r["peak_mib"]),
                ]
                for r in stats
            ],
        )
    )
    output.append("## Universal heads")
    output.append(
        "Held-out template performance over seeds 19, 37 and 71. Values are the mean and the range across runs."
    )

    def spread(vals):
        vals = [100 * v for v in vals]
        return f"{mean(vals):.1f} ({min(vals):.1f}–{max(vals):.1f})"

    data = []
    for name in ["projection", "triplet"]:
        runs = [
            json.loads(p.read_text())
            for p in sorted((RESULTS / "trained").glob(name + "-*/metrics.json"))
        ]
        tests = [r for run in runs for r in run["held_out"] if r["split"] == "test"]
        data.append(
            [
                name,
                *[
                    spread([r[k] for r in tests])
                    for k in (
                        "recipe_hit",
                        "noncolor_win",
                        "three_cues_win",
                        "subject_hit",
                    )
                ],
            ]
        )
    output.append(
        display_table(
            ["Objective", "Recipe R@1", "Noncolor", "Conflict", "Subject R@1"], data
        )
    )
    (RESULTS / "tables.md").write_text("\n\n".join(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
