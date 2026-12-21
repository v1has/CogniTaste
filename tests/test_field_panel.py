import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from phase1a import field_panel
from phase1a.field_panel import STUDIES, digest, order_digest, prepare, score
from taste.panel import write_rows

V1 = list(STUDIES["real-commissions-v1"]["models"])


def freeze(path, cal, held, vectors, models=V1, reserve=None, refs="abcd"):
    """Write a minimal frozen study around hand-made rows and two-dimensional vectors."""
    write_rows(path / "calibration.csv", cal)
    write_rows(path / "held-out.csv", held)
    (path / "key.json").write_text(json.dumps(dict(repeats=[[1, 2]])))
    spec = dict(
        models=models,
        calibration=order_digest(cal, "label"),
        heldout=order_digest(held, "choice"),
        key_sha256=digest(path / "key.json"),
        cache_sha256={},
    )
    if reserve is not None:
        write_rows(path / "reserve.csv", reserve)
        spec["reserve"] = order_digest(reserve, "label")
    for name in models:
        cache = path / (name + ".npz")
        np.savez(cache, refs=list(refs), vectors=np.eye(2)[vectors])
        spec["cache_sha256"][name] = digest(cache)
    (path / "study.json").write_text(json.dumps(spec))


class FieldPanelTests(unittest.TestCase):
    def test_repeats_abstention_and_blinding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cal = [
                dict(context="x", image="a", label="1"),
                dict(context="x", image="b", label="-1"),
            ]
            held = [
                dict(context="x", left="c", right="d", choice="left", trial=1),
                dict(context="x", left="d", right="c", choice="", trial=2),
            ]
            freeze(path, cal, held, [0, 1, 0, 1])
            with self.assertRaisesRegex(ValueError, "Finish"):
                score(path)
            self.assertFalse((path / "scored.csv").exists())
            held[1]["choice"] = "right"
            write_rows(path / "held-out.csv", held)
            summary = score(path)
            self.assertIn("agreement: 1/1", summary)
            self.assertEqual(summary.count("forced 1/1"), 3)
            cal[0]["label"] = "0"
            write_rows(path / "calibration.csv", cal)
            self.assertEqual(score(path).count("forced 0/0"), 3)
            write_rows(path / "held-out.csv", held[::-1])
            with self.assertRaisesRegex(ValueError, "order"):
                score(path)

    def test_reserve_supplies_missing_sign(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cal = [
                dict(context="x", image="a", label="1"),
                dict(context="x", image="b", label="0"),
            ]
            reserve = [
                dict(context="x", image="e", label=""),
                dict(context="x", image="f", label=""),
            ]
            held = [
                dict(context="x", left="c", right="d", choice="left", trial=1),
                dict(context="x", left="d", right="c", choice="right", trial=2),
            ]
            models = ["edges"]
            freeze(path, cal, held, [0, 0, 0, 1, 1, 1], models, reserve, "abcdef")
            with self.assertRaisesRegex(ValueError, "Finish"):
                score(path)
            reserve[0]["label"] = "-1"
            write_rows(path / "reserve.csv", reserve)
            summary = score(path)
            self.assertIn("1 liked, 1 disliked, 1 neutral", summary)
            self.assertIn("edges: forced 1/1", summary)
            reserve[1]["label"] = "1"
            write_rows(path / "reserve.csv", reserve)
            self.assertIn("2 liked", score(path))
            write_rows(path / "reserve.csv", reserve[::-1])
            with self.assertRaisesRegex(ValueError, "order"):
                score(path)

    def test_v2_packet_structure(self):
        cfg = STUDIES["real-commissions-v2"]
        per = cfg["calibration"] + cfg["reserve"] + cfg["heldout"]
        projects = tuple((str(9000 + i), f"Title {i}", "Deck.") for i in range(2 * per))
        with tempfile.TemporaryDirectory() as tmp:
            src, packet = Path(tmp) / "src", Path(tmp) / "packet"
            src.mkdir()
            rows = []
            for i, (ident, _, _) in enumerate(projects):
                Image.new("RGB", (60, 40), (i * 7 % 255, 90, 140)).save(
                    src / f"{ident}.jpg"
                )
                rows.append(
                    dict(
                        id=ident,
                        share_license_status="CC0",
                        sha256=digest(src / f"{ident}.jpg"),
                    )
                )
            (src / "sources.json").write_text(json.dumps(rows))
            with mock.patch.dict(
                field_panel.STUDIES,
                {"real-commissions-v2": dict(cfg, projects=projects)},
            ):
                prepare(packet, src, "real-commissions-v2", seed=5)
                with self.assertRaises(ValueError):
                    prepare(packet, src, "real-commissions-v2", seed=5)

            def load(name):
                with (packet / name).open(newline="") as f:
                    return list(csv.DictReader(f))

            cal, reserve, held = (
                load("calibration.csv"),
                load("reserve.csv"),
                load("held-out.csv"),
            )
            self.assertEqual((len(cal), len(reserve), len(held)), (24, 16, 52))
            key = json.loads((packet / "key.json").read_text())
            spec = json.loads((packet / "study.json").read_text())
            self.assertEqual(spec["models"], list(cfg["models"]))
            self.assertEqual(spec["reserve"], order_digest(reserve, "label"))
            self.assertEqual(len(key["assets"]), 4 * len(projects))
            roles = {r: a["role"] for r, a in key["assets"].items()}
            self.assertTrue(all(roles[r["image"]] == "calibration" for r in cal))
            self.assertTrue(all(roles[r["image"]] == "reserve" for r in reserve))
            shown = {r[s] for r in held for s in ("left", "right")}
            self.assertTrue(all(roles[r] == "heldout" for r in shown))
            self.assertEqual(len(key["repeats"]), 4)
            self.assertTrue(all(b - a >= 6 for a, b in key["repeats"]))
            for ctx in {r["context"] for r in cal}:
                self.assertEqual(sum(r["context"] == ctx for r in reserve), 8)


if __name__ == "__main__":
    unittest.main()
