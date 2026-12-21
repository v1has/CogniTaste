import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from phase1a.field_panel import MODELS, digest, order_digest, score
from taste.panel import write_rows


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
            write_rows(path / "calibration.csv", cal)
            write_rows(path / "held-out.csv", held)
            (path / "key.json").write_text(json.dumps(dict(repeats=[[1, 2]])))
            spec = dict(
                calibration=order_digest(cal, "label"),
                heldout=order_digest(held, "choice"),
                key_sha256=digest(path / "key.json"),
                cache_sha256={},
            )
            for name in MODELS:
                cache = path / (name + ".npz")
                np.savez(cache, refs=list("abcd"), vectors=np.eye(2)[[0, 1, 0, 1]])
                spec["cache_sha256"][name] = digest(cache)
            (path / "study.json").write_text(json.dumps(spec))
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
