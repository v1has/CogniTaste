import csv
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from PIL import Image

from taste.encode import Pixels, unit
from taste.evaluate import perception, win
from taste.panel import prepare, score, write_rows
from taste.profile import Profile
from taste.retrieval import centers, rank_vector
from taste.specimens import SUBJECTS, render


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "profile.sqlite"
        self.vector = unit(np.ones(656))

    def test_feedback_recency_is_contextual_and_survives_reopen(self):
        with closing(Profile(self.path)) as p:
            for ctx, val in [
                ("library", 1),
                ("concert", -1),
                ("library", -1),
                ("library", 0),
            ]:
                p.record("asset", ctx, val, "pixels", self.vector)
        with closing(Profile(self.path)) as p:
            self.assertEqual(
                [(m["context"], m["label"]) for m in p.memories("pixels")],
                [("concert", -1)],
            )
            self.assertEqual(
                p.db.execute("select count(*) from feedback").fetchone()[0], 4
            )

    def test_migration_requires_exact_asset_and_space(self):
        with closing(Profile(self.path)) as p:
            p.record("asset", "library", 1, "clip-int8", unit(np.ones(512)))
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                p.memories("clip-fp32")
            with self.assertRaises(ValueError):
                p.rebuild("other", "clip-fp32", unit(np.ones(512)))
            p.rebuild("asset", "clip-fp32", unit(np.ones(512)))
            self.assertEqual(len(p.memories("clip-fp32")), 1)
            self.assertEqual(
                p.db.execute("select count(*) from feedback").fetchone()[0], 1
            )

    def test_validation_and_rollback(self):
        with closing(Profile(self.path)) as p:
            for vec in (np.zeros(656), np.ones(32), np.full(656, np.nan)):
                with self.assertRaises(ValueError):
                    p.record("a", "context", 1, "pixels", vec)
            with self.assertRaises(sqlite3.IntegrityError):
                p.record("a", "context", 9, "pixels", self.vector)
            self.assertEqual(
                p.db.execute("select count(*) from cache").fetchone()[0], 0
            )

    def test_unknown_schema_fails(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("pragma user_version=2")
        with self.assertRaises(ValueError):
            Profile(self.path)


class ExperimentTests(unittest.TestCase):
    def test_render_and_pixel_encoders(self):
        im = render("leaf", "paper", "cover")
        self.assertEqual(im.tobytes(), render("leaf", "paper", "cover").tobytes())
        for change in ("palette", "type", "layout", "subtle"):
            self.assertNotEqual(
                im.tobytes(), render("leaf", "paper", "cover", change).tobytes()
            )
        v = Pixels("pixels").images([im, Image.new("L", (100, 30))])
        self.assertEqual(v.shape, (2, 656))
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)

    def test_abstention_and_evidence(self):
        v = np.eye(2)
        mem = [
            dict(id=str(i), context="known", label=s, vector=v[i])
            for i, s in enumerate([1, -1])
        ]
        self.assertIsNone(rank_vector(v[0], mem, context="new")["score"])
        r = rank_vector(v[0], mem, context="known")
        self.assertGreater(r["score"], 0)
        self.assertEqual(r["preferred"][0]["id"], "0")
        self.assertIsNotNone(rank_vector(unit([1, 1]), mem, context="known")["reason"])
        self.assertEqual(len(centers(v[[0, 0, 1, 1]])), 2)

    def test_semantic_oracle_and_ties(self):
        rows = json.loads(Path("results/specimens.json").read_text())
        v = np.eye(6)[[SUBJECTS.index(r["subject"]) for r in rows]]
        trials, _ = perception("oracle", v, rows)
        self.assertEqual(len(trials), 96)
        self.assertTrue(
            all(r["style_win"] == 0 and r["triplets"] == 15 for r in trials)
        )
        self.assertEqual(win(1.0, 1.0), 0.5)

    def test_blinded_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            packet = Path(tmp) / "packet"
            prepare(packet, 9327)
            with self.assertRaises(ValueError):
                prepare(packet, 9327)

            def load(name):
                with (packet / name).open(newline="") as f:
                    return list(csv.DictReader(f))

            cal, held = load("calibration.csv"), load("held-out.csv")
            self.assertEqual((len(cal), len(held)), (24, 28))
            self.assertFalse(
                {r["image"] for r in cal}
                & {r[s] for r in held for s in ("left", "right")}
            )
            for i, r in enumerate(cal):
                r["label"] = str(1 if i % 2 else -1)
            for r in held:
                r["choice"] = "left"
            write_rows(packet / "calibration.csv", cal)
            write_rows(packet / "held-out.csv", held)
            with redirect_stdout(StringIO()):
                score(packet)
            self.assertEqual(len(load("scored.csv")), 3 * 24)


if __name__ == "__main__":
    unittest.main()
