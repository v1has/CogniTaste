import hashlib
import json
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from phase1a.assets import BASE, FONT_FILES, FONTS
from phase1a.benchmark import cached, evaluate
from phase1a.dataset import AXES, OUT, VARIANTS, load, records
from taste.aesthetic import Aesthetic
from taste.profile import Profile, space


class AestheticDatasetTests(unittest.TestCase):
    def test_ancestry_and_interventions(self):
        rows = load()
        self.assertEqual(len(rows), 3200)
        self.assertEqual(len(set(r["rgb_sha256"] for r in rows)), len(rows))
        by_group = defaultdict(dict)
        template_splits = defaultdict(set)
        for row, source in zip(rows, records(), strict=True):
            self.assertEqual({k: row[k] for k in source}, source)
            template_splits[row["template"]].add(row["split"])
            by_group[row["group"]][row["variant"]] = row
        self.assertTrue(all(len(v) == 1 for v in template_splits.values()))
        for group in by_group.values():
            self.assertEqual(set(group), set(VARIANTS))
            a = group["base"]
            self.assertEqual(group["semantic"]["params"], a["params"])
            self.assertNotEqual(group["semantic"]["subject"], a["subject"])
            for axis in AXES:
                b = group[axis]
                self.assertEqual(b["subject"], a["subject"])
                self.assertEqual(
                    [k for k in AXES if a["params"][k] != b["params"][k]], [axis]
                )
        self.assertTrue(
            all(
                r["min_rgb_rmse"] >= 0.035
                for r in json.loads((OUT / "split-audit.json").read_text()).values()
            )
        )

    def test_font_and_material_provenance(self):
        lock = json.loads((BASE / "assets.lock.json").read_text())
        for k, v in lock.items():
            if k.startswith("phase1a/"):
                self.assertEqual(
                    hashlib.sha256(Path(k).read_bytes()).hexdigest(), v["sha256"]
                )
        for family in FONT_FILES:
            self.assertTrue((FONTS / family / "OFL.txt").is_file())

    def test_cache_and_controlled_gallery(self):
        rows = load()
        values = cached("edges")
        summary = evaluate("edges", values, rows)
        self.assertEqual(len(summary), 52)
        self.assertTrue(all(0 <= r["noncolor_win"] <= 1 for r in summary))

    def test_v1_profile_space_isolation(self):
        with TemporaryDirectory() as tmp:
            store = Profile(Path(tmp) / "test.sqlite")
            try:
                im = Image.new("RGB", (93, 40), "white")
                store.record("x", "context", 1, "mixed", Aesthetic().images([im])[0])
                self.assertEqual(store.memories("mixed")[0]["label"], 1)
                with self.assertRaisesRegex(ValueError, "Rebuild"):
                    store.memories("pixels")
                store.rebuild("x", "edges", Aesthetic(False).images([im])[0])
                self.assertNotEqual(space("edges"), space("mixed"))
            finally:
                store.close()
