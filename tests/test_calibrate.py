import csv
import json
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from phase1a.field_panel import MODELS, digest, order_digest
from taste.calibrate import Packet, handler
from taste.panel import prepare, write_rows


class BrowserSessionTests(unittest.TestCase):
    def test_order_resume_key_and_duplicate_submit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "packet"
            prepare(path, 9327)
            with (path / "held-out.csv").open(newline="") as stream:
                held = list(csv.DictReader(stream))
            with (path / "calibration.csv").open(newline="") as stream:
                cal = list(csv.DictReader(stream))
            packet = Packet(path)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler(packet)) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    base = f"http://127.0.0.1:{server.server_port}"

                    def read(route):
                        with urllib.request.urlopen(base + route) as r:
                            return r.read()

                    def post(token, value):
                        data = urllib.parse.urlencode(
                            dict(trial=token, value=value)
                        ).encode()
                        with urllib.request.urlopen(base + "/answer", data=data) as r:
                            return r.read()

                    for route in (
                        "/key",
                        "/results",
                        "/key.json",
                        "/scored.csv",
                        "/held-out.csv",
                        "/images/001.png",
                    ):
                        with self.assertRaises(urllib.error.HTTPError) as exc:
                            read(route)
                        self.assertEqual(exc.exception.code, 404)
                    for i, row in enumerate(cal + held):
                        body = read("/").decode()
                        token = re.search("name=trial value='([^']+)'", body)[1]
                        fields = ["image"] if i < len(cal) else ["left", "right"]
                        for j, col in enumerate(fields):
                            self.assertEqual(
                                read(f"/image/{token}/{j}"),
                                (path / row[col]).read_bytes(),
                            )
                        answer = (
                            str((i % 3) - 1)
                            if i < len(cal)
                            else ["left", "right", "tie", "skip"][i % 4]
                        )
                        post(token, answer)
                        post(token, answer)
                        if i == 0:
                            self.assertEqual(Packet(path).current()[2], 1)
                    self.assertIn(b"Evaluation complete", read("/"))
                    self.assertEqual(read("/key"), (path / "key.json").read_bytes())
                    self.assertIn(b"encoder,trial", read("/results"))
                    for file, original, field in [
                        ("calibration.csv", cal, "label"),
                        ("held-out.csv", held, "choice"),
                    ]:
                        with (path / file).open(newline="") as stream:
                            saved = list(csv.DictReader(stream))
                        self.assertEqual([{**r, field: ""} for r in saved], original)
                        self.assertTrue(all(r[field] for r in saved))
                finally:
                    server.shutdown()
                    thread.join()

    def test_field_study_links_reserve_gate_and_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "images").mkdir()
            refs = [f"images/{c}.png" for c in "abcdef"]
            for i, ref in enumerate(refs):
                Image.new("RGB", (8, 8), (60 * i, 0, 0)).save(path / ref)
            cal = [
                dict(context="x", image=refs[0], label=""),
                dict(context="x", image=refs[1], label=""),
            ]
            held = [
                dict(context="x", left=refs[2], right=refs[3], choice="", trial=1),
                dict(context="x", left=refs[3], right=refs[2], choice="", trial=2),
            ]
            reserve = [
                dict(context="x", image=refs[4], label=""),
                dict(context="x", image=refs[5], label=""),
            ]
            write_rows(path / "calibration.csv", cal)
            write_rows(path / "reserve.csv", reserve)
            write_rows(path / "held-out.csv", held)
            (path / "key.json").write_text(json.dumps(dict(repeats=[[1, 2]])))
            spec = dict(
                study="real-commissions-v2",
                models=list(MODELS),
                calibration=order_digest(cal, "label"),
                reserve=order_digest(reserve, "label"),
                heldout=order_digest(held, "choice"),
                key_sha256=digest(path / "key.json"),
                cache_sha256={},
            )
            for name in MODELS:
                cache = path / (name + ".npz")
                np.savez(cache, refs=refs, vectors=np.eye(2)[[0, 0, 0, 1, 1, 1]])
                spec["cache_sha256"][name] = digest(cache)
            (path / "study.json").write_text(json.dumps(spec))
            packet = Packet(path)
            self.assertTrue(packet.field_study)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler(packet)) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    base = f"http://127.0.0.1:{server.server_port}"

                    def read(route):
                        with urllib.request.urlopen(base + route) as r:
                            return r.read().decode()

                    for stage, answer in [
                        ("Calibration ·", "1"),
                        ("Calibration ·", "0"),
                        ("Calibration, continued · 0 of 2 saved", "-1"),
                        ("Held-out evaluation · 0 of 2", "left"),
                        ("Held-out evaluation · 1 of 2", "right"),
                    ]:
                        body = read("/")
                        self.assertIn(stage, body)
                        self.assertIn("images commission", body)
                        token = re.search("name=trial value='([^']+)'", body)[1]
                        self.assertIn(f"<a href='/image/{token}/0'", body)
                        data = urllib.parse.urlencode(
                            dict(trial=token, value=answer)
                        ).encode()
                        urllib.request.urlopen(base + "/answer", data=data).close()
                    results = read("/results")
                    self.assertIn("Reversed-repeat agreement: 1/1", results)
                    self.assertEqual(results.count("forced 1/1"), len(MODELS))
                    self.assertIn("1 liked, 1 disliked, 1 neutral", results)
                    with (path / "reserve.csv").open(newline="") as f:
                        labels = [r["label"] for r in csv.DictReader(f)]
                    self.assertEqual(labels, ["-1", ""])
                finally:
                    server.shutdown()
                    thread.join()
