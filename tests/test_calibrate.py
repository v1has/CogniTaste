import csv
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from taste.calibrate import Packet, handler
from taste.panel import prepare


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
