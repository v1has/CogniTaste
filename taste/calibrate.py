"""Serve an existing blinded packet on loopback. Run from the repository root."""

import argparse
import csv
import hashlib
import hmac
import html
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

STAGES = [
    (
        "Calibration",
        "calibration.csv",
        "label",
        ("image",),
        {"1": "Like", "0": "Neutral", "-1": "Dislike"},
    ),
    (
        "Held-out evaluation",
        "held-out.csv",
        "choice",
        ("left", "right"),
        {s: s.title() for s in ("left", "right", "tie", "skip")},
    ),
]
# Optional extra calibration for commissioning packets, gated on missing signs.
RESERVE = ("Calibration, continued", "reserve.csv", *STAGES[0][2:])
BRIEFS = {
    "library": "Choose a design for a library reading series.",
    "concert": "Choose a design for a live concert series.",
}


class Packet:
    def __init__(self, directory):
        self.directory = directory.resolve(strict=True)
        self.secret = secrets.token_bytes(32)
        self.lock = threading.Lock()
        study_file = self.directory / "study.json"
        self.field_study = study_file.exists() and json.loads(
            study_file.read_text()
        ).get("study", "").startswith("real-commissions-")
        self.stages = list(STAGES)
        if (self.directory / RESERVE[1]).exists():
            self.stages.insert(1, RESERVE)
        self.current()

    def current(self):
        """Next unanswered row as (stage, rows, index, done, total, token), or None."""
        signs = {}
        for stage, (name, file, field, images, options) in enumerate(self.stages):
            path = self.directory / file
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if not {field, "context", *images} <= set(reader.fieldnames or []):
                    raise ValueError(f"Invalid columns in {file}")
                rows = list(reader)
            if not rows or any(r[field] not in {"", *options} for r in rows):
                raise ValueError(f"Invalid or missing responses in {file}")
            if field == "label":
                for r in rows:
                    signs.setdefault(r["context"], set()).add(r[field])
            # Reserve rows are only asked while their brief lacks a like or a dislike.
            pending = [
                i
                for i, r in enumerate(rows)
                if not r[field]
                and not (
                    file == RESERVE[1] and {"1", "-1"} <= signs.get(r["context"], set())
                )
            ]
            done = sum(bool(r[field]) for r in rows)
            if pending:
                index = pending[0]
                token = hmac.new(
                    self.secret,
                    json.dumps([stage, index, rows[index]]).encode(),
                    hashlib.sha256,
                ).hexdigest()
                return stage, rows, index, done, done + len(pending), token
        return None

    def image(self, relative):
        p = (self.directory / relative).resolve(strict=True)
        if (
            not p.is_relative_to(self.directory / "images")
            or p.suffix.lower() != ".png"
        ):
            raise ValueError("Invalid packet image")
        return p.read_bytes()

    def save(self, trial, value):
        state = self.current()
        if not state or trial != state[-1]:
            return False
        stage, rows, index = state[:3]
        _, file, field, _, options = self.stages[stage]
        if value not in options:
            raise ValueError("Invalid response")
        rows[index][field] = value
        with tempfile.NamedTemporaryFile(
            dir=self.directory, mode="w", encoding="utf-8", newline="", delete=False
        ) as tmp:
            dest = Path(tmp.name)
            try:
                writer = csv.DictWriter(tmp, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
                tmp.flush()
                os.fsync(tmp.fileno())
            except Exception:
                tmp.close()
                dest.unlink(missing_ok=True)
                raise
        try:
            os.replace(dest, self.directory / file)
        finally:
            dest.unlink(missing_ok=True)
        return True


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f7f6f2;color:#232725;font:16px system-ui,sans-serif}
main{max-width:800px;margin:auto;padding:clamp(18px,4vw,40px)}header{display:flex;align-items:center;
justify-content:space-between;font-size:14px;gap:10px}header b{letter-spacing:-.03em;font-size:19px}
progress{width:100%;height:5px;accent-color:#314c44;margin:14px 0 28px}h1{font:normal clamp(25px,4vw,36px) Georgia,serif;margin:0 0 8px}
p{margin:0 0 18px;color:#485049}.images{display:flex;gap:clamp(8px,3vw,24px);justify-content:center;
padding:24px 8px;background:white;border:1px solid #d4d6d0;border-radius:8px}
figure{margin:0;min-width:0;text-align:center}img{width:256px;max-width:100%;height:auto;display:block}
figcaption{font-size:14px;margin-top:8px}.actions{display:flex;justify-content:center;gap:8px;margin:20px 0;flex-wrap:wrap}
button,a{font:inherit}button{padding:10px 15px;min-height:44px;min-width:78px;border-radius:6px;background:white;
color:#202b25;border:1px solid #8a938e;cursor:pointer}button:hover,button:focus-visible{background:#e4ebe6}
a{color:#214c3d}pre{white-space:pre-wrap}small{color:#52625a}
main:has(.commission){max-width:1250px}.commission{padding:12px;gap:12px}
.commission figure{flex:0 1 550px}.commission img{width:auto;max-width:100%;max-height:58vh;margin:auto}
.commission a{display:block}.commission figcaption{margin:6px 0 0}
@media(max-width:600px){main:has(.commission){padding:12px}.commission{padding:5px;gap:5px}}
"""


def page(body):
    return (
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'>"
        "<title>CogniTaste · Calibration</title><style>"
        + STYLE
        + "</style><main>"
        + body
        + "</main></html>"
    ).encode()


def handler(packet):
    class Handler(BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.headers.get("Host") not in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }:
                self.send_error(403)
                return False
            return True

        def log_message(self, *args):
            pass

        def send(self, body, kind="text/html; charset=utf-8", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; img-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            with packet.lock:
                state = packet.current()
                if self.path == "/":
                    if not state:
                        return self.send(
                            page(
                                "<header><b>CogniTaste</b></header><h1>Evaluation complete</h1>"
                                "<p>All responses are saved.</p><p><a href='/results'>View predictions</a> · <a href='/key'>View packet key</a></p>"
                            )
                        )
                    stage, rows, index, done, total, token = state
                    name, _, _, images, options = packet.stages[stage]
                    row = rows[index]
                    figs = "".join(
                        "<figure>"
                        + (
                            f"<a href='/image/{token}/{i}' target='_blank' rel='noopener' title='View design at full size'>"
                            if packet.field_study
                            else ""
                        )
                        + f"<img src='/image/{token}/{i}' alt='{side.title()} design'>"
                        + ("</a>" if packet.field_study else "")
                        + (
                            f"<figcaption>{side.title()}</figcaption>"
                            if len(images) > 1
                            else ""
                        )
                        + "</figure>"
                        for i, side in enumerate(images)
                    )
                    buttons = "".join(
                        f"<button name=value value='{v}'>{label}</button>"
                        for v, label in options.items()
                    )
                    brief = html.escape(BRIEFS.get(row["context"], row["context"]))
                    return self.send(
                        page(
                            f"<header><b>CogniTaste</b><span>{name} · {done} of {total} saved</span></header>"
                            f"<progress value='{done}' max='{total}' aria-label='Phase progress'></progress>"
                            f"<h1>{brief}</h1><p>{'How do you feel about this design?' if len(images) == 1 else 'Which design would you choose?'}</p>"
                            f"<div class='images{' commission' if packet.field_study else ''}'>{figs}</div><form method=post action='/answer' class=actions>"
                            f"<input type=hidden name=trial value='{token}'>{buttons}</form><small>Your choice saves automatically. You can close this page and resume later.</small>"
                        )
                    )
                if state and self.path.startswith("/image/"):
                    stage, rows, index, *_, token = state
                    for i, field in enumerate(packet.stages[stage][3]):
                        if self.path == f"/image/{token}/{i}":
                            return self.send(
                                packet.image(rows[index][field]), "image/png"
                            )
                if not state and self.path == "/key":
                    return self.send(
                        (packet.directory / "key.json").read_bytes(), "application/json"
                    )
                if not state and self.path == "/results":
                    if packet.field_study:
                        from phase1a.field_panel import score

                        return self.send(
                            score(packet.directory).encode(),
                            "text/plain; charset=utf-8",
                        )
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "taste.panel",
                            "score",
                            str(packet.directory),
                        ],
                        check=True,
                        capture_output=True,
                    )
                    return self.send(
                        (packet.directory / "scored.csv").read_bytes(),
                        "text/plain; charset=utf-8",
                    )
                self.send_error(404)

        def do_POST(self):
            if (
                self.path != "/answer"
                or self.headers.get_content_type()
                != "application/x-www-form-urlencoded"
            ):
                return self.send_error(400)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 512:
                    return self.send_error(400)
                fields = parse_qs(self.rfile.read(length).decode(), strict_parsing=True)
                with packet.lock:
                    packet.save(fields["trial"][0], fields["value"][0])
            except (KeyError, ValueError):
                return self.send_error(400)
            except OSError:
                return self.send(
                    page(
                        "<h1>Response could not be saved</h1><p>Close the CSV if it is open in another application, then <a href='/'>return to the trial</a>.</p>"
                    ),
                    code=503,
                )
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

    return Handler


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path, nargs="?", default=Path("private/phase1"))
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler(Packet(args.packet))
    ) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
