"""Run the complete offline experiment after fetching the model assets."""

import subprocess
import sys


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], check=True)


if __name__ == "__main__":
    run("taste.specimens")
    for name in (
        "clip-int8",
        "clip-fp32",
        "siglip-int8",
        "palette",
        "contrast",
        "spatial",
        "pixels",
    ):
        run("taste.encode", name)
    run("taste.evaluate")
    run("taste.stress")
    run("taste.lettering")
    run(
        "taste.encode",
        "clip-int8",
        "--threads",
        "1",
        "--batch",
        "1",
        "--out",
        "results/one-thread",
    )
    run("unittest", "discover", "-s", "tests", "-v")
