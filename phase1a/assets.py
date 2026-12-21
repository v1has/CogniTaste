"""Collect immutable source assets. Heavy weights stay local."""

import argparse
import hashlib
import json
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE = Path("phase1a")
CACHE = Path(".models/phase1a")
FONTS = BASE / "fonts"
FONT_REV = "ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9"
ALADIN_REV = "3ddd1124bf4a009e649621c680adb03d74a27953"
CLIP_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CSD_REV = "cd2dac3ad9398e42906127bc44988a6de47abe68"
FONT_FILES = {
    "fraunces": "Fraunces[SOFT,WONK,opsz,wght].ttf",
    "ibmplexmono": "IBMPlexMono-Regular.ttf",
    "oswald": "Oswald[wght].ttf",
    "playfairdisplay": "PlayfairDisplay[wght].ttf",
    "caveat": "Caveat[wght].ttf",
    "barlowcondensed": "BarlowCondensed-Bold.ttf",
    "unifrakturmaguntia": "UnifrakturMaguntia-Book.ttf",
    "spacegrotesk": "SpaceGrotesk[wght].ttf",
}
MATERIALS = {3: "wood_planks", 4: "brown_mud", 6: "rock_boulder_dry"}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (not expected or digest(path) == expected):
        return
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out, 1024 * 1024)
    if expected and digest(tmp) != expected:
        raise ValueError(f"Asset mismatch: {path}")
    tmp.replace(path)


def collect(kind):
    lock = BASE / "assets.lock.json"
    inventory = json.loads(lock.read_text()) if lock.exists() else {}

    def get(url, p, license, expected=None):
        key = p.as_posix()
        expected = expected or inventory.get(key, {}).get("sha256")
        fetch(url, p, expected)
        inventory[key] = dict(
            url=url, sha256=digest(p), bytes=p.stat().st_size, license=license
        )

    if kind == "fonts":
        for family, file in FONT_FILES.items():
            for name in [file, "OFL.txt"]:
                url = f"https://raw.githubusercontent.com/google/fonts/{FONT_REV}/ofl/{family}/{urllib.parse.quote(name)}"
                get(url, FONTS / family / name, "OFL-1.1")
    elif kind == "materials":
        for asset in MATERIALS.values():
            name = f"{asset}_diff_1k.jpg"
            get(
                f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{asset}/{name}",
                BASE / "materials" / name,
                "CC0-1.0",
            )
    elif kind == "aladin":
        url = "https://github.com/DanRuta/ALADIN/releases/download/v1.0.0/aladinVIT_bamfg_64.47.zip"
        zip_path = CACHE / "aladin.zip"
        get(url, zip_path, "No explicit grant identified; research comparison")
        get(
            f"https://raw.githubusercontent.com/DanRuta/ALADIN/{ALADIN_REV}/vit_networks.py",
            CACHE / "vit_networks.py",
            "Upstream source; no explicit grant identified",
        )
        with zipfile.ZipFile(zip_path) as z:
            name = next(
                n
                for n in z.namelist()
                if Path(n).name == "aladinVIT_bamfg_64.47.pt"
                and not n.startswith("__MACOSX")
            )
            with z.open(name) as src, (CACHE / "aladin.pt").open("wb") as out:
                shutil.copyfileobj(src, out)
    elif kind == "clip":
        for name in ["config.json", "pytorch_model.bin", "preprocessor_config.json"]:
            get(
                f"https://huggingface.co/openai/clip-vit-base-patch32/resolve/{CLIP_REV}/{name}?download=true",
                CACHE / "clip" / name,
                "See Phase 0 upstream weight review",
            )
    elif kind == "csd":
        get(
            f"https://huggingface.co/yuxi-liu-wired/CSD/resolve/{CSD_REV}/csd_clip_model.onnx?download=true",
            CACHE / "csd.onnx",
            "Upstream CC-BY-4.0; converted artifact",
            "9c77894ed3387034e0e08360258e610bc40531b99496771ceb3ea5cae09a5dd8",
        )
    lock.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "groups", choices=["fonts", "materials", "aladin", "clip", "csd"], nargs="+"
    )
    for group in p.parse_args().groups:
        collect(group)
        print(group, "ready", flush=True)
