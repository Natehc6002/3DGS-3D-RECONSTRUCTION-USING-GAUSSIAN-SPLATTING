"""Download Brush release from GitHub into tools/Brush/. Run: python tools/setup_brush.py"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "ArthurBrussee/brush"
TAG = "v0.3.0"  # match backend/SETUP.md
DEST = Path(__file__).resolve().parent / "Brush"


def main() -> int:
    exe = next(DEST.rglob("brush_app.exe"), None) if DEST.exists() else None
    if exe:
        print(f"Brush already installed: {exe}")
        return 0

    api = f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"
    req = urllib.request.Request(api, headers={"User-Agent": "3dgs-studio"})
    with urllib.request.urlopen(req) as r:
        release = json.load(r)

    assets = [a for a in release["assets"]
              if "windows" in a["name"].lower() and a["name"].endswith(".zip")]
    if not assets:
        names = [a["name"] for a in release["assets"]]
        print(f"No Windows zip found. Assets: {names}")
        return 1

    asset = assets[0]
    print(f"Downloading {asset['name']} ...")
    req = urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": "3dgs-studio"})
    with urllib.request.urlopen(req) as r:
        data = r.read()

    DEST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(DEST)

    exe = next(DEST.rglob("brush_app.exe"), None)
    if not exe:
        print("Unzipped but brush_app.exe not found. Check folder:", DEST)
        return 1
    print(f"Done: {exe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())