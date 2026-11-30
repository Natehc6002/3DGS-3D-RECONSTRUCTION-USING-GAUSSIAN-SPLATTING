"""Download COLMAP release from GitHub into tools/COLMAP/.

Run: python tools/setup_colmap.py [--variant cuda|nocuda]
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO = "colmap/colmap"
TAG = "4.2.1"  # match backend/SETUP.md (no "v" prefix)
DEST = Path(__file__).resolve().parent / "COLMAP"
HEADERS = {"User-Agent": "3dgs-studio"}


def find_exe() -> Path | None:
    return next(DEST.rglob("colmap.exe"), None) if DEST.exists() else None


def download(url: str, target: Path) -> None:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req) as r, open(target, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["cuda", "nocuda"], default="cuda",
                        help="cuda = NVIDIA GPU build (default); nocuda = CPU only, smaller")
    args = parser.parse_args()

    exe = find_exe()
    if exe:
        print(f"COLMAP already installed: {exe}")
        return 0

    api = f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"
    try:
        req = urllib.request.Request(api, headers=HEADERS)
        with urllib.request.urlopen(req) as r:
            release = json.load(r)
    except urllib.error.HTTPError as e:
        print(f"Release tag '{TAG}' lookup failed: HTTP {e.code}. Check tags at https://github.com/{REPO}/releases")
        return 1

    wanted = f"colmap-x64-windows-{args.variant}.zip"
    asset = next((a for a in release["assets"] if a["name"] == wanted), None)
    if not asset:
        names = [a["name"] for a in release["assets"]]
        print(f"Asset {wanted} not found. Assets: {names}")
        return 1

    DEST.mkdir(parents=True, exist_ok=True)
    zip_path = DEST / asset["name"]
    print(f"Downloading {asset['name']} ({asset['size'] / 1e6:.0f} MB), please wait ...")
    download(asset["browser_download_url"], zip_path)

    print("Unzipping ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DEST)
    zip_path.unlink()

    exe = find_exe()
    if not exe:
        print("Unzipped but colmap.exe not found. Check folder:", DEST)
        return 1
    print(f"Done: {exe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())