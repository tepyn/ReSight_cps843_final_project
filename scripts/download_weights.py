"""Download trained checkpoints listed in configs/weights_manifest.yaml.

Checkpoints are not committed to git. Upload them to a GitHub Release, then add
each file's URL and sha256 to the manifest.

Usage:
    python scripts/download_weights.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils import REPO_ROOT, load_yaml  # noqa: E402


def main() -> int:
    manifest = load_yaml("configs/weights_manifest.yaml")
    out_dir = REPO_ROOT / "weights"
    out_dir.mkdir(exist_ok=True)
    for item in manifest.get("weights", []):
        name, url = item.get("name"), (item.get("url") or "").strip()
        if not url:
            print(f"[skip] {name}: no url in manifest yet")
            continue
        dest = out_dir / name
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, dest)
        expected = (item.get("sha256") or "").strip().lower()
        if expected:
            actual = hashlib.sha256(dest.read_bytes()).hexdigest()
            if actual != expected:
                dest.unlink()
                raise SystemExit(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
        print(f"  -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())