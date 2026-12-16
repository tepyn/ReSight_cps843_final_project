"""Download and extract the dataset described in data/source.yaml.

Usage:
    python scripts/download_data.py            # skips if the dataset is already in place
    python scripts/download_data.py --force    # re-download and overwrite

If you obtained the dataset manually, just unzip it to the directory given by
`path` in data/dataset.yaml and skip this script.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils import REPO_ROOT, load_yaml  # noqa: E402


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(zip_path: Path, dest: Path) -> None:
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            target = (dest / member).resolve()
            if dest != target and dest not in target.parents:
                raise RuntimeError(f"Refusing to extract outside destination: {member}")
        z.extractall(dest)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", default="data/source.yaml") 
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    src = load_yaml(args.source)
    dest = REPO_ROOT / src.get("extract_to", "data/dataset")
    if dest.exists() and any(dest.iterdir()) and not args.force:
        print(f"Dataset already present at {dest} (use --force to re-download).")
        return 0

    url = (src.get("url") or "").strip()
    if not url:
        raise SystemExit(
            f"No download URL set in {args.source}. Fill in `url` (and ideally `sha256`), "
            "or unzip the dataset manually into the folder named by `path` in data/dataset.yaml."
        )

    dest.mkdir(parents=True, exist_ok=True)
    archive = dest.parent / "_dataset_download.zip"
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, archive)

    expected = (src.get("sha256") or "").strip().lower()
    actual = sha256_of(archive)
    if expected and actual != expected:
        archive.unlink()
        raise SystemExit(f"Checksum mismatch: expected {expected}, got {actual}")
    if not expected:
        print(f"[note] no sha256 in {args.source}; downloaded file hash is {actual} - add it to pin the dataset.")

    safe_extract(archive, dest)
    archive.unlink()
    print(f"Extracted to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())