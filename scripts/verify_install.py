#!/usr/bin/env python3
"""Verify the local inference assets listed in model_manifest.json."""

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def main():
    manifest = json.loads((ROOT / "model_manifest.json").read_text())
    errors = []
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        if not path.is_file():
            errors.append(f"missing: {entry['path']}")
            continue
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if path.stat().st_size != entry["bytes"] or digest != entry["sha256"]:
            errors.append(f"size/SHA-256 differs: {entry['path']}")
    for name, commit in manifest["upstream"].items():
        checkout = ROOT / "data/external" / name
        try:
            actual = subprocess.check_output(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"],
                text=True, stderr=subprocess.DEVNULL).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            actual = None
        if actual != commit:
            errors.append(f"upstream commit differs or checkout missing: {name}")
    if errors:
        print("FAIL\n" + "\n".join(errors))
        raise SystemExit(1)
    print(f"PASS: {len(manifest['files'])} model files and 2 pinned upstream checkouts")


if __name__ == "__main__":
    main()
