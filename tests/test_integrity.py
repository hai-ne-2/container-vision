"""Read-only checks for the frozen datasets after project cleanup."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M1 = "18cbcc99e5ca466f512cf1233569f0f19ca5f2975f33e69d8da96299d0f58d55"
OCR = {
    "v1_0": "5b3e360f10a4946415c5ed2f4cce3c2491287c5d13ed6db8748e292b46282115",
    "v1_1": "cebb1f888b4288f1a07607ce9e8173bf18c235c262a87e7a9874c1669ce96ed4",
    "v1_2": "234bbea69684dc2e71b6417d612ce0ce292466a7748859917ea4129912f8a948",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FrozenDatasetTests(unittest.TestCase):
    def test_detection_fingerprint_and_inputs(self):
        folder = ROOT / "data/processed/detection_v1_0"
        if not folder.exists():
            self.skipTest("Frozen detection dataset is not included in Git")
        summary = json.loads((folder / "summary.json").read_text())
        self.assertEqual(summary["version_status"], "frozen_v1.0")
        for source, filename in (("pranw-v7", "pranw-v7-coco.zip"),
                                 ("dasad-v1", "dasad-v1-coco.zip")):
            self.assertEqual(sha256(ROOT / "data/raw" / filename), summary["archive_sha256"][source])
        self.assertEqual(sha256(ROOT / "scripts/prepare_detection.py"), summary["script_sha256"])
        self.assertEqual(sha256(ROOT / "scripts/detection_decisions.json"), summary["decision_sha256"])
        for name, expected in summary["artifact_sha256"].items():
            self.assertEqual(sha256(folder / name), expected, name)
        identity = {key: summary[key] for key in
                    ("seed", "archive_sha256", "decision_sha256", "script_sha256", "artifact_sha256")}
        identity["version"] = "detection_v1.0"
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(fingerprint, summary["dataset_fingerprint_sha256"])
        self.assertEqual(fingerprint, M1)

    def test_ocr_lineage_and_file_hashes(self):
        if not (ROOT / "data/processed").exists():
            self.skipTest("Frozen OCR datasets are not included in Git")
        for version, expected in OCR.items():
            folder = ROOT / "data/processed" / ("ocr_" + version)
            meta = json.loads((folder / "fingerprint.json").read_text())
            self.assertEqual(meta["m1_fingerprint"], M1)
            if version != "v1_0":
                previous = "v1_0" if version == "v1_1" else "v1_1"
                self.assertEqual(meta["parent_fingerprint"], OCR[previous])
            for name, digest in meta["files_sha256"].items():
                self.assertEqual(sha256(folder / name), digest, (version, name))
            identity = {key: value for key, value in meta.items()
                        if key != "dataset_fingerprint_sha256"}
            actual = hashlib.sha256(json.dumps(identity, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest()
            self.assertEqual(actual, meta["dataset_fingerprint_sha256"])
            self.assertEqual(actual, expected)
        roots = [ROOT / "data/processed" / ("ocr_" + version) for version in OCR]
        self.assertEqual(len({sha256(folder / "test_manifest.csv") for folder in roots}), 1)
        self.assertEqual(sha256(roots[1] / "valid_manifest.csv"),
                         sha256(roots[2] / "valid_manifest.csv"))
        for folder, counts in zip(roots, ((2620, 398, 385), (2620, 396, 385), (3785, 396, 385))):
            for split, expected in zip(("train", "valid", "test"), counts):
                with (folder / f"{split}_manifest.csv").open(newline="") as stream:
                    self.assertEqual(sum(1 for _ in csv.DictReader(stream)), expected)
