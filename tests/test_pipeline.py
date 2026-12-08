"""Known-answer checks for the real pipeline's checkpoint gates and voting."""

import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace

from container_vision.models import OCR_LOCK, ONNX_DIR, T1, V2, checked_ocr_checkpoint, sha256
from container_vision.detector_config import Exp
from container_vision.recognition import ISO, iso_checksum
from container_vision.tracking import ConsensusTracker, iou
from container_vision.video import process


class PipelineTests(unittest.TestCase):
    def test_detector_exp_matches_locked_inference_shape(self):
        exp = Exp()
        self.assertEqual((exp.num_classes, exp.test_size, exp.test_conf, exp.nmsthre),
                         (1, (416, 416), 0.01, 0.65))

    def test_inference_lock_matches_verified_models(self):
        lock = json.loads(OCR_LOCK.read_text())
        self.assertEqual(lock["layout_method"], "L8")
        self.assertEqual((lock["cpu_backend"], lock["cpu_threads"]), ("onnx", 4))
        self.assertEqual(sha256(ONNX_DIR / "export_manifest.json"),
                         lock["onnx_export_manifest_sha256"])
        for name, digest in lock["onnx_models_sha256"].items():
            self.assertEqual(sha256(ONNX_DIR / f"{name}_fp32.onnx"), digest)
        self.assertEqual(checked_ocr_checkpoint(T1, "T1")["sha256"],
                         lock["t1_checkpoint_sha256"])
        self.assertEqual(checked_ocr_checkpoint(V2, "V2_rotation",
            lock["ocr_dataset_fingerprint"])["sha256"], lock["v2_checkpoint_sha256"])

    def test_iso_structure_and_check_digit(self):
        self.assertIsNotNone(ISO.fullmatch("CSQU3054383"))
        self.assertTrue(iso_checksum("CSQU3054383"))
        self.assertFalse(iso_checksum("CSQU3054384"))
        self.assertFalse(iso_checksum("CSQU305438"))

    def test_t1_baseline_checkpoint_is_intact(self):
        result = checked_ocr_checkpoint(
            T1, "T1", "5b3e360f10a4946415c5ed2f4cce3c2491287c5d13ed6db8748e292b46282115")
        self.assertEqual(result["epoch"], 25)
        self.assertEqual(result["sha256"],
                         "12e538f155de82b4864709e9aed1972ae6be80e3620015c32f7a8183ba3db3b6")

    def test_missing_v2_blocks_full_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                checked_ocr_checkpoint(Path(temp) / "best.pdparams", "V2_rotation")

    def test_cpu_lock_rejects_unselected_backend_and_threads(self):
        for backend, threads in (("native", 4), ("onnx", 8)):
            with self.subTest(backend=backend, threads=threads):
                args = SimpleNamespace(layout_method="L8", backend=backend, threads=threads,
                                       diagnostic_unlocked=False, horizontal_only=False)
                with self.assertRaisesRegex(ValueError, "CPU backend/threads"):
                    process(args)

    def test_iou_assignment_and_temporal_vote(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [2, 0, 12, 10]), 2 / 3)
        tracker = ConsensusTracker(window=4, min_votes=3)
        base = {"box": [0, 0, 10, 10], "normalized": "CSQU3054383", "iso_valid": True}
        first = tracker.update(0, [base])[0]
        self.assertEqual((first["track_id"], first["consensus"]), (1, ""))
        tracker.update(1, [{**base, "box": [1, 0, 11, 10]}])
        third = tracker.update(2, [{**base, "box": [2, 0, 12, 10]}])[0]
        self.assertEqual((third["track_id"], third["consensus"]), (1, "CSQU3054383"))
        invalid = {**base, "iso_valid": False}
        for frame in range(3, 7):
            result = tracker.update(frame, [invalid])[0]
        self.assertEqual(result["consensus"], "")

    def test_one_to_one_tracks(self):
        tracker = ConsensusTracker()
        result = tracker.update(0, [
            {"box": [0, 0, 10, 10]}, {"box": [20, 0, 30, 10]}])
        self.assertEqual([row["track_id"] for row in result], [1, 2])
        result = tracker.update(1, [
            {"box": [20, 0, 30, 10]}, {"box": [0, 0, 10, 10]}])
        self.assertEqual([row["track_id"] for row in result], [2, 1])

    def test_cache_never_adds_votes_or_crosses_tracks(self):
        tracker = ConsensusTracker()
        ocr = {"layout": "horizontal", "layout_reason": "test", "raw": "CSQU3054383",
               "normalized": "CSQU3054383", "confidence": 1.0,
               "iso_valid": True, "abstained": False}
        for frame in range(3):
            item = tracker.associate(frame, [{"box": [0, 0, 100, 30]}])[0]
            result = tracker.observe({**item, **ocr}, frame, sticky=True)
        self.assertEqual(result["consensus"], "CSQU3054383")
        votes_before = list(tracker.tracks[1]["votes"])
        item = tracker.associate(3, [{"box": [0, 0, 100, 30]}])[0]
        cached = tracker.cached(item)
        self.assertTrue(cached["ocr_cached"])
        self.assertEqual(cached["ocr_calls"], 0)
        self.assertEqual(list(tracker.tracks[1]["votes"]), votes_before)
        separate = tracker.associate(4, [{"box": [300, 0, 400, 30]}])[0]
        self.assertEqual(separate["track_id"], 2)
        with self.assertRaisesRegex(ValueError, "before consensus"):
            tracker.cached(separate)

    def test_conflicting_recheck_invalidates_sticky_consensus(self):
        tracker = ConsensusTracker()
        base = {"layout": "horizontal", "layout_reason": "test", "raw": "CSQU3054383",
                "normalized": "CSQU3054383", "confidence": 1.0,
                "iso_valid": True, "abstained": False}
        for frame in range(3):
            item = tracker.associate(frame, [{"box": [0, 0, 100, 30]}])[0]
            tracker.observe({**item, **base}, frame, sticky=True)
        item = tracker.associate(4, [{"box": [0, 0, 100, 30]}])[0]
        result = tracker.observe({**item, **base, "raw": "TXTU4885667",
                                  "normalized": "TXTU4885667"}, 4, sticky=True)
        self.assertTrue(result["consensus_invalidated"])
        self.assertEqual(result["consensus"], "")
        self.assertEqual(list(tracker.tracks[1]["votes"]), ["TXTU4885667"])

    def test_nonvalid_rechecks_do_not_hide_confirmed_code(self):
        tracker = ConsensusTracker()
        base = {"layout": "horizontal", "layout_reason": "test", "raw": "CSQU3054383",
                "normalized": "CSQU3054383", "confidence": 1.0,
                "iso_valid": True, "abstained": False}
        for frame in range(3):
            item = tracker.associate(frame, [{"box": [0, 0, 100, 30]}])[0]
            tracker.observe({**item, **base}, frame, sticky=True)
        for frame in range(3, 6):
            item = tracker.associate(frame, [{"box": [0, 0, 100, 30]}])[0]
            result = tracker.observe({**item, **base, "raw": "CSQ",
                                      "normalized": "CSQ", "iso_valid": False},
                                     frame, sticky=True)
            self.assertEqual(result["consensus"], "CSQU3054383")
        item = tracker.associate(6, [{"box": [0, 0, 100, 30]}])[0]
        self.assertEqual(tracker.cached(item)["normalized"], "CSQU3054383")


if __name__ == "__main__":
    unittest.main()
