#!/usr/bin/env python3
"""CLI entrypoint for the locked ContainerVision CPU pipeline."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from container_vision.models import (E1, LOCK, OCR_LOCK, ONNX_DIR, OCRClient, T1, V2, V12,
                                     checked_ocr_checkpoint, detect, load_detector, ocr_worker, sha256)
from container_vision.tracking import ConsensusTracker, iou
from container_vision.video import (draw_result, probe_video, process, rss_mib_with_children)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr-worker", action="store_true", help=argparse.SUPPRESS)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--image", type=Path)
    input_group.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--layout-method", choices=("L7", "L8"), default="L8")
    parser.add_argument("--t1-checkpoint", type=Path, default=T1)
    parser.add_argument("--v2-checkpoint", type=Path, default=V2)
    parser.add_argument("--ocr-python", type=Path, default=ROOT / "data/external/ocr/.venv/bin/python")
    parser.add_argument("--backend", choices=("native", "onnx"), default="onnx")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--horizontal-only", action="store_true",
                        help="Explicit partial run while V2 checkpoint is unavailable")
    parser.add_argument("--diagnostic-unlocked", action="store_true",
                        help="Allow a diagnostic layout or horizontal-only override")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--ocr-policy", choices=("baseline", "track_cache"), default="track_cache",
                        help="Default uses confirmed track cache; baseline remains available for comparison")
    parser.add_argument("--max-seconds", type=float,
                        help="Benchmark only the initial source-video seconds")
    parser.add_argument("--simulate-realtime", action="store_true",
                        help="Pace processed input frames by source timestamps")
    args = parser.parse_args()
    if not args.ocr_worker and (not (args.image or args.video) or args.output is None or
                                args.frame_stride < 1 or args.threads < 1):
        parser.error("Provide --image or --video, --output, --frame-stride >= 1 and --threads >= 1")
    ocr_worker(args) if args.ocr_worker else process(args)
