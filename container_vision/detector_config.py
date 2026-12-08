"""Inference-only YOLOX-Nano E1 architecture at the pinned upstream commit."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YOLOX_ROOT = ROOT / "data/external/YOLOX"
sys.path.insert(0, str(YOLOX_ROOT))
sys.path.insert(0, str(YOLOX_ROOT / "exps/default"))

from yolox_nano import Exp as NanoExp  # noqa: E402


class Exp(NanoExp):
    def __init__(self):
        super().__init__()
        self.num_classes = 1
        self.input_size = self.test_size = (416, 416)
