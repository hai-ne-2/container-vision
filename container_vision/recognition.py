"""PP-OCRv4 loading, decoding and ISO 6346 checks for locked inference."""

import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "data/external/PaddleOCR"

ISO = re.compile(r"[A-Z]{3}[UJZ][0-9]{7}")
ISO_VALUES = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (10, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38)))


def normalize(raw):
    """Uppercase, then retain ASCII A-Z/0-9; strict metric uses raw unchanged."""
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def iso_checksum(text):
    if not ISO.fullmatch(text or ""):
        return False
    value = sum((ISO_VALUES[c] if c.isalpha() else int(c)) * (2 ** i)
                for i, c in enumerate(text[:10])) % 11
    return (0 if value == 10 else value) == int(text[-1])


def setup_cpu():
    import paddle
    paddle.set_device("cpu")
    paddle.seed(42)
    np.random.seed(42)
    random.seed(42)
    return paddle


def build_recognizer():
    """Use the same architecture, dictionary, CTC decoder and resize as training."""
    sys.path.insert(0, str(UPSTREAM))
    import yaml
    from ppocr.modeling.architectures import build_model
    from ppocr.postprocess import build_post_process
    from ppocr.data.imaug.rec_img_aug import RecResizeImg

    config = yaml.safe_load((UPSTREAM / "configs/rec/PP-OCRv4/en_PP-OCRv4_rec.yml").read_text())
    config["Global"]["character_dict_path"] = str(UPSTREAM / "ppocr/utils/en_dict.txt")
    decoder = build_post_process(config["PostProcess"], config["Global"])
    n = len(decoder.character)
    config["Architecture"]["Head"]["out_channels_list"] = {
        "CTCLabelDecode": n, "NRTRLabelDecode": n + 3}
    model = build_model(config["Architecture"])
    resize = RecResizeImg([3, 48, 320])
    return model, decoder, resize


def recognize_many(model, decoder, resize, images):
    import paddle
    result = []
    with paddle.no_grad():
        for start in range(0, len(images), 32):
            group = images[start:start + 32]
            arrays = [resize({"image": cv2.cvtColor(image, cv2.COLOR_RGB2BGR)})["image"]
                      for image in group]
            logits = model(paddle.to_tensor(np.stack(arrays), dtype="float32"))
            result.extend((str(text), float(confidence)) for text, confidence in decoder(logits))
    return result
