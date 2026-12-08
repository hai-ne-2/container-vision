"""Locked detector and OCR inference backends."""

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .recognition import (ISO, build_recognizer, iso_checksum, normalize,
                          recognize_many, setup_cpu)

ROOT = Path(__file__).resolve().parent.parent
E1 = ROOT / "models/e1/best_ckpt.pth"
T1 = ROOT / "models/t1/best.pdparams"
V2 = ROOT / "models/v2/best.pdparams"
LOCK = ROOT / "models/e1/locked_detector.json"
OCR_LOCK = ROOT / "scripts/ocr_inference_config.json"
V12 = "234bbea69684dc2e71b6417d612ce0ce292466a7748859917ea4129912f8a948"
ONNX_DIR = ROOT / "models/onnx"

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def checked_ocr_checkpoint(path, experiment, fingerprint=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Missing OCR checkpoint: " + str(path))
    state = json.loads(path.with_suffix(".json").read_text())
    config = json.loads((path.parent / "run_config.json").read_text())
    if state["model_sha256"] != sha256(path) or config["experiment"] != experiment:
        raise ValueError("OCR checkpoint SHA/experiment differs: " + str(path))
    if fingerprint and config["config"]["ocr_fingerprint"] != fingerprint:
        raise ValueError("OCR checkpoint dataset fingerprint differs: " + str(path))
    return {"path": str(path), "sha256": state["model_sha256"],
            "epoch": state["epoch"], "experiment": experiment}

def ocr_worker(args):
    import numpy as np
    import paddle
    from container_vision.layout import normalize as layout_normalize, rotate_vertical

    setup_cpu()

    def load(path):
        model, decoder, resize = build_recognizer()
        state = paddle.load(str(path))
        expected = model.state_dict()
        if set(state) != set(expected) or any(list(state[k].shape) != list(expected[k].shape) for k in state):
            raise ValueError("OCR model state keys/shapes differ: " + str(path))
        model.set_state_dict(state)
        model.eval()
        return model, decoder, resize

    if args.backend == "onnx":
        import onnxruntime as ort
        _, decoder, resize = build_recognizer()
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        def onnx_model(name):
            session = ort.InferenceSession(str(ONNX_DIR / f"{name}_fp32.onnx"),
                                           sess_options=options, providers=["CPUExecutionProvider"])
            return session, decoder, resize

        def infer_many(checkpoint, images):
            session, decode, resize_image = checkpoint
            arrays = [resize_image({"image": cv2.cvtColor(image, cv2.COLOR_RGB2BGR)})["image"]
                      for image in images]
            result = []
            for array in arrays:
                logits = session.run(None, {session.get_inputs()[0].name: array[None].astype("float32")})[0]
                result.extend((str(text), float(confidence)) for text, confidence in decode(logits))
            return result

        t1 = onnx_model("t1")
        v2 = onnx_model("v2") if not args.horizontal_only else None
    else:
        t1 = load(args.t1_checkpoint)
        v2 = load(args.v2_checkpoint) if not args.horizontal_only else None

        def infer_many(checkpoint, images):
            return recognize_many(checkpoint[0], checkpoint[1], checkpoint[2], images)
    print("CVJSON " + json.dumps({"ready": True, "v2_loaded": v2 is not None}), flush=True)
    for line in sys.stdin:
        try:
            worker_started = time.perf_counter()
            request = json.loads(line)
            data = np.frombuffer(base64.b64decode(request["png"]), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Unreadable crop PNG")
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_decode_ms = (time.perf_counter() - worker_started) * 1000
            layout_started = time.perf_counter()
            layout = layout_normalize(rgb, args.layout_method)
            route = layout.layout
            layout_ms = (time.perf_counter() - layout_started) * 1000
            if route == "horizontal":
                inputs, checkpoint = [rgb], t1
            elif route == "vertical_upright" and v2 is not None:
                inputs, checkpoint = [rotate_vertical(rgb)], v2
            elif route == "multi_line" and layout.success and layout.lines:
                inputs, checkpoint = list(layout.lines), t1
            else:
                reason = "missing_v2_checkpoint" if route == "vertical_upright" else layout.reason
                result = {"layout": route, "layout_reason": reason, "raw": "",
                          "normalized": "", "confidence": 0.0, "iso_valid": False,
                          "ocr_calls": 0, "abstained": True,
                          "worker_timing_ms": {"image_decode": image_decode_ms,
                              "layout": layout_ms, "recognition": 0.0,
                              "total": (time.perf_counter() - worker_started) * 1000}}
                print("CVJSON " + json.dumps(result), flush=True)
                continue
            recognition_started = time.perf_counter()
            predictions = infer_many(checkpoint, inputs)
            recognition_ms = (time.perf_counter() - recognition_started) * 1000
            raw = "".join(value for value, _ in predictions)
            text = normalize(raw)
            result = {"layout": route, "layout_reason": layout.reason, "raw": raw,
                      "normalized": text, "confidence": min(score for _, score in predictions),
                      "iso_valid": bool(ISO.fullmatch(text) and iso_checksum(text)),
                      "ocr_calls": len(predictions), "abstained": False,
                      "worker_timing_ms": {"image_decode": image_decode_ms,
                          "layout": layout_ms, "recognition": recognition_ms,
                          "total": (time.perf_counter() - worker_started) * 1000}}
            print("CVJSON " + json.dumps(result), flush=True)
        except Exception as error:
            print("CVJSON " + json.dumps({"error": str(error)}), flush=True)

class OCRClient:
    def __init__(self, args):
        backend = getattr(args, "backend", "native")
        threads = getattr(args, "threads", 4)
        command = [str(args.ocr_python), "-u", str(ROOT / "scripts/run_container_vision.py"), "--ocr-worker",
                   "--layout-method", args.layout_method, "--t1-checkpoint", str(args.t1_checkpoint),
                   "--v2-checkpoint", str(args.v2_checkpoint), "--backend", backend,
                   "--threads", str(threads)]
        if args.horizontal_only:
            command.append("--horizontal-only")
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = str(threads)
        environment["FLAGS_paddle_num_threads"] = str(threads)
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, bufsize=1, env=environment)
        ready = self._read()
        if not ready.get("ready"):
            raise RuntimeError("OCR worker did not initialize")

    def _read(self):
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("OCR worker stopped before responding")
            if line.startswith("CVJSON "):
                value = json.loads(line[7:])
                if "error" in value:
                    raise RuntimeError("OCR worker: " + value["error"])
                return value

    def recognize(self, image):
        started = time.perf_counter()
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Could not encode crop PNG")
        encoded_ms = (time.perf_counter() - started) * 1000
        request = {"png": base64.b64encode(encoded).decode("ascii")}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        result = self._read()
        total_ms = (time.perf_counter() - started) * 1000
        result["client_timing_ms"] = {"png_encode": encoded_ms,
            "roundtrip": total_ms,
            "ipc_overhead_estimate": max(0.0, total_ms - encoded_ms -
                result["worker_timing_ms"]["total"])}
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(timeout=10)

def load_detector(backend="native", threads=4):
    from .detector_config import Exp
    from yolox.data.data_augment import preproc
    from yolox.utils import postprocess
    import torch
    lock = json.loads(LOCK.read_text())
    if lock["experiment"] != "E1" or lock["checkpoint_sha256"] != sha256(E1):
        raise ValueError("Locked E1 checkpoint SHA differs")
    commit = subprocess.check_output(["git", "-C", str(ROOT / "data/external/YOLOX"),
                                      "rev-parse", "HEAD"], text=True).strip()
    if commit != lock["yolox_commit"]:
        raise ValueError("Pinned YOLOX commit differs")
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    if backend == "onnx":
        import onnxruntime as ort
        exp = Exp()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        model = ort.InferenceSession(str(ONNX_DIR / "e1_fp32.onnx"),
                                     sess_options=options, providers=["CPUExecutionProvider"])
    else:
        os.environ["CV_EXPERIMENT"] = "E1"
        exp = Exp()
        model = exp.get_model()
        ckpt = torch.load(E1, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
    return model, exp, preproc, postprocess, torch, lock, backend

def detect(frame, detector):
    model, exp, preproc, postprocess, torch, lock, backend = detector
    prepared, scale = preproc(frame, exp.test_size)
    with torch.inference_mode():
        predictions = (torch.from_numpy(model.run(None, {model.get_inputs()[0].name:
            prepared[None].astype("float32")})[0]) if backend == "onnx"
            else model(torch.from_numpy(prepared).unsqueeze(0)))
        output = postprocess(predictions,
                             1, exp.test_conf, exp.nmsthre)[0]
    boxes = []
    if output is None:
        return boxes
    height, width = frame.shape[:2]
    for row in output.tolist():
        score = float(row[4] * row[5])
        if score < lock["confidence"]:
            continue
        x0, y0, x1, y1 = [int(round(value / scale)) for value in row[:4]]
        box = [max(0, x0), max(0, y0), min(width, x1), min(height, y1)]
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append({"box": box, "detection_score": score})
    return boxes
