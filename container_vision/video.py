"""Video/image processing with the locked models and tracking policy."""

import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .models import (E1, LOCK, OCR_LOCK, ONNX_DIR, ROOT, T1, V2, V12, OCRClient,
                     checked_ocr_checkpoint, detect, load_detector, sha256)
from .tracking import ConsensusTracker

def probe_video(path):
    """Read actual frame timestamps; WebM container frame-count metadata may be wrong."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
               "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
               "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames",
               "-show_entries", "format=duration,size", "-of", "json", str(path)]
    result = json.loads(subprocess.check_output(command, text=True))
    stream = result["streams"][0]
    timestamps = [float(row["best_effort_timestamp_time"]) for row in result["frames"]
                  if "best_effort_timestamp_time" in row]
    duration = float(result["format"]["duration"])
    if not timestamps or duration <= 0:
        raise ValueError("Video has no usable frame timestamps/duration")
    return {"codec": stream["codec_name"], "width": stream["width"],
            "height": stream["height"], "nominal_fps": stream["r_frame_rate"],
            "actual_frames": len(timestamps), "duration_seconds": duration,
            "average_fps": len(timestamps) / duration,
            "size_bytes": int(result["format"]["size"]),
            "timestamps": timestamps}

def draw_result(frame, detections):
    """Render the existing result fields without changing inference."""
    labels = []
    for item in detections:
        x0, y0, x1, y1 = item["box"]
        confirmed = bool(item["consensus"])
        color = (0, 180, 0) if confirmed else ((0, 200, 240) if item["iso_valid"] else (0, 70, 220))
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        code = item["normalized"] or "-"
        state = "CONFIRMED" if confirmed else ("ISO OK" if item["iso_valid"] else "UNCONFIRMED")
        lines = [f"#{item['track_id']} {item['layout']} {state}",
                 f"OCR {code}" + (f" | {item['consensus']}" if confirmed else "")]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness, line_height = 0.55, 2, 22
        width = min(frame.shape[1] - 1, max(cv2.getTextSize(s, font, scale, thickness)[0][0]
                                            for s in lines) + 12)
        height = line_height * len(lines) + 2
        preferred = max(0, y0 - height - 4)
        left = max(0, min(x0, frame.shape[1] - width - 1))
        candidates = ([preferred - step * (height + 3) for step in range(8)] +
                      [y1 + 3 + step * (height + 3) for step in range(8)])
        top = next((candidate for candidate in candidates
                    if 0 <= candidate and candidate + height < frame.shape[0] and
                    all(left + width < ax0 or left > ax1 or candidate + height < ay0 or
                        candidate > ay1 for ax0, ay0, ax1, ay1 in labels)), preferred)
        labels.append((left, top, left + width, top + height))
        cv2.rectangle(frame, (left, top), (left + width, top + height),
                      (25, 25, 25), -1)
        for index, line in enumerate(lines):
            cv2.putText(frame, line, (left + 5, top + line_height * (index + 1) - 5),
                        font, scale, color, thickness, cv2.LINE_AA)

def rss_mib_with_children():
    import psutil

    parent = psutil.Process()
    total = 0
    for member in [parent, *parent.children(recursive=True)]:
        try:
            total += member.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / 2**20

def process(args, on_frame=None):
    setup_started = time.perf_counter()
    inference = json.loads(OCR_LOCK.read_text())
    if (inference["ocr_dataset_fingerprint"] != V12 or
            (args.layout_method != inference["layout_method"] and not args.diagnostic_unlocked)):
        raise ValueError("OCR inference configuration differs from the validation lock")
    if ((args.backend != inference["cpu_backend"] or args.threads != inference["cpu_threads"])
            and not args.diagnostic_unlocked):
        raise ValueError("CPU backend/threads differ from the validation lock")
    if args.horizontal_only and not args.diagnostic_unlocked:
        raise ValueError("Horizontal-only mode is diagnostic; pass --diagnostic-unlocked")
    t1 = checked_ocr_checkpoint(args.t1_checkpoint, "T1",
                                "5b3e360f10a4946415c5ed2f4cce3c2491287c5d13ed6db8748e292b46282115")
    v2 = None if args.horizontal_only else checked_ocr_checkpoint(args.v2_checkpoint, "V2_rotation", V12)
    if (t1["sha256"] != inference["t1_checkpoint_sha256"] or
            (v2 is not None and v2["sha256"] != inference["v2_checkpoint_sha256"]) or
            sha256(E1) != inference["e1_checkpoint_sha256"]):
        raise ValueError("Checkpoint differs from locked OCR pipeline")
    if args.backend == "onnx":
        if sha256(ONNX_DIR / "export_manifest.json") != inference["onnx_export_manifest_sha256"]:
            raise ValueError("ONNX export manifest SHA differs from CPU lock")
        manifest = json.loads((ONNX_DIR / "export_manifest.json").read_text())
        for name, checkpoint in (("e1", E1), ("t1", args.t1_checkpoint), ("v2", args.v2_checkpoint)):
            entry = manifest["files"][name]
            if (entry["checkpoint_sha256"] != sha256(checkpoint) or
                    entry["onnx_sha256"] != inference["onnx_models_sha256"][name] or
                    entry["onnx_sha256"] != sha256(ONNX_DIR / f"{name}_fp32.onnx")):
                raise ValueError("ONNX export or source checkpoint SHA differs: " + name)
    detector = load_detector(args.backend, args.threads)
    source = args.image or args.video
    video_info = probe_video(source) if args.video else None
    max_seconds = getattr(args, "max_seconds", None)
    simulate_realtime = getattr(args, "simulate_realtime", False)
    ocr_policy = getattr(args, "ocr_policy", "track_cache")
    if ocr_policy not in ("baseline", "track_cache"):
        raise ValueError("Unknown OCR policy")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("--max-seconds must be positive")
    selected_frames = (sum(t < max_seconds for t in video_info["timestamps"])
                       if max_seconds is not None and video_info else
                       video_info["actual_frames"] if video_info else 1)
    if selected_frames < 1:
        raise ValueError("No frames selected from video")
    selected_duration = (min(max_seconds, video_info["duration_seconds"])
                         if max_seconds is not None and video_info else
                         video_info["duration_seconds"] if video_info else 1.0)
    expected_processed = (selected_frames + args.frame_stride - 1) // args.frame_stride
    output_fps = expected_processed / selected_duration
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise FileNotFoundError("Cannot open input: " + str(source))
    if args.output.exists() or args.output.with_suffix(".jsonl").exists():
        raise FileExistsError("Output already exists; choose another --output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    tracker = ConsensusTracker()
    processed = skipped = 0
    frame_latencies = []
    peak_rss_mib = rss_mib_with_children()
    tracks_seen = set()
    first_seen = {}
    sightings = Counter()
    confirmations = {}
    timings = Counter()
    ocr_requests = ocr_model_calls = cached_reuses = rechecks = invalidations = 0
    frame_latencies_with_ui = []
    client = OCRClient(args)
    startup_wall = time.perf_counter() - setup_started
    try:
        with args.output.with_suffix(".jsonl").open("w") as log:
            index = 0
            loop_started = time.perf_counter()
            while True:
                read_started = time.perf_counter()
                ok, frame = capture.read()
                timings["video_decode_ms"] += (time.perf_counter() - read_started) * 1000
                if not ok:
                    break
                source_time = (video_info["timestamps"][index]
                               if video_info and index < len(video_info["timestamps"])
                               else index / max(output_fps * args.frame_stride, 1.0))
                if max_seconds is not None and source_time >= max_seconds:
                    break
                if simulate_realtime and video_info:
                    delay = source_time - (time.perf_counter() - loop_started)
                    if delay > 0:
                        time.sleep(delay)
                if index % args.frame_stride:
                    skipped += 1
                    index += 1
                    continue
                started = time.perf_counter()
                if writer is None and args.video:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             output_fps, (width, height))
                    if not writer.isOpened():
                        raise IOError("Cannot create video output")
                detect_started = time.perf_counter()
                detections = detect(frame, detector)
                timings["detector_ms"] += (time.perf_counter() - detect_started) * 1000
                if ocr_policy == "track_cache":
                    association_started = time.perf_counter()
                    associated = tracker.associate(index, detections)
                    timings["association_ms"] += (time.perf_counter() - association_started) * 1000
                    tracked = []
                    for item in associated:
                        track = tracker.tracks[item["track_id"]]
                        confirmed = bool(track["confirmed"])
                        since_ocr = (index - track["last_ocr_frame"]
                                     if track["last_ocr_frame"] is not None else None)
                        weak_match = (item["association_iou"] is not None and
                                      item["association_iou"] < 0.5 and since_ocr is not None and
                                      since_ocr >= 3)
                        needs_ocr = (not confirmed or since_ocr >= 15 or weak_match)
                        if needs_ocr:
                            if confirmed:
                                rechecks += 1
                            x0, y0, x1, y1 = item["box"]
                            ocr_result = client.recognize(frame[y0:y1, x0:x1])
                            ocr_requests += 1
                            ocr_model_calls += ocr_result["ocr_calls"]
                            timings["ocr_png_encode_ms"] += ocr_result["client_timing_ms"]["png_encode"]
                            timings["ocr_ipc_estimate_ms"] += ocr_result["client_timing_ms"]["ipc_overhead_estimate"]
                            for key, value in ocr_result["worker_timing_ms"].items():
                                timings["ocr_worker_" + key + "_ms"] += value
                            item.update(ocr_result)
                            vote_started = time.perf_counter()
                            result = tracker.observe(item, index, sticky=True)
                            timings["consensus_ms"] += (time.perf_counter() - vote_started) * 1000
                            invalidations += result["consensus_invalidated"]
                        else:
                            cached_reuses += 1
                            result = tracker.cached(item)
                        tracked.append(result)
                else:
                    for item in detections:
                        x0, y0, x1, y1 = item["box"]
                        ocr_result = client.recognize(frame[y0:y1, x0:x1])
                        ocr_requests += 1
                        ocr_model_calls += ocr_result["ocr_calls"]
                        timings["ocr_png_encode_ms"] += ocr_result["client_timing_ms"]["png_encode"]
                        timings["ocr_ipc_estimate_ms"] += ocr_result["client_timing_ms"]["ipc_overhead_estimate"]
                        for key, value in ocr_result["worker_timing_ms"].items():
                            timings["ocr_worker_" + key + "_ms"] += value
                        item.update(ocr_result)
                    association_started = time.perf_counter()
                    tracked = tracker.update(index, detections)
                    timings["association_ms"] += (time.perf_counter() - association_started) * 1000
                for item in tracked:
                    track_id = item["track_id"]
                    tracks_seen.add(track_id)
                    first_seen.setdefault(track_id, (index, source_time, time.perf_counter()))
                    sightings[track_id] += 1
                    if item["consensus"] and track_id not in confirmations:
                        first_frame, first_time, first_wall = first_seen[track_id]
                        confirmations[track_id] = {"track_id": track_id,
                            "code": item["consensus"], "first_frame": first_frame,
                            "confirmed_frame": index,
                            "time_to_consensus_source_s": source_time - first_time,
                            "time_to_consensus_wall_s": time.perf_counter() - first_wall,
                            "observations_to_consensus": sightings[track_id]}
                render_started = time.perf_counter()
                draw_result(frame, tracked)
                if writer is not None:
                    writer.write(frame)
                elif args.image:
                    if not cv2.imwrite(str(args.output), frame):
                        raise IOError("Cannot write image output")
                timings["render_and_video_write_ms"] += (time.perf_counter() - render_started) * 1000
                latency_ms = (time.perf_counter() - started) * 1000
                frame_latencies.append(latency_ms)
                peak_rss_mib = max(peak_rss_mib, rss_mib_with_children())
                processed += 1
                if on_frame is None and processed % 100 == 0:
                    print(f"video: {processed} processed, {skipped} skipped, "
                          f"source frame {index + 1}/{selected_frames}", flush=True)
                if on_frame is not None:
                    callback_started = time.perf_counter()
                    callback_parts = on_frame({"frame_index": index, "source_time_s": source_time,
                              "frame_bgr": frame, "detections": tracked,
                              "processed": processed, "skipped": skipped,
                              "selected_frames": selected_frames,
                              "latency_ms": latency_ms,
                              "elapsed_wall_s": time.perf_counter() - loop_started,
                              "confirmations": list(confirmations.values())})
                    timings["ui_callback_ms"] += (time.perf_counter() - callback_started) * 1000
                    if callback_parts:
                        for key, value in callback_parts.items():
                            timings["ui_" + key + "_ms"] += value
                latency_with_ui_ms = (time.perf_counter() - started) * 1000
                frame_latencies_with_ui.append(latency_with_ui_ms)
                log.write(json.dumps({"frame": index, "source_time_s": source_time,
                    "latency_ms": latency_ms, "latency_including_ui_ms": latency_with_ui_ms,
                    "detections": tracked}) + "\n")
                index += 1
            loop_wall = time.perf_counter() - loop_started
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        client.close()
    encoding_wall = 0.0
    if args.video and processed:
        browser_output = args.output.with_name(args.output.stem + ".h264.tmp.mp4")
        encode_started = time.perf_counter()
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(args.output), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-an", str(browser_output)], check=True)
        encoding_wall = time.perf_counter() - encode_started
        os.replace(browser_output, args.output)
    by_code = {}
    for item in confirmations.values():
        by_code.setdefault(item["code"], []).append(item["track_id"])
    summary = {"input": str(source), "output": str(args.output),
               "processed_frames": processed, "skipped_frames": skipped,
               "processed_fraction": processed / (processed + skipped) if processed + skipped else 0,
               "selected_source_frames": selected_frames,
               "source_frames_read": processed + skipped,
               "max_seconds": max_seconds,
               "simulate_realtime": simulate_realtime,
               "output_fps": output_fps,
               "output_codec": "h264" if args.video else "image",
               "output_duration_estimate_s": processed / output_fps if args.video else None,
               "video_encoding_wall_seconds": encoding_wall,
               "input_video": {k: v for k, v in video_info.items() if k != "timestamps"}
                   if video_info else None,
               "processing_wall_seconds": loop_wall,
               "startup_wall_seconds": startup_wall,
               "processing_fps": processed / loop_wall if loop_wall > 0 else 0,
               "compute_only_fps": processed / (sum(frame_latencies) / 1000)
                   if frame_latencies else 0,
               "latency_p50_ms": float(np.percentile(frame_latencies, 50)) if frame_latencies else None,
               "latency_p95_ms": float(np.percentile(frame_latencies, 95)) if frame_latencies else None,
               "latency_including_ui_p50_ms": float(np.percentile(frame_latencies_with_ui, 50))
                   if frame_latencies_with_ui else None,
               "latency_including_ui_p95_ms": float(np.percentile(frame_latencies_with_ui, 95))
                   if frame_latencies_with_ui else None,
               "peak_rss_mib": peak_rss_mib,
               "ocr_policy": ocr_policy, "ocr_requests": ocr_requests,
               "ocr_model_calls": ocr_model_calls, "cached_reuses": cached_reuses,
               "ocr_rechecks": rechecks, "consensus_invalidations": invalidations,
               "component_total_ms": dict(timings),
               "track_count": len(tracks_seen),
               "confirmed_track_count": len(confirmations),
               "unique_confirmed_code_count": len(by_code),
               "duplicate_confirmed_codes_across_tracks":
                   {code: ids for code, ids in by_code.items() if len(ids) > 1},
               "confirmations": list(confirmations.values()),
               "detector_sha256": sha256(E1), "t1": t1, "v2": v2,
               "layout_method": args.layout_method, "horizontal_only": args.horizontal_only,
               "backend": args.backend, "threads": args.threads}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary
