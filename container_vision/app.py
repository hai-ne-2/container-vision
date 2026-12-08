"""Local Streamlit demo for the locked ContainerVision CPU pipeline."""

import hashlib
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from container_vision.models import T1, V2  # noqa: E402
from container_vision.video import process, probe_video  # noqa: E402

SAMPLES = {"OBS 02 (M4.1)": ROOT / "data/demo/container_trucks_02.mp4",
           "Trucks 01 (M4)": ROOT / "data/demo/container_trucks_01.webm"}
OUTPUTS = ROOT / "data/analysis/demo_m4/ui_runs"

st.set_page_config(page_title="ContainerVision", layout="wide")
st.title("ContainerVision")
st.caption("E1 → L8 → T1/V2/Linewise → ISO 6346 → IoU tracking · ONNX Runtime FP32 / 4 CPU threads")

source_mode = st.radio("Nguồn video", ["Video mẫu trong project", "Upload MP4/WebM"], horizontal=True)
uploaded = st.file_uploader("Chọn video MP4 hoặc WebM", type=["mp4", "webm"]) if source_mode.startswith("Upload") else None
sample_name = st.selectbox("Video mẫu", list(SAMPLES)) if source_mode.startswith("Video mẫu") else None
stride = st.selectbox("Frame stride", [1, 4, 8], index=1,
                      help="Xử lý một frame mỗi N frame; các frame khác vẫn được đọc và đếm là bỏ qua.")
ocr_policy = st.selectbox("Chính sách OCR", ["baseline", "track_cache"], index=1,
                          help="Baseline gọi OCR trên mọi bbox; track_cache chỉ dùng cache sau consensus và kiểm tra lại định kỳ.")
mode = st.radio("Chế độ", ["Xử lý toàn bộ nhanh nhất", "Mô phỏng camera theo thời gian nguồn"],
                horizontal=True)
short_preview = st.checkbox("Chỉ chạy thử 8 giây đầu", value=False)
st.caption("Mô phỏng camera giữ nhịp theo timestamp nguồn khi CPU xử lý kịp; nếu chậm, độ trễ sẽ tích lũy. "
           "Cả hai chế độ dùng cùng model và cùng frame stride.")


def save_upload(file, directory):
    suffix = Path(file.name).suffix.lower()
    if suffix not in (".mp4", ".webm"):
        raise ValueError("Chỉ nhận MP4/WebM")
    path = directory / ("uploaded" + suffix)
    digest = hashlib.sha256()
    file.seek(0)
    with path.open("wb") as target:
        while chunk := file.read(1024 * 1024):
            target.write(chunk)
            digest.update(chunk)
    return path, digest.hexdigest()


if st.button("Bắt đầu xử lý", type="primary"):
    if source_mode.startswith("Upload") and uploaded is None:
        st.error("Hãy chọn video MP4/WebM trước khi chạy.")
    elif source_mode.startswith("Video mẫu") and not SAMPLES[sample_name].is_file():
        st.error(f"Thiếu video mẫu: {SAMPLES[sample_name]}")
    else:
        run_dir = OUTPUTS / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
        run_dir.mkdir(parents=True)
        if uploaded is not None and source_mode.startswith("Upload"):
            source, uploaded_sha = save_upload(uploaded, run_dir)
        else:
            source, uploaded_sha = SAMPLES[sample_name], None
        with st.spinner("Đọc metadata và timestamp thật của video…"):
            metadata = probe_video(source)
        st.write({k: v for k, v in metadata.items() if k != "timestamps"})

        progress = st.progress(0.0, text="Đang khởi tạo model…")
        current_metrics = st.empty()
        preview = st.empty()
        latest = st.empty()
        history = st.empty()
        latencies = []

        def show_frame(info):
            ui_started = time.perf_counter()
            latencies.append(info["latency_ms"])
            progress.progress(min(1.0, (info["frame_index"] + 1) / info["selected_frames"]),
                              text=f"Frame nguồn {info['frame_index'] + 1}/{info['selected_frames']}")
            fps = info["processed"] / max(info["elapsed_wall_s"], 1e-9)
            current_metrics.markdown(
                f"**Đã xử lý:** {info['processed']} · **Bỏ qua:** {info['skipped']} · "
                f"**Processing FPS:** {fps:.2f} · **P50/P95:** "
                f"{np.percentile(latencies, 50):.0f}/{np.percentile(latencies, 95):.0f} ms · "
                f"**Thời gian nguồn:** {info['source_time_s']:.2f} s")
            metrics_ms = (time.perf_counter() - ui_started) * 1000
            preview_started = time.perf_counter()
            frame = info["frame_bgr"]
            width = min(960, frame.shape[1])
            shown = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])))
            preview.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB),
                          caption="Frame đã xử lý: bbox, layout, track, OCR, ISO và consensus")
            preview_ms = (time.perf_counter() - preview_started) * 1000
            table_started = time.perf_counter()
            latest.dataframe([
                {"track": item["track_id"], "layout": item["layout"],
                 "OCR": item["normalized"], "ISO": item["iso_valid"],
                 "consensus": item["consensus"], "cache": item["ocr_cached"],
                 "confidence": round(item["confidence"], 3)}
                for item in info["detections"]], hide_index=True)
            history.dataframe(info["confirmations"], hide_index=True)
            return {"metrics": metrics_ms, "preview": preview_ms,
                    "tables": (time.perf_counter() - table_started) * 1000}

        output = run_dir / "result.mp4"
        args = SimpleNamespace(image=None, video=source, output=output,
                               layout_method="L8", t1_checkpoint=T1, v2_checkpoint=V2,
                               ocr_python=ROOT / "data/external/ocr/.venv/bin/python",
                               horizontal_only=False, diagnostic_unlocked=False,
                               backend="onnx", threads=4, frame_stride=stride,
                               ocr_policy=ocr_policy,
                               max_seconds=8.0 if short_preview else None,
                               simulate_realtime=mode.startswith("Mô phỏng"))
        try:
            summary = process(args, on_frame=show_frame)
        except Exception as error:
            st.error(f"Xử lý dừng: {error}")
            st.caption(f"Artifact đã ghi trước lỗi vẫn ở {run_dir}")
        else:
            progress.progress(1.0, text="Hoàn thành")
            st.session_state["last_demo_run"] = {
                "output": str(output), "summary": str(output.with_suffix(".summary.json")),
                "jsonl": str(output.with_suffix(".jsonl")), "uploaded_sha256": uploaded_sha}
            st.success(f"Hoàn thành {summary['processed_frames']} frame, "
                       f"{summary['confirmed_track_count']} track có consensus.")

if "last_demo_run" in st.session_state:
    record = st.session_state["last_demo_run"]
    video = Path(record["output"])
    if video.is_file():
        st.subheader("Kết quả")
        st.video(str(video))
        with video.open("rb") as stream:
            st.download_button("Tải video kết quả MP4", stream, file_name=video.name,
                               mime="video/mp4")
        for label, key, mime in (("Tải JSONL từng frame", "jsonl", "application/json"),
                                 ("Tải summary JSON", "summary", "application/json")):
            path = Path(record[key])
            st.download_button(label, path.read_bytes(), file_name=path.name, mime=mime)
        st.caption(f"File local: {video.parent}")
