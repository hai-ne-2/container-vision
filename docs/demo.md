# Demo video trên CPU

Từ thư mục project, chạy:

```bash
.venv/bin/streamlit run container_vision/app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 512
```

Mở `http://127.0.0.1:8501`. UI nhận MP4/WebM hoặc video mẫu, chọn stride 1/4/8, chọn xử lý nhanh hoặc mô phỏng timestamp nguồn, hiển thị frame cùng bbox/layout/OCR/ISO/track/consensus, và cho tải MP4/JSONL. Nút thử 8 giây đầu giúp kiểm tra nhanh. OCR policy mặc định `track_cache`; `baseline` còn để đối chứng. Upload/output ghi vào `data/analysis/demo_m4/ui_runs/` và không được đưa lên Git.

Chạy CLI với một đường output mới:

```bash
.venv/bin/python scripts/run_container_vision.py --video /duong/dan/video.mp4 --output data/analysis/demo_m4/my_run.mp4 --frame-stride 1
```

Cần `ffmpeg`/`ffprobe` có `libx264`, hai venv, upstream YOLOX/PaddleOCR và checkpoint/ONNX graph trong `models/` đúng SHA khóa; xem [hướng dẫn cài đặt](../README.md#9-cài-đặt-và-sử-dụng). Video mẫu và artifact đối chứng chỉ có trên máy phát triển, không nằm trong Git. Chạy `.venv/bin/python scripts/verify_install.py` để kiểm tra model và upstream trước demo.

Video đối chứng: baseline (`data/analysis/demo_m4/m41_cli_baseline.mp4`; chỉ có trên máy có artifact) và track cache (`data/analysis/demo_m4/m41_cli_track_cache_stable.mp4`; chỉ có trên máy có artifact). Trên video OBS `container_trucks_02.mp4` (2.678 frame, 89,28 giây), CLI baseline/cache lần lượt 15,81/17,90 processing FPS; Streamlit AppTest 12,49/13,83 FPS. Cache giảm 101/573 OCR request (17,63%). Video không có ground truth, vì vậy không suy ra accuracy từ ISO-valid hay consensus; tốc độ này chưa đạt 30 FPS. Số liệu chi tiết ở [M5](final_results.md). AppTest đo callback Python, chưa đo trình duyệt vẽ lên màn hình.
