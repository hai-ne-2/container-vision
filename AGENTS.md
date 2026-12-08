# ContainerVision

Nhận diện mã container ISO 6346 gần thời gian thực từ video upload; demo phát lại như camera. Training lịch sử chạy trên GPU Colab/Kaggle; sản phẩm chạy offline trên CPU laptop.

## Trạng thái khóa

- M0–M5 đã hoàn thành. Kết quả và giới hạn ở `docs/final_results.md`.
- Chỉ dùng PranW v7 và Dasad v1. Detection v1.0 cùng OCR v1.0/v1.1/v1.2 đều frozen; fingerprint ở `docs/datasets.md`. Không sửa ZIP, ảnh, bbox, split, manifest, nhãn, `scripts/detection_decisions.json` hoặc script chuẩn bị Detection.
- Inference: E1 input 416, L8, T1 ngang, V2 v1.2 dọc, Linewise nhiều dòng; ONNX Runtime FP32/4 CPU threads, ISO 6346, IoU tracking, temporal consensus và OCR cache theo track cho video. SHA khóa ở `scripts/ocr_inference_config.json`. Không dùng test để tuning.

## Source hiện hành

- `container_vision/`: code sản phẩm (`models`, `recognition`, `layout`, `tracking`, `video`, `app`).
- `scripts/`: CLI, cấu hình inference đã khóa, script và quyết định tái lập Detection.
- `tests/`: regression tests cho inference.
- `models/`: checkpoint và ONNX graph cuối, Git ignore.
- `data/`: nguồn, frozen dataset, upstream, video và artifact cuối, Git ignore.
- `docs/`: hướng dẫn ngắn và kết quả cuối. Chi tiết training/audit đã được lưu ngoài project tại `../container-vision-archive-2026-12-08/`; không xóa archive.

Giữ source đơn giản, không thêm abstraction hoặc thư mục không cần thiết. Không tự đổi model, thuật toán, threshold hoặc kết quả thực nghiệm đã khóa.
