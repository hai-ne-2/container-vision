# ContainerVision — Nhận diện mã container từ video

## 1. Giới thiệu

ContainerVision là đồ án nhận diện mã container tự động từ video, hướng đến các ứng dụng trong lĩnh vực logistics và quản lý container.

Trong thực tế, mã container có thể được in theo nhiều bố cục khác nhau như hàng ngang, hàng dọc hoặc nhiều dòng. Bên cạnh đó, góc quay, khoảng cách, ánh sáng và chuyển động của phương tiện cũng gây khó khăn cho quá trình nhận dạng.

Đồ án tập trung giải quyết các vấn đề trên, đồng thời tối ưu tốc độ xử lý để hệ thống có thể hoạt động trên laptop sử dụng CPU mà không cần GPU.

## 2. Demo
**Video Demo**

https://github.com/user-attachments/assets/c58ae7a2-98b4-4855-b601-107b05a005a6


Hệ thống cung cấp giao diện Streamlit cho phép người dùng:

- Tải video lên để nhận diện mã container.
- Quan sát bounding box, layout, kết quả OCR và track ID.
- Theo dõi các mã container đã được xác nhận qua nhiều khung hình.
- Theo dõi FPS và độ trễ xử lý.
- Tải xuống video kết quả và dữ liệu nhận dạng.

## 3. Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Input Video] --> B[Frame Extraction]
    B --> C[YOLOX-Nano Detection]
    C --> D[Crop Container Code]
    D --> E[IoU Tracking]
    E --> F{Confirmed Cache?}
    F -->|Yes| N[Reuse Confirmed Code]
    F -->|No / Recheck| G[Layout Classification]
    G -->|Horizontal| H[Horizontal OCR]
    G -->|Vertical| I[Rotation + Vertical OCR]
    G -->|Multi-line| J[Line Segmentation + OCR]
    G -->|Unsupported| K[Abstain]
    H --> L[ISO 6346 Validation]
    I --> L
    J --> L
    L --> M[Temporal Consensus]
    M --> O[Output]
    N --> O
    K --> O
```

## 4. Phương pháp thực hiện

### Container Code Detection

Sử dụng YOLOX-Nano để phát hiện vùng chứa mã container trong từng khung hình.

Hai cấu hình đầu vào 416 × 416 và 640 × 640 được huấn luyện và đánh giá. Cấu hình 416 × 416 được lựa chọn dựa trên sự cân bằng giữa độ chính xác và tốc độ xử lý trên CPU.

### Layout Classification

Mã container không phải lúc nào cũng được trình bày theo hàng ngang. Vì vậy, trước khi thực hiện OCR, hệ thống sử dụng các phương pháp xử lý ảnh truyền thống để xác định bố cục của vùng mã.

Các kỹ thuật được khảo sát bao gồm:

- Thresholding.
- Morphological Operations.
- Projection Profile.
- Connected Component Analysis.
- Phân tích hình học.

### Optical Character Recognition

Sử dụng PP-OCRv4 làm mô hình nhận dạng ký tự và fine-tune trên dữ liệu mã container.

Hệ thống xử lý ba bố cục chính:

| Layout | Phương pháp |
|---|---|
| Horizontal | OCR bằng mô hình T1 |
| Vertical | Xoay ảnh 90° và OCR bằng mô hình V2 |
| Multi-line | Tách từng dòng, OCR và nối kết quả |

Hệ thống có thể từ chối nhận dạng khi không xác định được cách xử lý phù hợp.

### ISO 6346 Validation

Kiểm tra cấu trúc và check digit của mã container theo tiêu chuẩn ISO 6346 nhằm hạn chế việc sử dụng các kết quả OCR không hợp lệ.

### Tracking & Temporal Consensus

Sử dụng IoU Tracking để liên kết các vùng mã container giữa những khung hình liên tiếp.

Thay vì xác nhận mã ngay từ một kết quả OCR, hệ thống tổng hợp nhiều dự đoán trên cùng một track nhằm tăng tính ổn định của kết quả nhận dạng.

### Inference Optimization

Các phương pháp được sử dụng hoặc khảo sát để cải thiện hiệu năng trên CPU:

- Chuyển đổi mô hình sang ONNX.
- Thực nghiệm với số lượng CPU threads khác nhau.
- Khảo sát INT8 Quantization.
- Track-based OCR Caching.

Sau khi một track đạt consensus, hệ thống tái sử dụng mã đã xác nhận và thực hiện OCR kiểm tra lại khi cần thiết, thay vì nhận dạng lặp lại trên mọi khung hình.

Cấu hình cuối cùng sử dụng ONNX Runtime FP32 với 4 CPU threads.

## 5. Dataset

Đồ án sử dụng dữ liệu từ hai nguồn:

- [PranW — Container Number Detection](https://universe.roboflow.com/pranw/container-number-detection-wcunq/dataset/7)
- [Dasad — Container Number](https://universe.roboflow.com/dasad/container-number-pmov4-tvflz/dataset/1)

Dữ liệu được kiểm tra, làm sạch, loại bỏ các mẫu trùng lặp và bổ sung nhãn ký tự phục vụ huấn luyện OCR.

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| Detection v1.0 | 5.410 | 695 | 695 |
| OCR v1.2 | 3.785 | 396 | 385 |

Đơn vị của Detection dataset là ảnh, còn OCR dataset là vùng ảnh chứa mã container (crop).

Chi tiết về quá trình chuẩn bị dữ liệu được trình bày tại [datasets.md](docs/datasets.md).

## 6. Kết quả thực nghiệm

### Object Detection

Đánh giá trên 695 ảnh test với 759 ground-truth bounding box.

| Metric | Kết quả |
|---|---:|
| mAP@50 | 98,72% |
| mAP@50:95 | 62,49% |
| Precision | 95,90% |
| Recall | 98,55% |

### OCR Recognition

Đánh giá trên 385 ground-truth crop với cơ chế phân loại layout tự động.

| Layout | Số mẫu đúng | Exact Match |
|---|---:|---:|
| Horizontal | 276/297 | 92,93% |
| Vertical | 49/60 | 81,67% |
| Multi-line | 16/23 | 69,57% |
| Sideways | 0/1 | 0% |
| Unknown | 4/4 | 100% |
| **Overall** | **345/385** | **89,61%** |

Character Error Rate (CER): **3,68%**.

### End-to-End Evaluation

Đánh giá toàn bộ pipeline Detection → Layout Classification → OCR trên 374 ảnh test chứa 385 mã container.

| Metric | Kết quả |
|---|---:|
| Matched Detection | 384/385 |
| Exact Match | **85,45%** |
| Character Error Rate | 4,39% |

### ONNX Optimization

So sánh Native FP32 và ONNX FP32 trên cùng tập validation end-to-end.

| Metric | Native FP32 | ONNX FP32 |
|---|---:|---:|
| Exact Match | 89,90% | 89,90% |
| Throughput | 2,23 ảnh/s | 3,85 ảnh/s |
| Latency P95 | 732,68 ms | 409,78 ms |

ONNX giúp tăng throughput khoảng 1,73 lần mà không làm thay đổi kết quả nhận dạng trong phép đánh giá này.

### Video Processing

Thực nghiệm trên video Full HD gồm 2.678 frame, sử dụng CPU Intel Core i5-1135G7 và RAM 16 GB.

| Metric | Baseline | OCR Caching |
|---|---:|---:|
| CLI Processing FPS | 15,81 | **17,90** |
| Streamlit AppTest FPS | 12,49 | **13,83** |
| OCR Requests | 573 | **472** |
| Model Forward Calls | 441 | **341** |
| CLI Latency P95 | 226,54 ms | **217,23 ms** |

Track-based OCR Caching giúp giảm 17,63% số yêu cầu OCR và tăng 13,2% tốc độ xử lý CLI.

Video thực nghiệm chưa có ground truth nên không sử dụng để tính độ chính xác nhận dạng. Tốc độ xử lý hiện tại vẫn thấp hơn 30 FPS của video nguồn.

Chi tiết các thí nghiệm, phương pháp đánh giá và phân tích lỗi được trình bày tại [final_results.md](docs/final_results.md).

## 7. Cấu trúc thư mục

```
container-vision/
├── container_vision/    # Source code chính
├── scripts/             # CLI và cấu hình
├── tests/               # Unit tests
├── docs/                # Tài liệu và báo cáo
├── models/              # Model weights và ONNX
├── data/                # Dataset và video
├── .gitignore
└── README.md
```

Model weights, dataset và các artifact thực nghiệm không được lưu trực tiếp trên GitHub.

## 8. Công nghệ sử dụng

- Python
- PyTorch
- YOLOX
- PaddleOCR
- OpenCV
- ONNX Runtime
- Streamlit
- FFmpeg

## 9. Cài đặt và sử dụng

Hỗ trợ đã kiểm chứng: Linux x86_64, Python 3.12, CPU. Cần `git`, `ffmpeg`, `ffprobe` và hai môi trường Python riêng để tránh xung đột PyTorch/PaddlePaddle. Trên Ubuntu, cài `git` và FFmpeg bằng `sudo apt-get update && sudo apt-get install -y git ffmpeg`; kiểm tra `python3.12 --version` trước khi tạo venv. Dataset và video mẫu không có trong Git; hãy upload video của bạn.

```bash
git clone https://github.com/hai-ne-2/container-vision.git
cd container-vision
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
python3.12 -m venv data/external/ocr/.venv
data/external/ocr/.venv/bin/python -m pip install -r requirements-ocr.txt

git clone https://github.com/Megvii-BaseDetection/YOLOX.git data/external/YOLOX
git -C data/external/YOLOX checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
git clone https://github.com/PaddlePaddle/PaddleOCR.git data/external/PaddleOCR
git -C data/external/PaddleOCR checkout 40c56628fda416e1c8710eb19e4b260536902520
```

Cần chuẩn bị gói model thật theo [manifest và lưu ý giấy phép](docs/model_assets.md). Gói chưa được phát hành; không có link tải công khai ở thời điểm viết tài liệu. Sau khi nhận asset `container-vision-models-v1.tar.gz`, kiểm SHA-256 trước khi giải nén:

```bash
MODEL_BUNDLE=/duong/dan/container-vision-models-v1.tar.gz
printf '%s  %s\n' '15d57fdd222fa5d60ea1b313ec2dba75b523d2399110c181cc61629987bb9378' "$MODEL_BUNDLE" | sha256sum -c -
tar -xzf "$MODEL_BUNDLE"
.venv/bin/python scripts/verify_install.py
```

Chạy CLI trên video của bạn, tạo output trong thư mục bị Git ignore:

```bash
.venv/bin/python scripts/run_container_vision.py \
    --video /duong/dan/video.mp4 \
    --output data/analysis/my_run.mp4 \
    --frame-stride 1
```

Chạy giao diện và chọn **Upload MP4/WebM**:

```bash
.venv/bin/streamlit run container_vision/app.py \
    --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 512
```

Mở `http://127.0.0.1:8501`. Cấu hình inference mặc định là E1 + L8 + T1/V2/Linewise, ONNX Runtime FP32, 4 CPU threads; video dùng track-based OCR cache. Chạy `.venv/bin/python -m unittest discover -s tests`; trên clone không có dataset, hai bài kiểm frozen dataset sẽ báo `skipped`, còn test inference vẫn chạy. Xem [hướng dẫn demo](docs/demo.md).

## 10. Hạn chế

- Khả năng nhận dạng mã container nhiều dòng còn hạn chế.
- Detector có thể bỏ sót mã nhỏ, ở xa hoặc nhầm lẫn với logo.
- Layout Classification dựa trên các phương pháp xử lý ảnh truyền thống nên chưa xử lý tốt mọi bố cục.
- IoU Tracking có thể bị phân mảnh khi phương tiện di chuyển nhanh hoặc mất detection.
- Check digit hợp lệ không đảm bảo mã nhận dạng hoàn toàn chính xác.
- Tốc độ xử lý trên CPU chưa đáp ứng video 30 FPS.

## 11. Tài liệu tham khảo

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [ONNX Runtime](https://github.com/microsoft/onnxruntime)
- [OpenCV](https://github.com/opencv/opencv)
- [Streamlit](https://github.com/streamlit/streamlit)
