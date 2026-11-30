# ContainerVision

Mục tiêu: nhận diện mã container gần thời gian thực từ video; bản demo nhận video upload và phát lại như luồng camera trực tiếp. Huấn luyện trên GPU Colab/Kaggle, triển khai inference offline trên CPU laptop.

## Trạng thái và lộ trình

- **M0:** phân tích tham khảo, khảo sát nguồn và audit PranW v7/Dasad v1. Báo cáo nằm trong `docs/`; ảnh audit cũ bị mất, xem ghi chú trong tài liệu.
- **M1:** dữ liệu Text Detection đã làm sạch. `data/processed/detection_v1_0/` đã **frozen**; không sửa ZIP, quyết định duyệt, thuật toán, split hoặc kết quả. Huấn luyện detector chỉ khi được giao.
- **M2 dự kiến:** tạo nhãn/crop OCR được xác minh và huấn luyện recognizer; kế thừa `source_group` và split của M1.
- **M3 dự kiến:** kiểm tra ISO 6346, tracking và temporal consensus.
- **M4 dự kiến:** pipeline video và demo video upload mô phỏng camera.
- **M5 dự kiến:** đánh giá end-to-end, đo hiệu năng CPU và hoàn thiện bản demo offline.

M2–M5 là hướng triển khai từ mục tiêu dự án, chưa có đặc tả kỹ thuật được khóa. Chỉ thực hiện phần việc thuộc milestone được giao.

## Tổ chức source

- `scripts/`: chuẩn bị dữ liệu, huấn luyện, đánh giá; giữ `detection_decisions.json` trong Git để tái lập M1.
- `data/`: ZIP gốc và dữ liệu dẫn xuất; không đưa lên Git. `docs/`: quyết định, provenance và báo cáo.
- Khi thật sự cần, dùng `container_vision/` cho code sản phẩm, `models/` cho weights và `tests/` cho kiểm thử. Không tạo abstraction, thư mục hoặc file chưa cần thiết.

Không tự ý chuyển milestone, đổi phương pháp thực nghiệm hoặc huấn luyện model ngoài phạm vi được giao.
