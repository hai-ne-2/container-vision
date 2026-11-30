**# M0.1 — Phân tích dự án tham khảo Open Container ID**



**\*\*Ngày kiểm tra:\*\*** 29/11/2026. **\*\*Nguồn:\*\*** [ORNL/open-container-id]\(https\://github.com/ORNL/open-container-id), clone tại \`/tmp/containervision-reference-open-container-id\` (ngoài source ContainerVision). **\*\*Commit cố định:\*\*** [\`a0db39b9e0dc1bee4a3691e4546e930ffc5e4032\`]\(https\://github.com/ORNL/open-container-id/tree/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032). Không tải dataset, model hay cài thư viện; không chạy huấn luyện hoặc ứng dụng. Đã đọc tài liệu, source, một số test và kiểm tra cú pháp tĩnh bằng thư viện chuẩn Python.



**## Kết luận cần biết trước**



Dự án tham khảo có **\*\*thiết kế hợp lý trên giấy\*\***: phát hiện vùng mã, OCR trên crop, kiểm tra ISO 6346, liên kết kết quả giữa các frame rồi phát sự kiện. Các phần có giá trị học hỏi nhất là phân tách pipeline, ý tưởng audit dữ liệu, chống rò rỉ giữa tập dữ liệu và biểu quyết nhiều frame. Tuy nhiên, **\*\*không thể coi repo này là một pipeline đã được chứng minh chạy với model thật\*\***. Nhiều khâu tạo dữ liệu, huấn luyện OCR, đánh giá, xuất ONNX và hậu xử lý detector vẫn là stub hoặc mock. Không có số liệu thực nghiệm hay benchmark CPU đáng tin cậy trong bản clone.



\`[Mã]\` dưới đây nghĩa là có logic trong source, không đồng nghĩa đã chạy với dữ liệu thật. \`[Test giả lập]\` nghĩa là có test dùng fixture/mock. \`[Kế hoạch]\` là mô tả trong tài liệu hoặc cấu hình nhưng chưa có đường chạy đầy đủ. \`[Thiếu bằng chứng]\` nghĩa là không tìm được dữ liệu/test đủ để xác nhận. Mọi nhận định về ưu nhược điểm là đánh giá kỹ thuật từ code, không phải kết quả đo.



**## Giấy phép và dữ liệu**



\- **\*\*Code:\*\*** README và \`pyproject.toml\` ghi **\*\*Apache-2.0\*\***, nhưng file \`LICENSE\` dài 12 byte chỉ chứa dòng **\*\*“MIT License”\*\***, không có điều khoản giấy phép đầy đủ. Do đó **\*\*chưa thể kết luận quyền tái sử dụng code/weights là Apache-2.0 hay MIT\*\*** từ repo này. ContainerVision chỉ tham khảo ý tưởng và viết code độc lập; cần làm rõ giấy phép trước mọi ý định lấy lại source hoặc phát hành dựa trên artifact của họ. Căn cứ: [\`LICENSE\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/LICENSE), [\`pyproject.toml\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/pyproject.toml), [\`README.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/README.md).

\- **\*\*Dataset:\*\*** Tài liệu nêu PranW Container Number Detection v7 và dasad Container number v1, đều được họ ghi là **\*\*CC BY 4.0\*\***. Trang [PranW v7 trên Roboflow]\(https\://universe.roboflow\.com/pranw/container-number-detection-wcunq/dataset/7) hiện hiển thị CC BY 4.0, 3.664 ảnh, resize stretch 640×640 và augmentation quay ±15°. Trang này ghi v7 tạo năm 2025, trong khi file attribution của repo ghi ngày truy cập năm 2024 cho v7; provenance này cần kiểm tra lại. Không truy cập/đối chiếu độc lập được trang [dasad v1]\(https\://universe.roboflow\.com/dasad/container-number-pmov4-tvflz/dataset/1); giấy phép dasad mới là **\*\*lời khai của repo\*\***, cần xác nhận ở nguồn gốc trước khi dùng. Không có archive dataset trong bản clone nên chưa xác nhận được nội dung, nhãn, chất lượng hay quyền đối với ảnh gốc. Căn cứ: [\`docs/data-prep.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/data-prep.md), [\`licenses/DATASET_ATTRIBUTION.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/licenses/DATASET_ATTRIBUTION.md).

\- **\*\*Model/weights:\*\*** Không thấy model đã huấn luyện hoặc model card điền số liệu thật. \`build_bundle\` tự ghi \`MODEL_LICENSE\` là Apache-2.0 và attribution rất sơ lược, không chứng minh giấy phép cho weights cụ thể. **\*\*Không nên tái phân phối weights theo các file placeholder này.\*\*** Căn cứ: [\`src/container_id/export/bundle.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/export/bundle.py), [\`MODEL_CARD_TEMPLATE.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/MODEL_CARD_TEMPLATE.md).



**## Phân tích từng nội dung**



**### 1. Kiến trúc tổng thể — [Mã một phần; Test giả lập]**



\- **\*\*Vấn đề/cách làm:\*\*** Phân luồng ảnh/video thành detector → crop và biến đổi hướng → recognizer → ISO validation → tracker/consensus → JSON/JSONL event. Có CLI và ý tưởng bundle model để chạy offline.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Mỗi khâu có đầu vào/đầu ra riêng, thuận tiện kiểm thử và thay thế. Hạn chế là tích hợp model thật chưa hoàn tất, pipeline trả \`elapsed_ms = 0\`, version hardcode; không có bằng chứng end-to-end thực tế.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\***, học hợp đồng dữ liệu giữa các khâu và cách biểu diễn frame không có detection; **\*\*không\*\*** lấy tình trạng “đã có class/CLI” làm mốc hoàn thành chức năng.

\- **\*\*Căn cứ:\*\*** [\`docs/architecture.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/architecture.md), [\`runtime/pipeline.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/pipeline.py), [\`tests/unit/test_pipeline.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/tests/unit/test_pipeline.py).



**### 2. Nguồn dữ liệu và giấy phép — [Tài liệu; xác nhận một phần]**



\- **\*\*Vấn đề/cách làm:\*\*** Dùng hai nguồn ảnh cộng đồng; ghi URL, phiên bản, giấy phép, attribution và hash của archive lúc đăng ký.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Provenance và hash giúp truy vết. Trang PranW xác nhận CC BY 4.0; dasad và quyền đối với từng ảnh chưa được xác minh độc lập; code license của repo mâu thuẫn như trên.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\***, lưu nguồn và điều kiện sử dụng cho từng dataset; chỉ chốt quyền sử dụng sau khi kiểm tra trang gốc và archive cụ thể.

\- **\*\*Căn cứ:\*\*** [\`data/registry.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/registry.py), [\`licenses/DATASET_ATTRIBUTION.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/licenses/DATASET_ATTRIBUTION.md), [PranW v7]\(https\://universe.roboflow\.com/pranw/container-number-detection-wcunq/dataset/7).



**### 3. Dataset Audit — [Mã từng công cụ; audit tổng thể là stub]**



\- **\*\*Vấn đề/cách làm:\*\*** Tài liệu đề xuất xem contact sheet để xác nhận class \`objects\` thực sự bao vùng mã, kiểm tra COCO, ảnh trùng/na ná, nhãn filename, check digit, nhiều box và xác nhận thủ công. Source có validator COCO, SHA-256/pHash, file acknowledgment và review store riêng.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Audit trước train ngăn nhãn sai và leakage; nhưng \`run_dataset_audit\` chỉ viết báo cáo “Not fully implemented”, \`generate_contact_sheets\` không tạo ảnh, acknowledgment chỉ lưu xác nhận chứ không chứng minh đã xem ảnh. Các công cụ rời chưa được nối thành audit thực.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\***, giữ checklist và bước duyệt trực quan; cần chứng minh mỗi mục audit tạo artifact thật trước khi tin kết quả.

\- **\*\*Căn cứ:\*\*** [\`docs/dataset-audit.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/dataset-audit.md), [\`data/audit.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/audit.py), [\`data/contact_sheets.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/contact_sheets.py), [\`data/coco.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/coco.py), [\`data/dedupe.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/dedupe.py).



**### 4. Tạo nhãn OCR — [Mã parser; dataset OCR là stub]**



\- **\*\*Vấn đề/cách làm:\*\*** Lấy mã từ \`name\`/\`original_name\`/\`file_name\` của COCO; bỏ hậu tố Roboflow, chuẩn hóa, tìm chuỗi 11 ký tự, kiểm tra check digit; đẩy nhãn mơ hồ/sai sang diện review. Có CSV manual override.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Tận dụng metadata tiết kiệm công gõ nhãn; tách trạng thái giúp tránh chấp nhận nhãn sai tự động. Hạn chế: filename có thể không khớp chữ nhìn thấy, nhất là ảnh có nhiều mã; \`build_ocr_dataset\` chỉ tạo \`labels.json\` rỗng và manifest rỗng, không tạo crop thực.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\***, dùng filename như **\*\*ứng viên\*\*** có provenance, sau đó duyệt ảnh/crop; không xem check digit hợp lệ là bằng chứng nhãn đúng.

\- **\*\*Căn cứ:\*\*** [\`data/filename_labels.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/filename_labels.py), [\`data/ocr_crops.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/ocr_crops.py), [\`data/review_store.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/review_store.py).



**### 5. Chia train/val/test — [Mã helper; chưa có dataset thực]**



\- **\*\*Vấn đề/cách làm:\*\*** Gộp mẫu liên quan theo hash trùng, nhóm pHash, source family và mã container; shuffle nhóm bằng seed 6346 rồi gán train/valid/test mục tiêu khoảng 80/10/10. OCR dự kiến kế thừa split của ảnh gốc.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Chia theo nhóm giảm leakage. Hạn chế: \`build_canonical_dataset\` chỉ sinh COCO và manifest rỗng, không gọi helper split; nhóm pHash dùng ID ngẫu nhiên ở bước khác; chưa chứng minh tỷ lệ, cân bằng nguồn, hoặc test set khóa cứng. Tài liệu nói nhóm theo video, nhưng code helper chỉ làm được nếu \`source_family_group\` đã được gán đúng.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\***, giữ cùng container/chuỗi ảnh/near-duplicate trong một split; cần kiểm tra manifest đầu ra và khóa test set bằng hash.

\- **\*\*Căn cứ:\*\*** [\`data/splitting.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/splitting.py), [\`data/canonical.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/canonical.py), [\`docs/evaluation.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/evaluation.md).



**### 6. Text Detection — [Adapter train; runtime thật chưa đủ]**



\- **\*\*Vấn đề/cách làm:\*\*** Tài liệu chọn RF-DETR Small để phát hiện một lớp \`container_number\`; cấu hình train và adapter gọi \`model.train\`. Runtime nạp ONNX và preprocess letterbox.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Định vị vùng chữ trước OCR giúp tránh nhận dạng toàn frame. Hạn chế: thiếu dataset canonical thật; adapter có thể ghi checkpoint \`mock_checkpoint\`; exporter ghi text giả vào \`.onnx\`; \`\_postprocess\` của detector ONNX thật trả danh sách rỗng. Không có bằng chứng RF-DETR Small chạy đúng hoặc đủ nhanh trên máy mục tiêu. Lý do giấy phép so với YOLO là lập luận của họ, chưa thay cho rà soát giấy phép checkpoint/dependency.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\*** về nhiệm vụ phát hiện vùng chữ; **\*\*chưa chọn\*\*** RF-DETR hay bất kỳ model nào cho ContainerVision ở M0.1.

\- **\*\*Căn cứ:\*\*** [\`docs/detector-training.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/detector-training.md), [\`training/detector_rfdetr.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/training/detector_rfdetr.py), [\`runtime/detector_onnx.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/detector_onnx.py), [\`export/detector.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/export/detector.py).



**### 7. Text Recognition — [Mã adapter/decoder; train và export là mock]**



\- **\*\*Vấn đề/cách làm:\*\*** Tài liệu đề xuất docTR CRNN với MobileNet V3 Small, bộ ký tự số và chữ hoa; OCR trên crop, thử các phép xoay/tăng tương phản, CTC greedy decode rồi chọn ứng viên.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Crop giữ độ phân giải chữ và phép xoay giúp trường hợp bố cục khác nhau. Hạn chế: \`train_ocr\` không có data loader/training loop, luôn ghi checkpoint giả; export ONNX cũng giả; chưa có thử nghiệm với text đứng/xếp dòng. Decoder/normalization chưa được xác nhận khớp ONNX thật.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\*** về tách recognizer, bộ ký tự và xử lý hướng; **\*\*chưa chọn\*\*** kiến trúc OCR cho ContainerVision.

\- **\*\*Căn cứ:\*\*** [\`docs/ocr-training.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/ocr-training.md), [\`training/ocr_doctr.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/training/ocr_doctr.py), [\`runtime/recognizer_onnx.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/recognizer_onnx.py), [\`runtime/orientation.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/orientation.py).



**### 8. ISO 6346 Validation — [Mã và unit test]**



\- **\*\*Vấn đề/cách làm:\*\*** Chuẩn hóa chuỗi, phân tách owner/category/serial/check digit, tính check digit bằng trọng số lũy thừa 2 và modulo 11; loại ứng viên sai check digit trước khi phát event.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Quy tắc xác định, rẻ trên CPU, giảm lỗi OCR. Hạn chế: \`parse_candidate\` chấp nhận bất kỳ chữ cái ở category (U/J/Z chỉ được cộng điểm); \`recognizer_onnx.py\` gắn \`structure_valid=True\` cho chuỗi 11 ký tự alnum, rộng hơn cấu trúc ISO đầy đủ. Check digit hợp lệ cũng không đảm bảo mã đã được đọc đúng.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\***, triển khai validator độc lập, test bằng mã chuẩn và phân biệt rõ cấu trúc, check digit, confidence.

\- **\*\*Căn cứ:\*\*** [\`iso6346/check_digit.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/iso6346/check_digit.py), [\`iso6346/candidates.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/iso6346/candidates.py), [\`tests/unit/test_check_digit.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/tests/unit/test_check_digit.py).



**### 9. Tracking và Temporal Consensus — [Mã và unit test]**



\- **\*\*Vấn đề/cách làm:\*\*** Tracker ghép box theo IoU giữa frame; consensus cộng trọng số theo detector confidence, OCR confidence, crop quality và phép biến đổi, mặc định yêu cầu cùng mã hợp lệ ≥3 lần trong cửa sổ 7 quan sát; chặn event trùng theo camera/mã trong 30 giây.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Nhiều frame giảm quyết định dựa trên ảnh mờ. Hạn chế: ghép IoU đơn giản dễ đổi ID khi che khuất/chuyển động mạnh; \`ocr_candidates\` được append có điều kiện nhưng trọng số tra bằng index trong các danh sách metadata khác, có thể lệch; bộ nhớ lịch sử track tăng theo thời lượng track. Các ngưỡng chưa được hiệu chỉnh với video thật.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\***, ưu tiên event theo track và nhiều frame; cần đánh giá false positive/duplicate ở mức sự kiện trước khi chốt ngưỡng.

\- **\*\*Căn cứ:\*\*** [\`runtime/tracking.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/tracking.py), [\`runtime/consensus.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/consensus.py), [\`tests/unit/test_consensus.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/tests/unit/test_consensus.py).



**### 10. Video và RTSP — [Video có test giả lập; RTSP lỗi cú pháp]**



\- **\*\*Vấn đề/cách làm:\*\*** Video file đọc bằng OpenCV, lấy mẫu theo FPS, dùng thời gian video giả lập từ \`frame_idx/fps\`, rồi ghi JSONL. RTSP dự kiến dùng PyAV producer/consumer, queue tối đa 3 frame bỏ frame cũ và reconnect backoff.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Video file hợp mục tiêu mô phỏng camera; queue hữu hạn giữ độ trễ thấp. Nhưng test video chỉ dùng frame đen và hai \`.onnx\` giả. \`streams/rtsp.py\` có \`except\` sai cú pháp ở dòng 129; kiểm tra AST thấy file này không parse được, trong khi CLI import trực tiếp module nên entrypoint cũng bị ảnh hưởng. Không thấy test stream RTSP thật; config \`configs/runtime/rtsp.example.yaml\` mà docs gọi tới không có. Tài liệu nói webcam index nhưng code dùng \`av.open\` với chuỗi env, chưa chứng minh hỗ trợ webcam.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\***, dùng video sẵn làm nguồn frame và đo timestamp theo video; xem RTSP như hướng phát triển sau khi có pipeline chạy được.

\- **\*\*Căn cứ:\*\*** [\`streams/video.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/streams/video.py), [\`streams/rtsp.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/streams/rtsp.py), [\`streams/queue.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/streams/queue.py), [\`tests/unit/test_video.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/tests/unit/test_video.py), [\`docs/rtsp-deployment.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/rtsp-deployment.md).



**### 11. Evaluation Metrics — [Kế hoạch và số liệu mock]**



\- **\*\*Vấn đề/cách làm:\*\*** Tài liệu đề xuất detector mAP\@50, mAP\@50–95, precision/recall; OCR exact match, CER; và đánh giá end-to-end/event trên field test, tách theo nguồn, hướng, chất lượng.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Đo từng khâu giúp biết lỗi nằm đâu; event-level phản ánh mục tiêu video. Nhưng \`evaluate_detector\` và \`evaluate_ocr\` **\*\*luôn tạo số liệu giả\*\***, kể cả nhánh có dataset/model; CLI không có \`evaluate end-to-end\` dù docs mô tả. Các giá trị như mAP 0.98 hay OCR exact match 0.91 trong source **\*\*không phải kết quả thực nghiệm\*\***.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\*** về danh mục metric và phân tầng lỗi; mọi bảng số cần kèm tập test, model hash và lệnh tái lập.

\- **\*\*Căn cứ:\*\*** [\`docs/evaluation.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/evaluation.md), [\`evaluation/detector.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/evaluation/detector.py), [\`evaluation/ocr.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/evaluation/ocr.py), [\`cli.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/cli.py).



**### 12. Tối ưu inference — [Mã một phần; chưa benchmark]**



\- **\*\*Vấn đề/cách làm:\*\*** Họ dự kiến ONNX Runtime, letterbox, giới hạn 20 detection/frame, chọn FPS, queue bỏ frame cũ, và quality score cho crop. Đây là cách giới hạn tải khi video chạy lâu.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Có thể giảm khối lượng OCR và tránh backlog. Nhưng runtime ONNX hiện cố định \`CPUExecutionProvider\`, không tự chọn provider như tài liệu; pipeline vẫn OCR mọi transform của mọi detection, chưa có batch/đo latency thực; detector postprocess thật chưa có. \`verify_bundle\` có thể bỏ kiểm tra ONNX nếu thiếu thư viện hoặc là mock. Chưa có benchmark FPS, RAM, độ trễ, điện năng hay độ chính xác sau tối ưu.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\*** về giới hạn tải và đo trade-off; chưa sao chép cấu hình/ngưỡng vì chưa có đo trên laptop mục tiêu.

\- **\*\*Căn cứ:\*\*** [\`runtime/pipeline.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/pipeline.py), [\`runtime/detector_onnx.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/detector_onnx.py), [\`runtime/recognizer_onnx.py\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/runtime/recognizer_onnx.py), [\`docs/offline-deployment.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/offline-deployment.md).



**### 13. Cấu trúc source code — [Mã]**



\- **\*\*Vấn đề/cách làm:\*\*** \`src/container_id/\` chia \`data\`, \`training\`, \`evaluation\`, \`export\`, \`iso6346\`, \`runtime\`, \`streams\`, \`service\`, \`config\`; có \`tests\`, \`docs\`, \`configs/train\` và CLI chung.

\- **\*\*Vì sao hợp lý; ưu/hạn:\*\*** Phân theo trách nhiệm giúp tìm code và thay từng khâu. Hạn chế là nhiều thư mục/lệnh hiện là scaffold; \`IMPLEMENTATION_STATUS.md\` đánh dấu hoàn thành nhiều phần mà source vẫn mock/stub. README tham chiếu \`configs/data/\*\` và \`configs/runtime/\*\` chưa có trong commit.

\- **\*\*Học hỏi:\*\*** **\*\*Có\*\*** về ranh giới module khi dự án phát triển; với ContainerVision ở M0.1 chỉ cần báo cáo này, chưa tạo cấu trúc ứng dụng.

\- **\*\*Căn cứ:\*\*** [\`src/container_id\`]\(https\://github.com/ORNL/open-container-id/tree/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id), [\`IMPLEMENTATION_STATUS.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/IMPLEMENTATION_STATUS.md), [\`README.md\`]\(https\://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/README.md).



**## Trạng thái bằng chứng và kiểm thử**



\| Mức | Đã xác nhận ở commit này | Giới hạn kết luận |

\|---|---|---|

\| Có mã nguồn | Parser/check digit ISO, COCO validator, registry/hash, pHash, split helper, IoU tracker, consensus, queue, khung video/RTSP | Không suy ra pipeline dữ liệu/model thật đã chạy |

\| Có test trong repo | Unit test cho các helper và pipeline/video **\*\*với model giả\*\***; CI khai báo \`pytest\`, \`ruff\`, \`mypy\` | Chưa chạy test vì yêu cầu không cài thư viện AI; không có log CI hoặc field test được xác minh trong lần phân tích này |

\| Đã tự kiểm tra tại M0.1 | Clone, commit, nội dung license; \`ast.parse\` 54 file \`src/\*\*/\*.py\`: 53 parse được, \`streams/rtsp.py\` lỗi cú pháp dòng 129 | Đây là kiểm tra tĩnh, không phải chứng minh runtime/accuracy |

\| Mới là kế hoạch hoặc stub | Audit tổng thể, contact sheet, canonical/OCR dataset thực, OCR training, ONNX export thật, detector postprocess, đánh giá thật, end-to-end metric/field test | Không dùng kết quả mock làm metric; không kết luận tốc độ/độ chính xác |

\| Chưa đủ bằng chứng | Giấy phép dasad trực tiếp; quyền đối với weights/checkpoint; chất lượng nhãn thực; RTSP thực; offline end-to-end; CPU benchmark | Cần kiểm chứng riêng ở các mốc sau |



**## Rủi ro khi áp dụng cho ContainerVision trên Intel i5-1135G7, RAM 16 GB, không GPU rời**



1\. **\*\*Tải CPU và RAM:\*\*** detector + nhiều crop OCR + biến đổi ảnh + decode video có thể không theo kịp FPS nguồn; không có benchmark để định lượng. Cần đo FPS xử lý, latency từ frame đến event, đỉnh RAM, CPU và nhiệt/throttling trên chính laptop trước khi đặt mục tiêu real-time. Chọn FPS và kích thước frame là quyết định dựa trên số đo, chưa chốt ở M0.1.

2\. **\*\*Huấn luyện:\*\*** repo tập trung vào Apple MPS và cấu hình model chưa được xác thực trên CPU; huấn luyện CPU có nguy cơ tốn thời gian/RAM. Không suy ra khả năng train từ việc có lệnh CLI hay checkpoint mock.

3\. **\*\*Chất lượng ảnh video:\*\*** mã nhỏ, mờ chuyển động, chói, che khuất, chữ đứng/xếp dòng và stretch 640×640 có thể làm mất chi tiết. Cần field test từ video đúng bối cảnh sử dụng; chỉ số từ dataset công cộng không thay thế được.

4\. **\*\*Rò rỉ dữ liệu:\*\*** frame cùng video/container hoặc ảnh augmentation lọt cả train và test sẽ làm metric lạc quan. Ý tưởng group split đáng học nhưng implementation hiện chưa tạo dataset thật.

5\. **\*\*Độ tin cậy event:\*\*** ISO check digit và 3 frame có thể vẫn chấp nhận cùng một lỗi OCR lặp lại; tracker IoU có thể gộp/tách track sai. Cần đánh giá precision/recall ở mức event, thời gian phát hiện và duplicate rate.

6\. **\*\*Offline và giấy phép:\*\*** bundle mẫu có thể chứa ONNX giả, thông tin giấy phép placeholder và kiểm tra chưa chặt; license code mâu thuẫn. Trước phát hành portfolio cần provenance rõ cho dữ liệu, code, checkpoint, weights và xác minh chạy offline bằng artifact thật.



**## Phạm vi kết thúc M0.1**



Đã hoàn thành phân tích tham khảo tại commit cố định và chỉ tạo báo cáo này trong ContainerVision. **\*\*Chưa chọn model, tải dữ liệu, cài thư viện AI, huấn luyện hay xây application.\*\*** Quyết định triển khai tiếp theo phải dựa trên audit dataset thật và benchmark CPU ở mốc sau.
