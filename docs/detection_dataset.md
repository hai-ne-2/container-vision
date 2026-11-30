# M1 — Detection Dataset v1.0 (đã khóa)

**Ghi chú sau sự cố mất dữ liệu:** dataset v1.0 đã được tái tạo và đối chiếu hash/fingerprint với bản đã khóa. Các ảnh audit, `review_index.csv`, `pair_index.csv` và hai dataset trung gian được nhắc trong báo cáo này hiện không còn trong thư mục dự án; các liên kết tới chúng là tham chiếu lịch sử. Không giả lập hoặc tái tạo chúng khi chưa có nhu cầu riêng. File quyết định duyệt và dataset v1.0 cuối đã được kiểm chứng.

**Ngày khóa: 30/11/2026.** Dữ liệu cuối: [`data/processed/detection_v1_0/`](../data/processed/detection_v1_0/). Chưa huấn luyện model. Hai ZIP gốc, [dataset chuẩn bị ban đầu](../data/processed/detection/) và [bản ứng viên cũ](../data/processed/detection_v1_0_candidate/) không bị ghi đè. Việc nhóm ảnh liên quan trước khi chia tập tham khảo [ORNL/open-container-id `splitting.py`](https://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/src/container_id/data/splitting.py); script và quyết định xử lý được viết riêng.

## Nguồn, nhãn và quyết định duyệt

| ZIP gốc | SHA-256 đã kiểm tra | Nguồn/license do archive khai báo | Ảnh đầu vào |
|---|---|---|---:|
| `data/raw/pranw-v7-coco.zip` | `fd088da838ab09e21cdb700c01b47d2bd906847f35cce3687d4c374d99053c8d` | [PranW v7](https://universe.roboflow.com/pranw/container-number-detection-wcunq/dataset/7), CC BY 4.0 | 3.664 |
| `data/raw/dasad-v1-coco.zip` | `533d08024c584421ba7d24b3446f6b3b2930c84264f048e6c011bd751cabec6e` | [Dasad v1](https://universe.roboflow.com/dasad/container-number-pmov4-tvflz/dataset/1), CC BY 4.0 theo README/COCO trong ZIP; trang đúng phiên bản chưa xác minh độc lập | 3.407 |

PranW category `objects` và Dasad category `container_number` được đưa về **một class `container_number`**. Category ISO size/type của Dasad không được xuất. Ảnh đầu ra giữ nguyên byte và độ phân giải; box giữ tọa độ gốc của annotation được chấp nhận. Không tạo box mới khi thiếu bằng chứng.

Đã xem 361 ảnh cần review trên ảnh gốc, bbox và crop; quyết định từng ảnh cùng lý do, SHA-256 ảnh và annotation ID nằm trong [`scripts/detection_decisions.json`](../scripts/detection_decisions.json). [Chỉ mục ảnh](../data/audit/m1_detection/review_index.csv) dẫn tới 31 sheet `review_XX.jpg`; [chỉ mục cặp](../data/audit/m1_detection/pair_index.csv) dẫn tới 18 sheet `pair_XX.jpg`. 25 cặp phát sinh trong lần chia lại có 5 sheet `new_pairs_XX.jpg`. Ảnh audit chỉ lưu cục bộ trong `data/audit/m1_detection/`, đã bị Git bỏ qua.

| Quyết định trên 361 ảnh | Số ảnh | Được xuất | Ghi chú |
|---|---:|---:|---|
| KEEP | 197 | 190 | 7 ảnh bị loại do trùng byte/biến thể trong nhóm holdout |
| FIX | 40 | 38 | 2 ảnh bị loại do quy tắc split; chỉ bỏ annotation sai, không tự vẽ box |
| DROP | 117 | 0 | 104 ảnh không có box xác thực; 13 ảnh có nhãn không đầy đủ/không đủ căn cứ |
| NEGATIVE | 7 | 7 | Chỉ ảnh render container trống đã xem rõ không có mã; 0 box |

**13 quyết định cuối:** `DROP` #152, #160, #170, #269, #311, #342, #343; `KEEP` #171; `FIX` #177, #252, #256, #326, #327. #160 được xem ở kích thước gốc 416×416: ký tự/check digit ở mép trên bị cắt, nên `DROP`. #171 được xem ở kích thước gốc 3840×2160: chữ đầu và check digit cuối của mã dọc đều nằm trong ảnh và annotation **2742**, nên `KEEP`. #177 giữ annotation **4799** cho mã dọc trên container phía xa, bỏ **4797** bị cắt ở mép dưới; ảnh vẫn không được xuất vì là biến thể cùng nhóm holdout. #252 giữ **740**; #256 giữ **2542**; #326 giữ **286**; #327 giữ **66**. #326/#327 cùng nhóm nguồn **54**; #342/#343 cùng nhóm nguồn **185** và đều bị loại.

**Chính sách mã không đầy đủ:** nếu mã bị mép ảnh cắt và không còn một box mã đầy đủ nào đáng tin cậy, loại cả ảnh. Nếu ảnh có một mã khác đầy đủ, có thể giữ ảnh với box đầy đủ và bỏ box bị cắt. Bốn ảnh như vậy được xuất vào **train** (#252, #256, #326, #327); không ảnh nào trong nhóm này vào validation/test. Hạn chế: phần mã bị cắt vẫn hiện trong ảnh nhưng không có nhãn, có thể bị mô hình xem như background khi huấn luyện. COCO trung gian không chứa vùng `ignore`; khi đánh giá/huấn luyện sau này cần nhớ giới hạn này. `DROP` ảnh thiếu box không đồng nghĩa ảnh âm tính.

## Chia nhóm và kiểm tra gần trùng

Script tạo **5.220 nhóm** từ 7.071 ảnh bằng tên nguồn chuẩn hóa, hash ảnh trùng byte, cặp perceptual rất gần, alias đã xác nhận, cùng phút video Dasad và mã *ứng viên* trong filename Dasad. Mã filename chỉ dùng làm khóa nhóm, **không phải nhãn OCR**. Hậu tố `-Copy` được dùng để ưu tiên ảnh đại diện cho validation/test; nó không chứng minh mọi ảnh khác đều chưa augmentation. Tập đánh giá lấy một ảnh đại diện/nhóm; train có thể giữ nhiều biến thể không trùng byte trong cùng nhóm. Seed là **6346**.

Đã xem **213 cặp** gần trùng qua split của bản đầu (gồm 24 cặp từng xem ở M0.3), rồi xem thêm **25 cặp** xuất hiện sau khi chia lại. Bản cuối có **225 cặp** qua split theo bộ sàng lọc perceptual rộng; tất cả có quyết định trực quan `background_only`: mã hoặc dấu hiệu container khác nhau dù bối cảnh camera tương tự. So với bản ứng viên ngay trước khi khóa, **0 cặp mới** phát sinh; không xóa ảnh chỉ vì hash gần nhau. Danh sách đầy đủ và kết luận nằm trong [`near_candidates.csv`](../data/processed/detection_v1_0/near_candidates.csv). Kiểm tra nhóm đã nối không cho thấy leakage qua split; sàng lọc perceptual vẫn có thể bỏ sót biến thể phức tạp, nên không thể chứng minh tuyệt đối mọi cặp ảnh nguồn liên quan đã được phát hiện.

OCR về sau **phải kế thừa `source_group` và split từ manifest**, tránh chia ngẫu nhiên các crop có cùng ảnh nguồn/container. Ảnh bị loại không được tự đưa lại vào OCR train hoặc tập đánh giá nếu chưa đối chiếu nhóm.

## Dataset cuối và kiểm tra toàn vẹn

| Split | Ảnh | Bbox `container_number` | PranW | Dasad | Tỷ lệ ảnh xuất |
|---|---:|---:|---:|---:|---:|
| Train | 5.410 | 6.038 | 3.003 | 2.407 | 79,56% |
| Validation | 695 | 755 | 297 | 398 | 10,22% |
| Test | 695 | 759 | 297 | 398 | 10,22% |
| **Tổng** | **6.800** | **7.552** | **3.597** | **3.203** | **100%** |

Từ 7.071 ảnh đầu vào: **6.800 xuất**, **271 loại**, **0 chờ review**. 271 ảnh loại gồm 117 `DROP` do duyệt, 56 trùng byte và 98 biến thể cùng nhóm holdout. Trong đầu ra có 38 ảnh `FIX` (train 32, validation 3, test 3) và 7 ảnh âm tính (train 3, validation 3, test 1).

[`manifest.csv`](../data/processed/detection_v1_0/manifest.csv) ghi cho **mọi ảnh gốc**: archive/split/file/ID, hash ảnh, annotation ID gốc và ID được giữ, nhóm, quyết định, lý do và file xuất. Mỗi split có ảnh và `_annotations.coco.json`; [`summary.json`](../data/processed/detection_v1_0/summary.json) ghi seed, số liệu, hash và trạng thái `frozen_v1.0`. [`review.csv`](../data/processed/detection_v1_0/review.csv) rỗng. [Preview train](../data/processed/detection_v1_0/bbox_preview_train.jpg) · [validation](../data/processed/detection_v1_0/bbox_preview_valid.jpg) · [test](../data/processed/detection_v1_0/bbox_preview_test.jpg).

Đã kiểm độc lập toàn bộ **6.800 ảnh xuất**: mở được, kích thước và SHA-256 khớp manifest; **0 ảnh trùng byte**, **0 nhóm nguồn trải qua nhiều split**. Mọi annotation là class 1, bbox nằm trong ảnh và `area = w×h`. 225/225 cặp gần trùng qua split đã có kết luận trực quan; không cặp nào được đánh dấu cùng ảnh nguồn/container. Hash ZIP, script, quyết định, manifest và ba COCO JSON khớp `summary.json`. Đây là kiểm tra toàn vẹn và leakage theo những quan hệ đã phát hiện, không phải xác nhận thủ công mọi nhãn ngoài 361 ảnh đã review.

**Dấu định danh phiên bản:** `dataset_fingerprint_sha256 = 18cbcc99e5ca466f512cf1233569f0f19ca5f2975f33e69d8da96299d0f58d55`. Fingerprint là SHA-256 của JSON chuẩn hóa gồm version `detection_v1.0`, seed, hash hai ZIP, [script](../scripts/prepare_detection.py), [file quyết định](../scripts/detection_decisions.json), manifest, near-candidates và ba COCO JSON. Hash riêng của manifest: `cd5f052ed3576effd7e6157467eb11cb83c91c344eb378f1da93943882d91937`; file quyết định: `8da650d7f0d7ac3913d3931f5fd3fb16061670f8d8968eb5eecbc8661c45cee9`.

## Tái lập

Cần Python 3 và Pillow; không dùng thư viện AI. Script từ chối ghi đè thư mục không rỗng. Để tạo bản kiểm tra ở **đường dẫn mới**:

```bash
python3 scripts/prepare_detection.py --output data/processed/detection_v1_0_recheck --freeze
```

Đối chiếu fingerprint và `summary.json` với bản đã khóa. Dữ liệu dẫn xuất/ảnh audit nằm trong `data/` và bị `.gitignore` bỏ qua. Không chia hoặc sửa lại bản v1.0 đã khóa khi bước huấn luyện bắt đầu; mọi thay đổi phải tạo phiên bản mới.

## Tối đa hai detector nhẹ để cân nhắc sau M1

Đây là **ứng viên**, chưa chọn hoặc benchmark trên Intel i5-1135G7/16 GB RAM. Thông số bên dưới do repository dự án công bố cho cấu hình thử nghiệm của họ, không phải kết quả ContainerVision.

| Ứng viên | Điểm phù hợp / giới hạn | Giấy phép code |
|---|---|---|
| [YOLOX-Nano](https://github.com/Megvii-BaseDetection/YOLOX) | 0,91M tham số, 1,08 GFLOPs ở 416; có đường xuất ONNX/OpenVINO. Nhỏ, nhưng box chữ rất hẹp hoặc dài trong ảnh 640×640 và ảnh Dasad độ phân giải khác nhau có thể giảm chất lượng sau bước resize lúc huấn luyện/inference; cần đo thật trên CPU và tập test này. | [Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) cho repository code. |
| [NanoDet-Plus-m](https://github.com/RangiLyu/nanodet) | 1,17M tham số; 0,9G ở 320 hoặc 1,52G ở 416, có OpenVINO/ncnn và hỗ trợ COCO. Dự án báo 5,25/8,32 ms trên **i7-8700** với OpenVINO; không ngoại suy sang i5-1135G7. Đầu vào nhỏ cần kiểm kỹ recall mã rất nhỏ. | [Apache-2.0](https://github.com/RangiLyu/nanodet/blob/main/LICENSE) cho repository code. |

Giấy phép code không tự chứng minh giấy phép của mọi checkpoint/phụ thuộc. Khi đến bước chọn model, cần kiểm điều khoản artifact cụ thể và đo recall, mAP và độ trễ trên laptop mục tiêu. **Điểm dừng M1:** Detection Dataset v1.0 đã khóa; chưa tạo OCR dataset, chưa huấn luyện hoặc dựng pipeline.
