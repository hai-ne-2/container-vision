# M0.3 — Dataset Audit trên dữ liệu thật

**Ghi chú sau sự cố mất dữ liệu:** các ảnh, sheet, chỉ mục và metrics trong `data/audit/` được báo cáo này dẫn tới hiện không còn. Số liệu dưới đây là hồ sơ lịch sử; không coi các artifact audit là đã được khôi phục và không giả lập chúng. Hai ZIP gốc và Detection Dataset v1.0 cuối đã được kiểm chứng riêng.

**Ngày audit:** 29/11/2026. **Cập nhật cùng ngày khi có Dasad v1. Trạng thái:** audit tự động hai archive hoàn thành; **chờ người dùng duyệt ảnh mẫu, chưa kết luận PASS**.

Đã đọc [M0.1](reference_project_analysis.md), [M0.2](dataset_source_investigation.md) và dùng checklist nguồn gốc, COCO, ảnh trùng, filename, crop và duyệt trực quan của [ORNL/open-container-id — dataset audit](https://github.com/ORNL/open-container-id/blob/a0db39b9e0dc1bee4a3691e4546e930ffc5e4032/docs/dataset-audit.md). Các số dưới đây được tính trực tiếp từ ZIP trong `data/raw/`, không lấy từ số công bố của ORNL. Kết quả và ảnh audit PranW được **giữ nguyên**, chỉ đọc lại PranW để tính fingerprint cần thiết cho so sánh hai archive. Script audit của ORNL chưa tạo contact sheet thực theo [M0.1](reference_project_analysis.md); ảnh trong báo cáo này được tạo từ dữ liệu thật của ContainerVision.

## Phạm vi, nguồn và khả năng tái kiểm tra

Có **hai archive**: `data/raw/pranw-v7-coco.zip` và `data/raw/dasad-v1-coco.zip`. Cả hai được đọc trực tiếp, không sửa hoặc giải nén đè dữ liệu gốc. Phần PranW dưới đây là kết quả đã có; phần Dasad và so sánh hai archive được bổ sung ở cuối.

Provenance trong ZIP và số liệu trùng trang nguồn ủng hộ nhận diện đây là bản xuất PranW v7; chưa có nhật ký tải hoặc chữ ký số từ nhà phát hành để chứng minh chuỗi chuyển giao của **chính file ZIP này**. SHA-256 dưới đây là mốc nhận diện archive hiện có, không phải hash do PranW công bố.

| Thuộc tính PranW v7 | Kết quả và căn cứ |
|---|---|
| Nguồn | [PranW — Container Number Detection v7](https://universe.roboflow.com/pranw/container-number-detection-wcunq/dataset/7). ZIP có `README.dataset.txt` dẫn tới project PranW. Đây là provenance của bản xuất; quyền đối với từng ảnh gốc chưa xác minh độc lập. |
| Phiên bản, export | `README.roboflow.txt` ghi **v7**, xuất **COCO JSON** ngày **14/05/2025 14:23 GMT**, auto-orient, stretch về **640×640**, tạo **2 biến thể train/ảnh nguồn** bằng xoay trong khoảng **−15° đến +15°**. `info` trong ba COCO JSON cũng ghi version 7. |
| License được công bố | `README.dataset.txt` và `licenses` trong COCO ghi **CC BY 4.0**, trùng [trang PranW v7](https://universe.roboflow.com/pranw/container-number-detection-wcunq/dataset/7). Cần giữ ghi công, link license và ghi thay đổi nếu sử dụng/phát hành; chưa có bằng chứng về quyền của từng ảnh, người/công ty xuất hiện trong ảnh. |
| Kích thước ZIP | **211.688.372 byte**. |
| SHA-256 ZIP | `fd088da838ab09e21cdb700c01b47d2bd906847f35cce3687d4c374d99053c8d` |
| Tính toàn vẹn | Kiểm tra CRC mọi thành viên ZIP: **0 lỗi**. Đọc và giải mã **3.664/3.664 ảnh** bằng Pillow 10.2.0, không cần cài dependency. |

Số liệu chi tiết máy đọc được lưu cục bộ tại [metrics.json](../data/audit/pranw-v7/metrics.json); danh sách 50 ảnh mẫu ở [sample_index.csv](../data/audit/pranw-v7/sample_index.csv). Thư mục `data/` được loại khỏi Git bằng `.gitignore`; các ảnh và archive chỉ dùng để review tại máy này.

## 1. Dataset overview và chất lượng annotation

| Split | Ảnh thực giải mã | Bounding box | 0 box | 1 box | 2 box | Độ phân giải |
|---|---:|---:|---:|---:|---:|---|
| train | 3.070 | 3.686 | 2 | 2.450 | 618 | 640×640: 3.070 |
| valid | 231 | 278 | 0 | 184 | 47 | 640×640: 231 |
| test | 363 | 435 | 0 | 291 | 72 | 640×640: 363 |
| **Tổng** | **3.664** | **4.399** | **2** | **2.925** | **737** | **640×640: 3.664** |

Số ảnh, file ảnh trong ZIP và bản ghi `images` của COCO khớp ở từng split. Không thấy ảnh hỏng, file ảnh không được COCO tham chiếu, ảnh được tham chiếu nhưng thiếu file, ID ảnh/annotation hoặc tên file trùng **trong cùng split**, annotation mồ côi, bbox thiếu/không hữu hạn/không dương/vượt biên ảnh, sai lệch `area` so với `w×h` trên 1 px², hay sai kích thước so với COCO. **Hai ảnh train không có annotation dù nhìn thấy mã container**; chúng là hai biến thể của cùng tên nguồn `1-124353001-OCR-LB-C02.jpg`. Xem [ảnh 0 box](../data/audit/pranw-v7/zero_bbox_train_sheet.jpg). Không nên coi chúng là ảnh âm tính khi huấn luyện Detection nếu chưa xử lý.

COCO khai báo **hai category cùng tên `objects`**, ID 0 và ID 1. **Toàn bộ 4.399 box dùng ID 1; ID 0 không được dùng.** Đây là bất thường về schema/class mapping cần xử lý ở bản dữ liệu dẫn xuất, không sửa ZIP gốc. Class `objects` vẫn chưa diễn đạt rõ ngữ nghĩa; kiểm tra ảnh mẫu bên dưới cho thấy nó thường bao vùng mã container.

Kích thước bbox tính trên 4.399 annotation, đơn vị pixel của ảnh 640×640:

| Đại lượng | Min | P10 | Trung vị | P90 | Max |
|---|---:|---:|---:|---:|---:|
| Rộng | 8 | 22,5 | 131 | 187 | 378 |
| Cao | 10 | 33 | 92 | 435 | 601 |
| Diện tích (px²) | 1.592 | 4.807,6 | 10.208 | 31.347,6 | 101.384 |
| Tỷ lệ rộng/cao | 0,025 | 0,057 | 1,34 | 4,991 | 18,5 |

Có **1.934/4.399 box** tỷ lệ rộng/cao dưới 0,85 và **1.517/4.399 box** trên 3. Đây chỉ là dấu hiệu hình học của bố cục cao/hẹp và rộng/ngang, **không phải** nhãn hướng chữ đã được xác minh. Box rất hẹp hoặc nhỏ có nguy cơ thiếu pixel để đọc OCR, nhất là sau stretch và biến thể xoay.

## 2. Detection audit và trùng lặp

Đã tạo **50 ảnh có vẽ bbox** và **66 crop**: chọn có seed cố định 20 train, 10 valid, 10 test ngẫu nhiên; thêm 2 ảnh nhiều box, 2 box cao/hẹp, 2 ảnh có chỉ số biên thấp, 2 box nhỏ và 2 ảnh thuộc cặp hash gần trùng giữa split. Vì có các nhóm chọn theo rủi ro, mẫu này **không dùng để ước lượng tỷ lệ lỗi thống kê của toàn tập**.

| Ảnh review | Liên kết |
|---|---|
| 50 ảnh bbox, mỗi sheet 10 ảnh | [sheet 1](../data/audit/pranw-v7/bbox_sheet_01.jpg) · [sheet 2](../data/audit/pranw-v7/bbox_sheet_02.jpg) · [sheet 3](../data/audit/pranw-v7/bbox_sheet_03.jpg) · [sheet 4](../data/audit/pranw-v7/bbox_sheet_04.jpg) · [sheet 5](../data/audit/pranw-v7/bbox_sheet_05.jpg) |
| 66 crop, mỗi sheet tối đa 10 crop | [sheet 1](../data/audit/pranw-v7/crop_sheet_01.jpg) · [sheet 2](../data/audit/pranw-v7/crop_sheet_02.jpg) · [sheet 3](../data/audit/pranw-v7/crop_sheet_03.jpg) · [sheet 4](../data/audit/pranw-v7/crop_sheet_04.jpg) · [sheet 5](../data/audit/pranw-v7/crop_sheet_05.jpg) · [sheet 6](../data/audit/pranw-v7/crop_sheet_06.jpg) · [sheet 7](../data/audit/pranw-v7/crop_sheet_07.jpg) |
| Hai ảnh có 0 bbox | [zero_bbox_train_sheet.jpg](../data/audit/pranw-v7/zero_bbox_train_sheet.jpg) |

**Quan sát trực quan của audit:** Trong 50 ảnh mẫu, các khung được vẽ nhìn chung bám vào vùng ký tự ID container, gồm mã đứng, ngang và nhiều dòng; chưa thấy box hiển nhiên chỉ bao toàn container hay biển cảnh báo. Một số box/crop chứa mã quá nhỏ, nghiêng, bị cắt sát ký tự hoặc mờ/chói nên khó dùng làm OCR. Hai ảnh 0 box nêu trên là lỗi bỏ sót rõ ràng. Đánh giá box “đủ chặt, đủ đầy đủ để train” vẫn cần người dùng xem ảnh gốc từng mẫu, nhất là bbox 003/004/031/041/044 và hai ảnh 0 box; **chưa công nhận PASS**.

**Trùng lặp:** SHA-256 trên *byte ảnh giải mã từ từng file ZIP* cho **56 nhóm ảnh trùng hoàn toàn**, tương ứng 56 ảnh dư, **không có nhóm nào qua split**. Tên nguồn `extra.name` trong COCO cho **1.535 nhóm lặp**, tương ứng 1.535 file dư, **không có nhóm trùng tên nguồn qua split**. Lặp tên nguồn phù hợp với việc có augmentation, nhưng không chứng minh tất cả nhóm đều là cùng ảnh gốc nếu không có manifest gốc.

Để sàng lọc *gần trùng*, so sánh tất cả cặp ảnh khác byte bằng dHash 64 bit (Hamming ≤4), aHash 64 bit (Hamming ≤6) và sai khác trung bình thumbnail grayscale 16×16 ≤14/255. Có **599 cặp ứng viên**, trong đó **132 cặp qua split**: train–valid 66, train–test 52, valid–test 14. [CSV 132 cặp](../data/audit/pranw-v7/near_cross_pairs.csv) và [20 cặp được xem: sheet 1](../data/audit/pranw-v7/near_cross_sheet_01.jpg) · [2](../data/audit/pranw-v7/near_cross_sheet_02.jpg) · [3](../data/audit/pranw-v7/near_cross_sheet_03.jpg) · [4](../data/audit/pranw-v7/near_cross_sheet_04.jpg) · [5](../data/audit/pranw-v7/near_cross_sheet_05.jpg). **20 cặp được xem có bố cục/nền rất giống nhưng ID container nhìn thấy khác nhau**, nên không xác nhận chúng là cùng ảnh hoặc cùng container; ngưỡng hash sinh cảnh báo giả. **112 cặp còn lại chưa được duyệt bằng mắt**, và hash này cũng có thể bỏ sót ảnh xoay/crop khác nhau. Kết luận về rò rỉ thực sự giữa split: **chưa đủ bằng chứng**.

Việc nhiều ảnh có nền/góc chụp gần như giống nhau ở cả train và valid/test vẫn có thể khiến đánh giá trên split hiện tại lạc quan hơn đánh giá trên camera hoặc bối cảnh mới. Chưa có manifest video/camera đáng tin để định lượng nguy cơ này.

## 3. OCR audit

Trong mỗi bản ghi COCO, `extra.name` có mặt ở **3.664/3.664 ảnh**; `extra.original_name` **không có**. `file_name` của Roboflow thêm hậu tố hash. Tên nguồn thực, ví dụ `1-124049001-OCR-AS-B01.jpg`, là mã nội bộ kiểu thời điểm/góc chụp; nó **không chứa trực tiếp transcript mã container**.

Đã chuẩn hóa và quét `file_name`, `extra.name`, `extra.original_name` (nếu có) bằng mẫu cấu trúc **3 chữ owner + U/J/Z + 6 chữ số serial + 1 check digit**. Kết quả **0/3.664 ảnh có ứng viên**, **0 ứng viên ISO từ metadata**, nên không có tỷ lệ check digit hợp lệ để tính. Quy tắc check digit được áp dụng theo trọng số ISO 6346 cho các ứng viên đọc thủ công bên dưới; **check digit hợp lệ không xác nhận transcript khớp ảnh**.

Để người dùng có ví dụ có chữ để duyệt, đã *đọc thử bằng mắt* 6 crop tạo 5 chuỗi ứng viên. Đây là **giả thuyết review**, không phải ground truth và không được gán vào dataset OCR:

| Crop | Ứng viên đọc bằng mắt | Cấu trúc | Check digit | Ghi chú |
|---|---|---|---|---|
| [001 b01](../data/audit/pranw-v7/crop_001_b01.jpg) | BEAU4503680 | Khớp | Đúng | Mã đứng. |
| [003 b01](../data/audit/pranw-v7/crop_003_b01.jpg) | EITU1128417 | Khớp | Sai | Ký tự cuối/cách đọc cần kiểm tra lại; không tự sửa theo check digit. |
| [007 b01](../data/audit/pranw-v7/crop_007_b01.jpg) | EMCU3611438 | Khớp | Đúng | Một trong hai box cùng ảnh. |
| [031 b01](../data/audit/pranw-v7/crop_031_b01.jpg) | MRKU0139957 | Khớp | Đúng | Có dòng chữ khác bên dưới crop. |
| [047 b01](../data/audit/pranw-v7/crop_047_b01.jpg), [b02](../data/audit/pranw-v7/crop_047_b02.jpg) | STXU2060942 | Khớp | Đúng | Hai vị trí in cùng mã theo quan sát mẫu. |

[Sheet 6 crop có nhãn ứng viên thủ công](../data/audit/pranw-v7/ocr_manual_review_sheet.jpg) và [CSV trạng thái chưa xác minh](../data/audit/pranw-v7/ocr_manual_candidates.csv) dành cho người duyệt. Chữ `OCR filename candidate: NONE` in trên crop là kết quả quét **metadata**; dòng ứng viên thủ công trong sheet là quan sát riêng, không lấy từ filename.

Crop mẫu cho thấy mã **ngang** (003, 007), **đứng** (001, 027/028), **nhiều dòng/vị trí** (031, 047), chữ **nhỏ, nhòe hoặc chói** (một số ảnh bbox 041/044 và crop tương ứng), và ảnh **hai box** (047/048). Hai box có thể cùng một mã in hai nơi; không có transcript chuẩn để đếm chính xác ảnh chứa hai mã container *khác nhau*. Crop theo bbox đôi lúc cắt mất phần đầu/cuối hoặc giữ thêm dòng ISO type; cần duyệt và xác định quy tắc crop trước khi tạo nhãn. Không thể suy từ 0 ứng viên filename rằng ảnh không đọc được: nhiều crop nhìn thấy chữ khá rõ, nhưng muốn làm supervised OCR phải có transcript được người xác nhận hoặc nguồn nhãn độc lập đáng tin.

## 4. Dasad v1 — audit archive mới

### 4.1. Nguồn, license và ảnh thực nhận

| Thuộc tính Dasad v1 | Kết quả và mức bằng chứng |
|---|---|
| Nguồn/phiên bản | `README.dataset.txt` trong ZIP dẫn tới [dasad — Container number](https://universe.roboflow.com/dasad/container-number-pmov4-tvflz), ghi version `2025-07-14 3:39pm`; `README.roboflow.txt` và COCO ghi **v1**, export **28/07/2026 08:04 GMT**. Đây là thông tin do **archive tự khai**. Trang version [dasad v1](https://universe.roboflow.com/dasad/container-number-pmov4-tvflz/dataset/1) vẫn không mở được qua công cụ kiểm tra, nên chưa xác minh độc lập chủ sở hữu/quyền từng ảnh. |
| License | `README.dataset.txt` và `licenses` trong COCO đều ghi **CC BY 4.0**. Đây là giấy phép **được ghi trong archive**, chưa có đối chiếu trực tiếp trên trang đúng version. Khi sử dụng cần ghi công và giữ provenance; không suy từ license của ZIP ra quyền riêng của mọi ảnh bên trong. |
| File và SHA-256 | `data/raw/dasad-v1-coco.zip`, **431.167.478 byte**, SHA-256 `533d08024c584421ba7d24b3446f6b3b2930c84264f048e6c011bd751cabec6e`. CRC tất cả thành viên ZIP: **0 lỗi**. |
| Preprocessing/augmentation | README ghi **không áp dụng augmentation khi export** và không liệt kê thao tác resize cụ thể. Ảnh trong ZIP có nhiều kích thước; một số cặp train/valid nhìn thấy rõ đã bị đổi màu, xoay hoặc thêm nhiễu. Không biết các biến thể này được tạo ở bước nào trước export; không suy rằng mọi ảnh là ảnh chụp gốc. |
| Độ phân giải | **3.407/3.407 ảnh** giải mã được; **69 kích thước** khác nhau. Nhiều nhất: 416×416 (**1.097**), 640×640 (**1.078**), 960×540 (**607**), 2688×1520 (**147**), 3840×2160 (**115**). Nhỏ nhất theo diện tích: 150×176 (1 ảnh); lớn nhất: 3840×2160 (115 ảnh). Không ảnh nào còn EXIF; archive không kèm file gốc trước export, nên **không thể xác nhận “độ phân giải ảnh gốc” trước Roboflow**, chỉ xác nhận kích thước ảnh thực trong ZIP. |

Chi tiết ở [Dasad metrics.json](../data/audit/dasad-v1/metrics.json). Dữ liệu gốc vẫn nằm nguyên trong ZIP; ảnh review được ghi riêng dưới `data/audit/dasad-v1/` và bị loại khỏi Git bởi `.gitignore`.

| Split Dasad | Ảnh thực | Box `container_number` (ID 2) | Box `ISO` (ID 1) | 0 box mọi loại | 0 box ID | Nhiều hơn 1 box ID |
|---|---:|---:|---:|---:|---:|---:|
| train | 2.746 | 2.721 | 2.625 | 83 | 86 | 61 |
| valid | 661 | 662 | 593 | 23 | 23 | 23 |
| **Tổng** | **3.407** | **3.383** | **3.218** | **106** | **109** | **84** |

Archive **không có split test**. COCO khai báo thêm category ID 0 tên `container` nhưng **không annotation nào dùng ID 0**. Trong ảnh mẫu, box đỏ `container_number` thường bao mã ID 11 ký tự; box cam `ISO` thường bao mã loại/kích thước như `22G1`, **không phải transcript mã container**. Không thấy ảnh hỏng, annotation mồ côi, file được tham chiếu nhưng thiếu, file ảnh dư, ID/tên trùng trong cùng split hoặc sai kích thước ảnh so với COCO. Có **2 box `ISO`** có tọa độ x/y bằng **−0,01 px**, rất có thể do làm tròn ở biên; xem [ảnh hai box này](../data/audit/dasad-v1/out_of_bounds_iso_boxes.jpg). Không thấy box ID ra ngoài ảnh.

Kích thước 3.383 box ID được tính trên **pixel thực của từng ảnh** (ảnh Dasad khác kích thước):

| Box ID | Min | P10 | Trung vị | P90 | Max |
|---|---:|---:|---:|---:|---:|
| Rộng (px) | 1,83 | 82,31 | 158,21 | 255,36 | 741,92 |
| Cao (px) | 1,39 | 14,57 | 23,89 | 89,3 | 1.715,77 |
| Diện tích (px²) | 2,54 | 1.439,03 | 3.966,20 | 19.955,30 | 1.114.028,16 |
| Rộng/cao | 0,05 | 2,13 | 6,18 | 10,17 | 18,73 |

**2.848/3.383 box ID** có rộng/cao >3; **201/3.383** dưới 0,85. Đây là proxy hình học, không phải nhãn bố cục. **1.173 box ID cao dưới 20 px** trong ảnh export. Box ID nhỏ nhất **1,83×1,39 px** nằm trên mặt đường, không bao mã; đây là **annotation sai về ngữ nghĩa dù bbox hợp lệ về hình học**. Xem [ảnh gốc kèm phóng to](../data/audit/dasad-v1/tiny_id_bbox_example.jpg). Có **13 box ID diện tích dưới 500 px²**, cần rà nếu định dùng cho OCR.

### 4.2. Bbox, bố cục chữ và chất lượng ảnh

Đã tạo **50 ảnh có box** và **51 crop của box ID**: 20 train, 10 valid chọn ngẫu nhiên với seed 6346, thêm 20 ảnh theo rủi ro (ứng viên OCR đúng/sai check digit, nhiều box ID, box cao/hẹp hoặc rộng/ngang, box nhỏ, proxy tối/sáng/ít cạnh, ảnh lớn). [Chỉ mục mẫu](../data/audit/dasad-v1/sample_index.csv) ghi rõ file và lý do chọn. Các nhóm có chủ đích khiến 50 ảnh này **không thể dùng để suy tỷ lệ lỗi toàn tập**.

| Ảnh để duyệt | Liên kết |
|---|---|
| 50 ảnh bbox, đỏ = ID, cam = ISO | [sheet 1](../data/audit/dasad-v1/bbox_sheet_01.jpg) · [2](../data/audit/dasad-v1/bbox_sheet_02.jpg) · [3](../data/audit/dasad-v1/bbox_sheet_03.jpg) · [4](../data/audit/dasad-v1/bbox_sheet_04.jpg) · [5](../data/audit/dasad-v1/bbox_sheet_05.jpg) |
| 51 crop ID | [sheet 1](../data/audit/dasad-v1/crop_sheet_01.jpg) · [2](../data/audit/dasad-v1/crop_sheet_02.jpg) · [3](../data/audit/dasad-v1/crop_sheet_03.jpg) · [4](../data/audit/dasad-v1/crop_sheet_04.jpg) · [5](../data/audit/dasad-v1/crop_sheet_05.jpg) · [6](../data/audit/dasad-v1/crop_sheet_06.jpg) |
| Các trường hợp cần xem kỹ | [OCR candidate sheet](../data/audit/dasad-v1/ocr_candidate_review_sheet.jpg) · [6 ảnh có ứng viên filename nhưng thiếu box ID](../data/audit/dasad-v1/candidate_no_id_box_sheet.jpg) · [box ID 1,83×1,39 px](../data/audit/dasad-v1/tiny_id_bbox_example.jpg) |

Quan sát 50 ảnh mẫu: phần lớn box đỏ đặt quanh vùng ID; box cam đặt quanh mã loại. Các ca cần phân nhóm khi làm dữ liệu dẫn xuất:

| Tình huống nhìn thấy | Ví dụ và rủi ro đối với crop OCR |
|---|---|
| Mã ngang, nhiều dòng | [031](../data/audit/dasad-v1/crop_031_b01.jpg) có ID ngang và `22G1` ngay dưới; [034](../data/audit/dasad-v1/crop_034_b01.jpg) có mã chia thành nhóm qua thanh cửa. Crop cần đủ owner, serial và check digit, nhưng tránh gộp mã loại. |
| Mã dọc | [043](../data/audit/dasad-v1/crop_043_b01.jpg), [045](../data/audit/dasad-v1/crop_045_b01.jpg), [050](../data/audit/dasad-v1/crop_050_b01.jpg) cho thấy hướng chữ khác crop ngang thông thường. |
| Nhiều box/vị trí mã trong ảnh | **84 ảnh** có >1 box ID. [035 b01](../data/audit/dasad-v1/crop_035_b01.jpg) và [b02](../data/audit/dasad-v1/crop_035_b02.jpg) chụp cùng mã ở vùng chồng lấn, nhưng b02 mất tiền tố; [036 b01](../data/audit/dasad-v1/crop_036_b01.jpg) và [b02](../data/audit/dasad-v1/crop_036_b02.jpg) là mã in trên hai mặt cùng container, b02 bị cắt sát. Không suy số **mã khác nhau** từ số box; một filename đơn không thể tự động gán cho mọi box. |
| Mã nhỏ/mờ, thiếu sáng/chói | [041](../data/audit/dasad-v1/crop_041_b01.jpg) rất nhỏ và mờ; [044](../data/audit/dasad-v1/crop_044_b01.jpg) thiếu tương phản; [046](../data/audit/dasad-v1/crop_046_b01.jpg) chụp tối/nghiêng; [047](../data/audit/dasad-v1/crop_047_b01.jpg) sáng gắt và chữ nhỏ. Proxy sáng/tối/ít cạnh chỉ để chọn mẫu, không phải thước đo blur đã hiệu chuẩn. |
| Sơn mòn/rỉ sét/góc nghiêng | [bbox 005](../data/audit/dasad-v1/bbox_005.jpg) và [bbox 044](../data/audit/dasad-v1/bbox_044.jpg) có bề mặt rỉ/sơn mòn quanh vùng mã; [049](../data/audit/dasad-v1/crop_049_b01.jpg) có góc nhìn xiên mạnh. Trong 50 mẫu chưa xác nhận chắc trường hợp **ký tự mã** bong tróc; không có nhãn mức độ bong tróc/rỉ sét để thống kê toàn bộ tập. |

Trong **109 ảnh không có box ID**, có **43 ảnh có ứng viên mã trong filename**; [6 ảnh mẫu](../data/audit/dasad-v1/candidate_no_id_box_sheet.jpg) gồm cả ảnh thấy mã nhưng thiếu box và ảnh mã quá tối/nhỏ để chắc chắn. Không được coi cả 109 ảnh là âm tính sạch. Chất lượng bbox cho Detection **có tiềm năng nhưng cần làm sạch**; chất lượng crop cho OCR rất không đồng đều, một số crop quá nhỏ, mờ hoặc cắt mất ký tự.

### 4.3. Filename, metadata và nhãn OCR ứng viên

`extra.name` có ở **3.407/3.407 ảnh**; `extra.original_name` và EXIF không có. Đã đọc `file_name` và `extra.name`, tìm mẫu **3 chữ owner + U/J/Z + 6 số serial + 1 check digit**, cho phép dấu nối giữa các nhóm nhưng yêu cầu ranh giới sau check digit. Quy tắc ranh giới tránh ghép sai 6 số serial với phần đầu mã loại như filename `FBIU793271_55G1`. Kết quả:

| Trạng thái | Train | Valid | Tổng |
|---|---:|---:|---:|
| Ảnh có đúng 1 ứng viên cấu trúc | 533 | 164 | **697/3.407** |
| Ứng viên qua check digit | 523 | 163 | **686** |
| Ứng viên sai check digit | 10 | 1 | **11** |
| Không có ứng viên | 2.213 | 497 | **2.710** |

Không ảnh nào có hơn một ứng viên **từ filename/metadata**, nhưng **17 ảnh có ứng viên đồng thời có 2 box ID**. Trong 686 ứng viên qua check digit, **626 ảnh có đúng 1 box ID**, 43 không có box ID, 17 có 2 box ID. **626 chỉ là giới hạn trên của số crop có thể ghép đơn trị với filename trước review**, không phải 626 nhãn OCR đúng; trong nhóm này 102 box cao dưới 20 px. Check digit không chứng minh mã nhìn thấy khớp filename.

Đối chiếu crop cho thấy cả trường hợp khớp và sai: [031](../data/audit/dasad-v1/crop_031_b01.jpg) nhìn phù hợp với ứng viên `TBJU2694924`; [033](../data/audit/dasad-v1/crop_033_b01.jpg) filename ghi `EISU9008663` (check digit sai), trong khi chữ nhìn thấy có vẻ là `EISU9002663`; [034](../data/audit/dasad-v1/crop_034_b01.jpg) filename ghi `SYLU2043901` (sai), còn ký tự cuối nhìn như **7**. Những cách đọc bằng mắt này **chưa phải ground truth**; cần người duyệt xác nhận trên ảnh đầy đủ. Không tự sửa filename bằng check digit.

**Kết luận OCR Dasad:** Có nguồn **ứng viên transcript** tốt hơn PranW, nhưng chưa có nhãn chuỗi OCR đáng tin được xác nhận trong COCO. Chỉ nên tạo crop OCR sau khi lọc box ID, ghép một mã với đúng vùng chữ, kiểm tra ảnh mờ/cắt/đa mã và duyệt transcript bằng mắt. Không dùng box `ISO` làm nhãn ID.

### 4.4. Trùng lặp bên trong Dasad

SHA-256 byte file ảnh: **0 cặp trùng hoàn toàn**. Tuy nhiên, `extra.name` nguyên văn có **74 nhóm lặp**, gồm **26 nhóm qua train/valid**. Nếu bỏ hậu tố `-Copy` lặp ở cuối tên nguồn, có **124 nhóm lặp**, **47 nhóm qua train/valid**. Tên trùng là **ứng viên**, vì tên kiểu `IMG...` hoặc số ngắn có thể va chạm. [CSV 47 cặp đại diện](../data/audit/dasad-v1/within_source_cross_split_pairs.csv) và [12 cặp đã mở xem: sheet 1](../data/audit/dasad-v1/within_source_cross_sheet_01.jpg) · [2](../data/audit/dasad-v1/within_source_cross_sheet_02.jpg) · [3](../data/audit/dasad-v1/within_source_cross_sheet_03.jpg).

Dùng cùng ngưỡng dHash/aHash/thumbnail như phần PranW cho **356 cặp gần trùng ứng viên**, trong đó **23 cặp train–valid**. [CSV 23 cặp](../data/audit/dasad-v1/near_cross_split_pairs.csv). **20 cặp có sai khác thumbnail thấp nhất đã được mở xem**: [sheet 1](../data/audit/dasad-v1/within_near_cross_sheet_01.jpg) · [2](../data/audit/dasad-v1/within_near_cross_sheet_02.jpg) · [3](../data/audit/dasad-v1/within_near_cross_sheet_03.jpg) · [4](../data/audit/dasad-v1/within_near_cross_sheet_04.jpg) · [5](../data/audit/dasad-v1/within_near_cross_sheet_05.jpg). Cả 20 cặp này **cho thấy cùng ảnh/cảnh container với biến đổi kích thước, màu, nhiễu hoặc crop**; đây là **trùng nội dung thực sự đã kiểm tra trực quan**, dù byte ảnh khác nhau. Ba cặp còn lại chưa duyệt. Vì vậy split train/valid của Dasad **đã có rò rỉ ảnh nguồn được xác nhận** và không nên dùng nguyên trạng để ước lượng độ khái quát.

## 5. Trùng lặp giữa PranW và Dasad

So sánh byte file ảnh của **3.664 PranW × 3.407 Dasad**: **0 cặp trùng hoàn toàn**. Chuẩn hóa tên nguồn bằng cách bỏ `-Copy` cuối tên cho **58 cặp tên trùng**, tương ứng **29 ảnh Dasad** (17 train, **12 valid**) và **58 ảnh PranW**, tất cả ảnh PranW nằm trong train. [CSV cặp tên nguồn](../data/audit/dasad-v1/cross_dataset_source_name_pairs.csv). **12 cặp được mở xem** ở [sheet 1](../data/audit/dasad-v1/cross_name_sheet_01.jpg) · [2](../data/audit/dasad-v1/cross_name_sheet_02.jpg) · [3](../data/audit/dasad-v1/cross_name_sheet_03.jpg) cho thấy **cùng ảnh nguồn/container** được xuất ở kích thước hoặc cách xử lý khác nhau. Các cặp tên còn lại là ứng viên chưa duyệt hết.

Sàng lọc hash cho **30 cặp gần trùng ứng viên** giữa hai dataset; 29 cặp cũng trùng tên nguồn chuẩn hóa. **Một cặp tên khác nhau** (`1-123622001-OCR-AS-B01.jpg` của PranW và `1.jpg` của Dasad) ở [sheet đối chiếu](../data/audit/dasad-v1/cross_near_sheet_01.jpg) **nhìn là cùng ảnh**. [CSV 30 cặp](../data/audit/dasad-v1/cross_dataset_near_candidates.csv) lưu tiêu chí và đường dẫn. Như vậy có **ít nhất 13 cặp trùng nội dung được xác nhận bằng mắt** (12 cặp trùng tên đã xem và 1 cặp khác tên), không đồng nghĩa mọi ứng viên hash/tên đều là trùng thật.

Nếu gộp dữ liệu mà giữ split sẵn có, **ít nhất 12 ảnh Dasad valid có tên nguồn trùng với ảnh PranW train**; mẫu trực quan xác nhận một số cặp là cùng ảnh. Đây là rủi ro rò rỉ trực tiếp vào validation. Cần quản lý theo nhóm ảnh nguồn/cảnh và loại hoặc gom cặp liên quan vào cùng một split ở bản dữ liệu dẫn xuất; giữ nguyên hai ZIP gốc.

## 6. So sánh và kết luận M0.3

| Tiêu chí | PranW v7 | Dasad v1 | Vai trò được đề xuất, chưa phải PASS |
|---|---|---|---|
| Ảnh và split | 3.664 ảnh, train/valid/test = 3.070/231/363; toàn bộ 640×640. | 3.407 ảnh, train/valid = 2.746/661; **không test**, 69 kích thước. | PranW có test riêng nhưng vẫn cần rà bối cảnh giống nhau; Dasad không có test độc lập và valid bị rò rỉ ảnh nguồn. |
| Detection | 4.399 box class `objects`; 50 ảnh mẫu nhìn chung bao mã, 2 ảnh thiếu box. | 3.383 box `container_number` rõ tên, 3.218 box `ISO`; có box ID giả 1,83×1,39 px và ảnh thấy mã thiếu box. | **PranW:** ứng viên nguồn Detection cho vùng ID. **Dasad:** bổ sung bối cảnh/kích thước/góc chụp sau khi lọc class và sửa nhãn lỗi. |
| OCR | 0 ứng viên transcript từ filename/metadata. | 697 ảnh có ứng viên, 686 qua check digit; tối đa 626 trường hợp một ứng viên hợp lệ + một box ID trước review. | **PranW:** cần gán nhãn thủ công/nguồn khác. **Dasad:** nguồn ứng viên crop OCR để người duyệt xác nhận, không dùng tự động làm ground truth. |
| Trùng lặp | 56 nhóm trùng byte trong split; chưa xác nhận rò rỉ ảnh cùng ID qua split bằng hash. | 0 trùng byte, nhưng 20 cặp gần trùng train–valid đã xem là cùng ảnh/cảnh. | Không dùng split Dasad nguyên trạng; nếu gộp hai nguồn phải nhóm ảnh nguồn và đối chiếu thêm cặp trùng. |
| Rủi ro CPU i5-1135G7, RAM 16 GB | Chữ hẹp/đứng ở ảnh 640 đã stretch. | 115 ảnh 3840×2160 và 147 ảnh 2688×1520; nhiều crop nhỏ hoặc nhiều box. | Audit ảnh chạy được bằng Pillow, **không suy ra FPS/latency inference**. Kích thước ảnh lớn và nhiều crop có thể tăng tải CPU/RAM; chưa chọn model hay benchmark. |

**Cần xử lý trước huấn luyện:** (1) duyệt ngữ nghĩa và độ đầy đủ của box, đặc biệt 2 ảnh PranW thiếu box, 109 ảnh Dasad không có box ID và box cực nhỏ; (2) tách `container_number` khỏi `ISO`; (3) đối chiếu transcript Dasad từng crop và giữ trạng thái chưa xác minh đến khi người duyệt chấp nhận; (4) xử lý trùng ảnh nguồn trong Dasad và giữa hai archive trước khi khóa split; (5) đánh giá thêm ảnh từ camera/video đúng bối cảnh mục tiêu vì hai ZIP không chứng minh độ khái quát trên luồng video thực. Có thể cần dữ liệu bổ sung có transcript đã kiểm chứng và video hiện trường; **chưa tải/chọn nguồn mới ở M0.3**.

**Trạng thái cuối M0.3: PENDING HUMAN REVIEW, chưa PASS.** Người dùng cần duyệt [5 sheet bbox PranW](../data/audit/pranw-v7/bbox_sheet_01.jpg), [5 sheet bbox Dasad](../data/audit/dasad-v1/bbox_sheet_01.jpg), [OCR candidate sheet Dasad](../data/audit/dasad-v1/ocr_candidate_review_sheet.jpg), [box lỗi và ảnh thiếu nhãn Dasad](../data/audit/dasad-v1/candidate_no_id_box_sheet.jpg), [cặp train–valid Dasad](../data/audit/dasad-v1/within_near_cross_sheet_01.jpg) và [cặp trùng giữa hai nguồn](../data/audit/dasad-v1/cross_name_sheet_01.jpg) trước khi chốt chất lượng. Không chọn model, không huấn luyện, không xây pipeline/application và không chuyển milestone.
