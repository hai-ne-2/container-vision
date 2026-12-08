# ContainerVision — M5 Final Evaluation (08/12/2026)

## Kết luận kỹ thuật

ContainerVision nhận diện mã ISO 6346 từ video upload bằng detector E1 → crop → L8 → T1/V2/Linewise → kiểm tra ISO → IoU tracking → temporal consensus. Inference offline trên laptop CPU, không cần GPU; demo Streamlit hiển thị frame và cho tải MP4/JSONL. **Final test** trên 385 OCR crop có nhãn human verified: **345/385 = 89,61%** Exact Match từ GT crop; chạy toàn pipeline từ ảnh nguồn đạt **329/385 = 85,45%**, tính cả một mẫu detector bỏ lỡ. Video OBS 2.678 frame đạt **17,90 processing FPS CLI** và **13,83 FPS trong Streamlit AppTest** với OCR cache theo track; đây không phải 30 FPS real-time và video chưa có ground truth.

![Validation/test Exact Match và FPS video](assets/final_metrics.png)

M5 là lần mở OCR test đầu tiên để đánh giá cấu hình đã chọn trên validation. Không đổi model, threshold, router, preprocessing, postprocessing hay dataset sau khi xem test. Kết quả Detection E1 test từ M1.5 được tái sử dụng sau kiểm khóa và tính lại TP/FP/FN từ prediction lưu sẵn. Prediction và kết quả M5 lưu tại `data/analysis/final_evaluation/`; `results_manifest.json` trong thư mục này ghi SHA-256 từng artifact. `data/analysis/` bị Git ignore nên các file này chỉ có trên máy phát triển.

## Cấu hình khóa và integrity

| Thành phần | Giá trị cuối |
|---|---|
| Detection | YOLOX-Nano E1 best epoch 34, input 416, BGR letterbox 114, score ≥0,25, NMS IoU 0,65 |
| OCR | T1 best epoch 25 cho ngang; V2_rotation v1.2 best epoch 40 cho dọc (xoay toàn crop 90° ngược chiều kim đồng hồ); L8 Linewise + T1 cho nhiều dòng |
| Routing / ISO | L8 tự phân loại từ pixel, không dùng layout GT ở inference; ISO 6346 chỉ kiểm cấu trúc/check digit, không sửa prediction |
| CPU | Ba graph ONNX Runtime FP32, 4 threads; OCR worker vẫn dùng PaddleOCR đã pin cho resize/CTC decode |
| Video | IoU association threshold 0,3, max age 10, vote 3/window 7; OCR cache sau consensus và recheck theo M4.1; baseline vẫn có thể chọn |

Lock audit (`data/analysis/final_evaluation/lock_audit.json`; chỉ có trên máy có artifact) **PASS** trước khi đọc OCR test: M1 fingerprint `18cbcc99e5ca466f512cf1233569f0f19ca5f2975f33e69d8da96299d0f58d55`; OCR v1.2 `234bbea69684dc2e71b6417d612ce0ce292466a7748859917ea4129912f8a948`. E1/T1/V2 checkpoint SHA lần lượt `01e3b287dd2de39be3fba37b27515c1553b0f837023aed569120be844bbd586b`, `12e538f155de82b4864709e9aed1972ae6be80e3620015c32f7a8183ba3db3b6`, `1ecea5f5efca861d8e87db759c826941ffcea7c2d636072e542914dd361f6f8c`. Ba ONNX SHA và export manifest khớp `scripts/ocr_inference_config.json`; ba backup manifest có 9/9 file đúng SHA. YOLOX ở commit `6ddff4824372906469a7fae2dc3206c7aa4bbaee`. Fingerprint xác minh lại sau hai lượt test vẫn không đổi.

## Final OCR test — GT crop độc lập

Protocol: cả **385 OCR test crop** từ frozen manifest, crop bằng bbox GT với quy trình tạo crop đã dùng cho validation, tiền tải ảnh trước timing. L8 định tuyến tự động; T1 ngang, V2 dọc, Linewise nhiều dòng; không dùng GT layout, tracking hay cache. ONNX FP32/4 threads, một OCR worker, 3 warm-up, batch 1. Strict EM so raw text, Normalized EM sau uppercase/lọc ký tự theo code đã khóa; CER = tổng edit distance / tổng **4.235 ký tự GT**. Abstain tính sai. Latency gồm PNG encode/IPC, routing, model và decode, không gồm đọc ảnh từ đĩa, startup hoặc GT scoring. Throughput = 385 / wall time vòng inference.

| Split / protocol | Strict EM | Normalized EM | CER | Abstain | ISO-valid | P50/P95 | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation v1.2, 396 GT crop, ONNX4 | 372/396 = 93,94% | 93,94% | 3,33% | 9/396 | 373/396 | 162,83/323,61 ms | 5,61 crop/s |
| **Test v1.2, 385 GT crop, ONNX4** | **345/385 = 89,61%** | **89,61%** | **3,68%** | **7/385 = 1,82%** | **346/385** | **133,06/235,91 ms** | **6,98 crop/s** |

Test có **156 lỗi ký tự** trên 4.235 ký tự GT. ISO-valid không phải correctness: `m1_crop:test:00266` sai `CATU0000840` → `CZTU0000840` nhưng prediction vẫn có check digit hợp lệ. Chênh lệch latency/throughput giữa hai split là quan sát ở hai lần chạy với phân bố ảnh khác nhau, không phải cải tiến model.

| Layout thật | Test đúng / tổng (Strict = Normalized) | CER | Validation đúng / tổng, cùng L8 ONNX4 |
|---|---:|---:|---:|
| Horizontal | 276/297 = 92,93% | 2,51% | 287/294 = 97,62% |
| Vertical upright | 49/60 = 81,67% | 3,64% | 50/56 = 89,29% |
| Multi-line | 16/23 = 69,57% | 16,21% | 32/40 = 80,00% |
| Sideways/rotated | 0/1 | 81,82% | 0/1 |
| Unknown | 4/4 | 0% | 3/5 |

Theo nguồn: **PranW 82/89 = 92,13%, CER 2,66%**; **Dasad 263/296 = 88,85%, CER 3,99%**. Dasad vertical chỉ **14/23 = 60,87%** so với PranW vertical **35/37 = 94,59%**. Nhóm sideways/unknown rất nhỏ, không cho phép khẳng định hiệu năng tổng quát.

**Layout confusion của L8 trên GT crop test** (hàng là nhãn thật, cột là route tự động):

| GT \ route | Horizontal | Vertical | Multi-line | Sideways | Unknown |
|---|---:|---:|---:|---:|---:|
| Horizontal (297) | 291 | 0 | 2 | 0 | 4 |
| Vertical (60) | 0 | 59 | 0 | 0 | 1 |
| Multi-line (23) | 4 | 0 | 18 | 0 | 1 |
| Sideways (1) | 1 | 0 | 0 | 0 | 0 |
| Unknown (4) | 3 | 0 | 1 | 0 | 0 |

Trong **40** GT-crop OCR error, **13** có route khác layout được gán, **7** abstain và **1** ISO-valid nhưng sai. Route mismatch là liên hệ chẩn đoán, không chứng minh riêng nó là nguyên nhân của mọi lỗi. Prediction từng crop (`data/analysis/final_evaluation/ocr_test_predictions.csv`; chỉ có trên máy có artifact) ghi raw, normalized, confidence, layout, ISO và latency.

## Final end-to-end test — ảnh nguồn độc lập

Protocol: **374 ảnh nguồn test** chứa 385 OCR GT. E1 chạy trên mỗi ảnh; crop từ bbox dự đoán; L8/T1/V2/Linewise xử lý mọi detection. **Không dùng tracker/cache xuyên ảnh.** Ghép OCR GT với detection bằng quy tắc đã dùng trên validation: score ≥0,25, greedy một-một theo score, IoU ≥0,5. GT chỉ dùng *sau inference* để chấm; mỗi crop GT không detect được nhận prediction rỗng và vẫn nằm trong mẫu số EM/CER. Timing gồm đọc ảnh, detector, OCR, matching GT và ghi nhận kết quả trong vòng lặp; không gồm startup. 3 warm-up, batch 1, throughput = ảnh nguồn / wall time.

| Split / protocol | Exact Match | CER | GT OCR matched | P50/P95 ảnh | Throughput | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Validation v1.2, 386 ảnh/396 OCR GT, ONNX4 | 356/396 = 89,90% | 3,65% | 394/396 | 234,06/409,78 ms | 3,85 ảnh/s | 890,1 MiB |
| **Test v1.2, 374 ảnh/385 OCR GT, ONNX4** | **329/385 = 85,45%** | **4,39%** | **384/385** | **204,18/357,31 ms** | **4,50 ảnh/s** | **899,7 MiB** |

Strict và Normalized EM trên test đều **329/385**; 186 edit trên 4.235 ký tự GT. Abstain **7/385**, ISO-valid **330/385** (gồm một mã sai). Theo layout thật: ngang **264/297**, dọc **47/60**, nhiều dòng **15/23**, sideways **0/1**, unknown **3/4**. Theo nguồn: PranW **79/89**, Dasad **250/296**. E2E có **1 missed OCR GT**: `m1_crop:test:00724` (vertical); ảnh GT crop của mẫu này được OCR đúng, nhưng mẫu E2E được tính sai theo protocol.

Trên 374 ảnh có **394 M1 Detection GT bbox** và **404 detection** ở điểm vận hành đã khóa. Khi đối chiếu với **toàn bộ M1 GT của chính các ảnh này**, có **393 TP, 11 FP, 1 FN**. Trong phạm vi 385 OCR GT, 384 match, 1 miss và 20 detection không ghép vào OCR subset. **Không gọi cả 20 là FP**: OCR subset không chứa mọi M1 GT; 11 FP là kết quả matching riêng với full M1 GT. Các count từ hai lần matching không chứng minh tương ứng một-một giữa mọi detection unmatched và M1 GT không có OCR label. FP có thể gồm text phụ hoặc đối tượng thiếu annotation, nên con số phụ thuộc chất lượng GT.

Trong **56** OCR GT sai ở E2E: **1 miss detection**; **19** sai đồng thời route khác layout gán; **18** GT crop được đọc đúng nhưng bbox detector cho kết quả sai với cùng route (liên quan crop/biên/tỷ lệ); **18** sai cả trên GT crop và bbox detector với cùng route. Đây là phân nhóm bằng kết quả, không quy lỗi nhân quả tuyệt đối cho từng thành phần. Trong tổng 385 mẫu, GT-crop đúng/E2E sai **26**, GT-crop sai/E2E đúng **10**, cả hai đúng **319**, cả hai sai **30**. Error analysis (`data/analysis/final_evaluation/error_analysis.json`; chỉ có trên máy có artifact), prediction từng mẫu (`data/analysis/final_evaluation/pipeline_test_predictions.csv`; chỉ có trên máy có artifact) và số liệu từng ảnh (`data/analysis/final_evaluation/pipeline_test_images.csv`; chỉ có trên máy có artifact) giữ đầy đủ bằng chứng. Validation benchmark cũ gọi `tracker.update()` trên ảnh độc lập nhưng không dùng consensus trong prediction; M5 bỏ hẳn tracking/cache nên accuracy so được, còn latency không phải protocol hoàn toàn giống nhau.

## Detection E1 test đã có

M1.5 đã khóa E1 theo validation trước khi mở Detection test. Artifact test cũ (`data/analysis/detection_evaluation/metrics_e1_test.json`; chỉ có trên máy có artifact) cho **695 ảnh, 759 GT bbox**, COCO AP50:95 **0,62492**, AP50 **0,98723**, AP75 **0,70790**. Tại score 0,25/IoU match 0,5: **748 TP, 32 FP, 11 FN**, precision **95,90%**, recall **98,55%**. M5 tính lại 748/32/11 từ 932 raw predictions (`data/analysis/detection_evaluation/predictions_e1_test.json`; chỉ có trên máy có artifact) và COCO test GT, khớp artifact; AP được tái sử dụng từ phép tính M1.5, không chạy lại detector trên toàn 695 ảnh. Subset 374 ảnh E2E ở trên không thay thế metric 695 ảnh chính thức.

Đánh giá bổ sung M1.5 đã loại **39 ảnh test** có liên kết OCR graph đã biết tới train, còn 656 ảnh/715 GT: AP50:95 **0,62289**, 704 TP/28 FP/11 FN. Đây là phân tích độ nhạy trước đây, không thay tập test chính. Audit OCR đã quarantine liên kết biết được nhưng metadata không thể chứng minh mọi identity/scene chưa review ở test đều độc lập; metric test có thể lạc quan.

## Video CPU — tái sử dụng M4/M4.1

Video chính `data/demo/container_trucks_02.mp4`: 1920×1080 H.264, **2.678 frame, 89,28 giây**, gần 30 FPS; cả bốn run dùng stride 1, không bỏ frame. Processing FPS = frame / vòng decode+detect+OCR+tracking+vẽ/ghi MP4; không gồm khởi tạo/ffprobe và bước encode H.264 cuối. Streamlit đo bằng AppTest ở phía Python, chưa tính browser paint.

| Chế độ | OCR policy | Processing FPS | Vòng xử lý | P50/P95 frame | Peak RSS | OCR request / forward |
|---|---|---:|---:|---:|---:|---:|
| CLI | Baseline | 15,81 | 169,38 s | 32,31/226,54 ms | 930,4 MiB | 573/441 |
| CLI | **Track cache** | **17,90** | **149,58 s** | **31,98/217,23 ms** | 941,4 MiB | **472/341** |
| Streamlit AppTest | Baseline | 12,49 | 214,49 s | 48,67/267,26 ms | 2.022,1 MiB | 573/441 |
| Streamlit AppTest | **Track cache** | **13,83** | **193,68 s** | **47,12/245,10 ms** | 2.015,9 MiB | **472/341** |

Cache giảm **101/573 OCR request (17,63%)** và **100/441 model forward (22,68%)**; không thêm vote giả. Detector/bbox/track ID trùng trên 2.678 frame giữa hai policy. Có **90 track**, **13 track từng consensus**, ứng với chỉ **3 chuỗi duy nhất** `MNBU3257151`, `TXTU4885667`, `MNBU3116343`; mỗi chuỗi lặp trên 4/5/4 track. **22 track** chỉ có một detection, **35 track** tối đa hai. Từ detection đầu của từng track đến consensus theo thời gian nguồn: **0,066–0,134 s**, median **0,100 s**. Baseline có 3 lần mã confirmed tạm biến mất trên track; cache có 0 trong run này. Một frame có OCR baseline ISO-valid khác mã cache; crop được kiểm bằng mắt nhưng video **không có GT**, nên không công bố video accuracy. [Báo cáo M4.1](demo.md) ghi thành phần thời gian, video baseline/cache, JSONL và giới hạn. Không tuyên bố 30 FPS real-time; hiệu năng máy và browser của người xem có thể khác.

## Tổng hợp thực nghiệm theo đúng protocol

| Mốc | Dataset / protocol | Kết quả quan trọng | Kết luận đã khóa |
|---|---|---|---|
| Detection E1/E2 | M1 Detection v1.0, 695 valid ảnh/755 GT, 50 epoch mỗi run | E1 AP50:95 **0,63954**, 745 TP/27 FP/10 FN; E2 **0,64399**, 743/18/12. E1 CPU detector 29,03 ảnh/s vs E2 15,06 trên 100 ảnh valid | Chọn E1 theo recall tại operating point và CPU speed; E2 AP Small cao hơn |
| Pretrained B0/B1 và T0/T1 | OCR v1.0, **cùng 297 horizontal valid** | B0 normalized EM 174/297, B1 183/297, random-init T0 0/297 (CER 78,30%), pretrained fine-tune T1 **291/297**, CER 0,337% | T1 baseline ngang; B0 engine khác, không so như cùng initialization |
| Layout pilot L0–L6 | 143 train crop đã review một lượt, **100 development/43 internal holdout**, T1 OCR; chưa phải OCR validation chính thức | Trên 43 holdout: raw L0 **12**, projection L1 **14**, linewise L1_lines **16**, geometry L6 **16** exact; L6 P95 **267,7 ms** vs L1_lines **273,8 ms** | Projection/component/geometry có lợi cục bộ nhưng OCR dọc vẫn yếu; báo cáo chi tiết nằm trong archive ngoài project |
| Layout L7/L8 cũ | OCR v1.1, 396 valid GT crop, **T1-only** | L7 351/396, CER 4,43%; L8 349/396, CER 5,42% | L7 lúc đó tốt hơn; V1 stitching fine-tune không qua quality gate |
| V2/V3 v1.1 | 56 vertical valid, train v1.1 470 dọc | V2 44/56, CER 3,08%; V3 38/56, CER 6,66% | Số người dùng cung cấp; checkpoint v1.1 chưa xác minh local |
| V2 v1.2 | **Cùng 56 vertical valid**, train v1.2 1.455 dọc, best epoch 40 | 50/56, CER 1,786% với oracle vertical subset; checkpoint/backup SHA và CPU replay PASS | Chọn V2; khác train data và V3 kiến trúc, không tách riêng đóng góp từng yếu tố |
| Router cuối L7/L8 + T1/V2 | OCR v1.2, **cùng 396 valid GT crop**, automatic routing | L7 371/396, CER 3,58%; **L8 372/396**, CER 3,33% | Chọn L8; không so trực tiếp với hàng T1-only cũ |
| Native FP32 / ONNX FP32 | OCR v1.2 validation, E1→OCR trên 386 ảnh/396 GT | Cùng **356/396** EM; ONNX 3,85 vs native 2,23 ảnh/s, P95 410 vs 733 ms; ba graph **46,08 MiB** vs ba checkpoint native **138,57 MiB** | ONNX FP32 giữ prediction, giảm chi phí CPU |
| CPU threads và INT8 | 60 ảnh validation chọn threads; dynamic INT8 trial | ONNX 4 threads 3,67 ảnh/s (1/2/8 threads: 2,21/2,75/2,44); E1 INT8 ConvInteger blocked, OCR INT8 chậm hơn | 4 threads, FP32 |
| M4.1 cache | OBS video 2.678 frame, stride 1 | CLI 15,81→17,90 FPS; AppTest 12,49→13,83; OCR request −17,63% | Cache theo track là default video; baseline giữ đối chứng |
| **M5 test** | OCR v1.2 frozen 385 test GT, 374 ảnh nguồn | GT crop **345/385**, CER 3,68%; E1→OCR **329/385**, CER 4,39%; Detection E1 test AP50:95 0,62492 trên toàn 695 ảnh | Chỉ báo cáo, không tuning sau test |

Các hàng dùng dataset/protocol khác nhau; không đọc chênh lệch của chúng như hiệu ứng nhân quả đơn lẻ. Các thiết kế A1/G1/V1 và full V3 v1.2 không được chạy trong phạm vi đã rút gọn; không ghi chúng thành kết quả thực nghiệm.

## Đóng góp, hạn chế và số liệu công bố

**Đóng góp kỹ thuật:** khôi phục và freeze dataset có fingerprint; human annotation OCR và quarantine leakage; hai mô hình YOLOX/PP-OCR được huấn luyện, kiểm checkpoint và so trên CPU; xử lý ngang/dọc/nhiều dòng bằng automatic routing; ISO/checksum + temporal consensus; export ONNX tương đương native; benchmark thread/INT8 có đối chứng; demo video upload và OCR cache theo track. Raw prediction, manifest SHA và code chấm điểm được giữ để tái lập.

**Hạn chế:** annotation M1 có thể thiếu một số text/code và bbox cắt sát; E1 đôi lúc bắt logo/size code hoặc bỏ mã nhỏ/xa. Trên Detection test, matched crop coverage ≥0,95 chỉ **40,37%**; IoU tốt không bảo đảm đủ ký tự. L8 dựa hình học truyền thống, test multi-line chỉ 18/23 được route đúng và 16/23 OCR đúng trên GT crop; sideways chỉ có 1 test sample, không có nhánh riêng. Test Dasad vertical thấp (**14/23** trên GT crop). Video IoU tracker phân mảnh thành nhiều ID cho cùng mã; checksum đúng vẫn có thể là OCR sai, như một test sample đã chứng minh. Video OBS không có GT, không đo được precision/recall/EM thực. CPU pipeline 13,83 FPS trong AppTest còn dưới 30 FPS nguồn; chưa đo browser paint, nhiều phiên video khác hay nhiệt độ CPU dài hạn. Một seed/partition và liên kết identity test chưa biết cũng giới hạn khả năng khái quát.

**Số liệu có thể dùng trong README/CV, kèm đúng phạm vi:**

- “Built an offline CPU container-code recognition pipeline (YOLOX-Nano + PP-OCRv4) with **85,45% exact match end-to-end on 385 human-verified test codes**; **89,61%** on GT crops.”
- “Selected E1 detector before test; achieved **0,6249 COCO AP50:95 / 0,9872 AP50** on 695 test images (759 GT boxes).”
- “Exported three models to ONNX FP32 and implemented track-based OCR caching; on a 2.678-frame OBS video, CLI processing rose **15,81→17,90 FPS** with **17,63% fewer OCR requests**. Video accuracy was not measured.”

## Trạng thái và tái lập

| Milestone | Trạng thái |
|---|---|
| M0 nguồn và dataset audit | Hoàn thành |
| M1 Detection dataset, E1/E2 và lựa chọn E1 | Hoàn thành |
| M2 OCR annotation, v1.2, T1/V2 và L8/Linewise | Hoàn thành trong phạm vi rút gọn đã chốt |
| M3 ISO, tracking, consensus; M3.5 ONNX CPU | Hoàn thành |
| M4 video/Streamlit; M4.1 track cache | Hoàn thành |
| **M5 final test và tổng hợp** | **Hoàn thành** |

CSV/JSON test (`data/analysis/final_evaluation/`; chỉ có trên máy có artifact) và SHA manifest là nguồn số liệu; không sửa file frozen. Script chấm M5 gốc và toàn bộ source thí nghiệm nằm trong archive ngoài project được ghi ở [README](../README.md). Muốn chạy lại phép test lịch sử cần khôi phục source và artifact theo cấu trúc cũ; project hiện hành chỉ giữ code phục vụ demo và regression inference. Preflight đã tái hiện 372/396 trên validation, M1 Detection TP/FP/FN test 748/32/11, 10/10 pipeline unit tests ở thời điểm M5 PASS. OCR test và E2E test chấm đủ 385 sample ID; input/output manifest, checkpoint và ONNX hash PASS. Không huấn luyện, thêm dữ liệu, dùng test để chọn cấu hình, commit hoặc push.

Sau cleanup cùng ngày, code inference nằm trong `container_vision/`, các model cuối nằm trong `models/` với SHA-256 giữ nguyên; lệnh demo ở [demo.md](demo.md). Source/doc/artifact thí nghiệm lịch sử chuyển nguyên vẹn sang archive ngoài project có manifest SHA. Clip đối chứng sau refactor cho cùng bbox, layout, OCR, ISO và track trên 35/35 frame, gồm 5 lượt OCR thật; dataset frozen và kết quả M5 không đổi.

**M5 kết thúc giai đoạn phát triển kỹ thuật của ContainerVision.**
