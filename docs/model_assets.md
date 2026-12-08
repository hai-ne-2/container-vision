# Model dùng cho inference

Bộ model local gồm **12 file, 193,616,855 byte** (184,65 MiB); xem `model_manifest.json` để kiểm tra máy mới. `models/` không nằm trong Git. Metadata khóa inference `scripts/ocr_inference_config.json` đã có trong Git (1.449 byte, SHA-256 `4d3bb452f6d47f493ee47c77806d5f813eccade753c7d22c1aeaa49d3cde5eb0`) và không cần đưa vào asset.

| File | Byte | SHA-256 |
|---|---:|---|
| `models/e1/best_ckpt.pth` | 7,580,634 | `01e3b287dd2de39be3fba37b27515c1553b0f837023aed569120be844bbd586b` |
| `models/e1/locked_detector.json` | 768 | `f70ce9dce8ae666747a60e6a783d1bb533b9f5e4934eefeaf8d77452a14ed85d` |
| `models/onnx/e1_fp32.onnx` | 3,687,984 | `0058e68dc55ee890d3a398a2d095a5e741c8f04924fb3829cca959b3e9252e7f` |
| `models/onnx/export_manifest.json` | 889 | `4dd0127746c681c8d492eedb507e17c17e610ad0af4f996c5135d0bf8ebdbb6c` |
| `models/onnx/t1_fp32.onnx` | 22,312,163 | `d43559df5efbde3e16ef1c28d5d378219a86eed3975d1216588860c62503d7bc` |
| `models/onnx/v2_fp32.onnx` | 22,314,035 | `89a302de22bb1982ecc494ced624f4e51d6f22a85058598715825d263b0d86ab` |
| `models/t1/best.json` | 538 | `842dcce7c0b454e7d1e4c5548533593172421897291d85efeb96cb6946501791` |
| `models/t1/best.pdparams` | 68,857,874 | `12e538f155de82b4864709e9aed1972ae6be80e3620015c32f7a8183ba3db3b6` |
| `models/t1/run_config.json` | 1,358 | `97d3e40e9c682779b6ca227c5a95ccee1117d69cb63ca692e33ed171939177bf` |
| `models/v2/best.json` | 537 | `a276b63365138807a30144d57c0ec383195068e17867e1399f92e2de1a58e453` |
| `models/v2/best.pdparams` | 68,857,874 | `1ecea5f5efca861d8e87db759c826941ffcea7c2d636072e542914dd361f6f8c` |
| `models/v2/run_config.json` | 2,201 | `e0efe79f268897253b368f55dfc4fe16a3f2adc0d0d15b2fe2dc1d10d7ce9d1c` |

Gói local đã chuẩn bị: `data/analysis/release/container-vision-models-v1.tar.gz` (181.105.147 byte, SHA-256 `15d57fdd222fa5d60ea1b313ec2dba75b523d2399110c181cc61629987bb9378`). Gói gồm `models/` và bản sao `model_manifest.json`; chưa upload. Sau khi giải nén, chạy `python scripts/verify_install.py`.

## Nguồn upstream và quyền phân phối

- YOLOX commit `6ddff4824372906469a7fae2dc3206c7aa4bbaee`; [source license Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE).
- PaddleOCR commit `40c56628fda416e1c8710eb19e4b260536902520`; [source license Apache-2.0](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE). Hai checkout được clone riêng; không nằm trong gói model.
- E1 được fine-tune từ pretrained YOLOX-Nano; T1/V2 từ pretrained PP-OCRv4. Giấy phép **riêng của file pretrained checkpoint** chưa được xác nhận trong archive nguồn. Kiểm tra điều khoản phát hành của chính checkpoint trước khi công bố các derivative weights/ONNX.
- ZIP [PranW v7](https://universe.roboflow.com/pranw/container-number-detection-wcunq/dataset/7) và [Dasad v1](https://universe.roboflow.com/dasad/container-number-pmov4-tvflz/dataset/1) ghi CC BY 4.0 trong metadata audit; trang PranW hiện cũng hiển thị CC BY 4.0, trang Dasad chưa truy cập được để đối chiếu lại. Nếu phát hành weights, ghi rõ nguồn dữ liệu, liên kết, license, thay đổi đã làm; xác minh lại điều khoản ở trang Dasad và các quyền đối với ảnh khi cần. Không kèm ảnh/dataset trong release.

Đề xuất tạo một GitHub Release chứa **một asset tar.gz** ở trên cùng SHA-256 và mô tả provenance, attribution, license. Chỉ xuất bản sau khi xác minh quyền phát hành các pretrained checkpoint và dữ liệu nguồn. README chỉ dẫn cách dùng asset thật sau khi được công bố, hiện không đặt link tải giả.
