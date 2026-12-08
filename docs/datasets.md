# Dữ liệu frozen

Chỉ dùng PranW v7 và Dasad v1. ZIP gốc còn trong `data/raw/`; mọi dataset frozen còn trong `data/processed/`. Không sửa ảnh, bbox, split, transcript, eligibility hoặc fingerprint.

| Dataset | Train | Validation | Test | Fingerprint SHA-256 |
|---|---:|---:|---:|---|
| Detection v1.0 | 5.410 ảnh / 6.038 bbox | 695 / 755 | 695 / 759 | `18cbcc99e5ca466f512cf1233569f0f19ca5f2975f33e69d8da96299d0f58d55` |
| OCR v1.0 | 2.620 crop | 398 | 385 | `5b3e360f10a4946415c5ed2f4cce3c2491287c5d13ed6db8748e292b46282115` |
| OCR v1.1 | 2.620 crop | 396 | 385 | `cebb1f888b4288f1a07607ce9e8173bf18c235c262a87e7a9874c1669ce96ed4` |
| OCR v1.2 | 3.785 crop | 396 | 385 | `234bbea69684dc2e71b6417d612ce0ce292466a7748859917ea4129912f8a948` |

Detection v1.0 có 6.800 ảnh và 7.552 bbox. OCR v1.2 chỉ dùng crop thực có transcript do người dùng xác minh; validation/test giữ nguyên split M1. Mỗi thư mục frozen có manifest/fingerprint riêng. `scripts/detection_decisions.json` và `scripts/prepare_detection.py` giữ nguyên để tái lập Detection từ hai ZIP gốc.

ZIP PranW SHA-256: `fd088da838ab09e21cdb700c01b47d2bd906847f35cce3687d4c374d99053c8d`. ZIP Dasad SHA-256: `533d08024c584421ba7d24b3446f6b3b2930c84264f048e6c011bd751cabec6e`.

Quy trình annotation, leakage graph, review events, script training và audit chi tiết nằm trong archive ngoài project được nêu trong [README](../README.md). Các nhãn uncertain/partial/rejected không bị tự động đổi hoặc đưa vào OCR supervised. Kết quả test và giới hạn đánh giá ở [báo cáo M5](final_results.md).
