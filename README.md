# RSNA Knee Abnormality Detection — Final Project

Dự án cuối kỳ (6 ngày) phân tích, thực nghiệm và viết báo cáo cho bài toán **RSNA Knee Abnormality Detection** trên nền tảng **Kaggle**.

## 1. Mục tiêu bài toán
- **Task:** Multi-label classification dự đoán xác suất cho **12 bất thường khớp gối** ở mức study:
  - *Ligaments & Menisci:* `ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`
  - *Osteoarthritis:* `Medial OA`, `Lateral OA`, `PF OA`
  - *Fluid / Inflammation:* `Effusion`, `Synovitis`, `Baker's`
  - *Bone:* `Contusion`, `Fracture`
- **Evaluation Metric:** **Macro-averaged ROC AUC** trên cả 12 nhãn.
- **Đặc thù:** Dữ liệu MRI 3D đa mặt phẳng (Sagittal, Coronal, Axial) & đa chuỗi xung; tập train có tỷ lệ lớn các ca chỉ có radiology report (weak supervision), trong khi test/inference chỉ có ảnh DICOM.

## 2. Cấu trúc Repository
```text
├── README.md
├── .gitignore                 # Bỏ qua my_workspace/, data/, weights, cache
├── requirements.txt           # Thư viện bổ sung cho Kaggle environment
├── configs/                   # Cấu hình YAML cho từng experiment
├── docs/                      # Kế hoạch survey dữ liệu, kế hoạch thực nghiệm & experiment log
├── notebooks/                 # Kaggle Notebooks theo thứ tự pipeline (01 -> 07)
├── src/                       # Code lõi dùng chung (import vào Kaggle Notebooks)
├── worklogs/                  # Nhật ký làm việc của cả nhóm (TEMPLATE, README, folder từng thành viên)
├── report/                    # Tài liệu báo cáo & hình ảnh minh họa (figures/)
└── my_workspace/              # [LOCAL ONLY - GITIGNORED] Không gian cá nhân (logs, history, plans, progress)
```

## 3. Quy trình làm việc trên Kaggle
1. **Dữ liệu dùng chung (Private Kaggle Datasets):**
   - `rsna-knee-meta-folds`: chứa `folds.csv`, metadata DICOM đã làm sạch, và `silver_labels.parquet`.
   - `rsna-knee-preprocessed-25d`: ảnh/volume đã resize & chuẩn hóa để tăng tốc train.
   - `rsna-knee-oof-preds`: nơi lưu file `expXX_oof.csv` của các thành viên để ensemble.
2. **Quy ước Git:**
   - Không commit dữ liệu thô, model weights hoặc thư mục `my_workspace/`.
   - Mỗi lần chạy thí nghiệm xong phải cập nhật kết quả vào `docs/experiment_log.csv` và ghi nhận vào `worklogs/<ten_thanh_vien>/`.
   - Dùng chung `seed=42` và chung file `folds.csv` cho mọi thử nghiệm.

## 4. Kết quả Thực nghiệm hiện tại (Cập nhật 2026-12-17)

### A. Weak Supervision (Trích xuất nhãn từ `Report` trên 58 Gold Studies)
| Phiên bản | Phương pháp | Gold-58 Macro-AUC |
| :--- | :--- | :---: |
| Silver v1 | Regex / Từ khóa cơ bản | `0.6358` |
| Silver v2 | Clause-level + Negation Window + Đa ngôn ngữ (0 GPU) | `0.6971` |
| LLM (Antigravity / `stevenleehans v4_blend`) | LLM đọc hiểu đa ngôn ngữ | **`0.8936` / `0.8927`** |

### B. Mô hình Ảnh MRI (Đánh giá thuần ảnh, không dùng `Report`)
| Exp ID | Mô hình & Pipeline | Local Gold-58 | **Kaggle Public LB** | **Kaggle Private LB** |
| :--- | :--- | :---: | :---: | :---: |
| Sanity | Untrained MRNet (Epoch 0, ImageNet + random head) | `0.4818` | — | — |
| **Exp-00** | **MRNet Baseline** (`ResNet18` 3 nhánh + Max Pool, 3-slot) | `0.8679` | **`0.870`** | **`0.860`** |
| **Exp-01** | **HYK-3s (rút gọn)** (`EffNetV2-S` shared, 3-slot, chưa hiệu chỉnh) | `0.8289` | `0.834` | `0.817` |
| **Exp-02** | **HYK-Full (repo gốc)** (5-slot gốc + Laterality + Label Cal + `site_bias`) | `0.8488` | **`0.880`** | **`0.857`** |
| Blend | Ensemble (`0.4 MRNet + 0.6 HYK-Full`) | **`0.8790`** | *(chưa nộp)* | *(chưa nộp)* |
| **SOTA Ref** | **`kain205/howsyourknee` Compact Ensemble 9 ckpts** (tái lập nguyên bản) | — | **`0.965`** | **`0.954`** |

## 5. Tài liệu quan trọng
- Kế hoạch & kết quả Survey dữ liệu: [docs/data_survey_plan.md](docs/data_survey_plan.md)
- Kế hoạch Thực nghiệm & Ablation: [docs/experiment_plan.md](docs/experiment_plan.md)
- Nhật ký thực nghiệm: [docs/experiment_log.csv](docs/experiment_log.csv)
- Hướng dẫn viết Worklog nhóm: [worklogs/README.md](worklogs/README.md)
