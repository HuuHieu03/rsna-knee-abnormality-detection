# Kế hoạch Thực nghiệm & Ablation Study (6 Ngày)

> **Nguyên tắc:** Mỗi thí nghiệm chỉ thay đổi **1 yếu tố có kiểm soát** so với mốc trước đó. Sàng lọc nhanh trên **Fold 0** để tiết kiệm GPU Kaggle (30h/tuần/tài khoản), chỉ chạy **full 5-fold** cho 2–3 cấu hình tốt nhất.

---

## Quy ước chung
- **Metric chính:** `OOF Macro-AUC` trên tập **Gold Validation**.
- **Metric phụ:** `Per-class ROC AUC` cho đủ 12 nhãn.
- **Seed & Split:** Cố định `seed=42` và dùng chung `folds.csv`.
- **Tên file OOF:** `expXX_<short_name>_foldY.csv` (lưu vào dataset `rsna-knee-oof-preds`).

---

## Ma trận Thí nghiệm

| Exp ID | Tên thí nghiệm | Thay đổi so với mốc trước | Giả thuyết cần kiểm chứng |
| :--- | :--- | :--- | :--- |
| **Exp-00** | `baseline_mrnet` | **MRNet** (3 nhánh Sagittal + Coronal + Axial, `ResNet18/34d` + Global Max Pooling + Linear Head), train trên **Silver Labels** (từ Reports) và đánh giá trên **58 Gold Studies**. | Thiết lập mốc Macro-AUC đầu tiên theo đúng chuẩn y khoa MRNet, verify pipeline không leak/bug. |
| **Exp-01** | `mrnet_pooling_25d` | So sánh Global Max Pooling (MRNet gốc) vs **Attention Pooling** + đầu vào 2.5D (3 lát cắt liên tiếp = 3 kênh). | Attention Pooling giúp học trọng số lát cắt tổn thương tốt hơn Max Pooling; ngữ cảnh 2.5D giúp bắt rách dây chằng/sụn chêm. |
| **Exp-02** | `backbone_upgrade` | Nâng cấp backbone MRNet từ `ResNet18` lên `ConvNeXt-Tiny` / `EfficientNet-B0` (giữ nguyên 3-plane). | Đánh giá mức tăng Macro-AUC khi dùng backbone hiện đại trên cùng kiến trúc 3 mặt phẳng. |
| **Exp-03** | `weak_sup_refinement` | Cải thiện chất lượng **Silver Labels** (Regex/Keyword vs **LLM extraction**) & thử **Fine-tune** bước cuối trên tập Gold. | Nhãn yếu sạch hơn giúp giảm label noise và tăng độ nhạy ở các nhãn hiếm. |
| **Exp-04** | `loss_imbalance_aug` | So sánh `BCE` vs `Asymmetric Loss (ASL)` / `Focal Loss` + `Mixup` / MRI Augmentations. | Tăng ROC AUC cho các nhãn hiếm (`Fracture`, `Synovitis`, `MCL`). |
| **Exp-05** | `backbone_diversity` | Thử 1 họ kiến trúc khác (`EfficientNetV2` / `Swin` / `EVA-02`) hoặc 1 nhánh 3D nhẹ nếu còn quota GPU. | Đánh giá độ nhạy kiến trúc và tạo đa dạng cho ensemble. |
| **Exp-06** | `ensemble_tta_viz` | Blend / Rank-average OOF của top 2–3 mô hình + TTA + Error Analysis & Attention/Grad-CAM visualization. | Tối đa hóa Macro-AUC và hoàn thiện phân tích định tính cho Report. |

---

## Mốc thời gian (6 ngày)
- **Ngày 1:** Survey dữ liệu + `folds.csv` + Preprocess dataset.
- **Ngày 2:** `Exp-00` (Baseline) + Pipeline trích xuất & kiểm chứng `silver_labels`.
- **Ngày 3–4:** `Exp-01` $\rightarrow$ `Exp-05` (Ablation Study).
- **Ngày 5 (trước 12:00):** **Model Freeze** $\rightarrow$ Chiều Ngày 5 làm Ensemble, Error Analysis, xuất toàn bộ hình ảnh.
- **Ngày 6:** Viết & hoàn thiện Report + kiểm tra reproducibility.
