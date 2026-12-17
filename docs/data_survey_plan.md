# Kế hoạch Survey Dữ liệu (Data Survey / EDA Plan)

> **Mục tiêu:** Hiểu cấu trúc dữ liệu RSNA Knee Abnormality Detection trên `/kaggle/input/` trong **Ngày 1**, chốt các quyết định tiền xử lý/chia fold, và xuất bộ biểu đồ đưa thẳng vào mục EDA của Report.

---

## Checklist Survey

### 1. Cấu trúc & Quy mô (`/kaggle/input/`)
- [ ] Liệt kê toàn bộ file trong `/kaggle/input/rsna-knee-abnormality-detection/` và dung lượng thực tế.
- [ ] Đếm số lượng `StudyInstanceUID`, `PatientID` (nếu có), `SeriesInstanceUID`, và tổng số file DICOM.
- [ ] Phân loại các nhóm dữ liệu trong `train.csv`:
  - Số ca có **Gold labels** (nhãn chuyên gia).
  - Số ca chỉ có **Radiology Report** (text-only / weak labels).
  - Số ca thiếu dữ liệu hoặc bị lỗi.
- **Quyết định cần chốt:** Chiến lược cache dữ liệu (pre-resize toàn bộ hay lọc series) & khóa `GroupKFold` theo `PatientID`/`StudyInstanceUID`.

### 2. Phân tích 12 Nhãn mục tiêu & Mất cân bằng
- [ ] Tính tỷ lệ dương tính (positive rate) của cả 12 nhãn:
  `ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`, `Medial OA`, `Lateral OA`, `PF OA`, `Effusion`, `Synovitis`, `Baker's`, `Contusion`, `Fracture`.
- [ ] Xác định các nhãn hiếm (< 5%) — đây là nút thắt ảnh hưởng trực tiếp tới **Macro-AUC**.
- [ ] Vẽ ma trận tương quan / đồng xuất hiện (**Co-occurrence heatmap**) giữa 12 nhãn (ví dụ: `ACL` ↔ `Medial Meniscus` ↔ `Contusion`).
- **Quyết định cần chốt:** Tạo `folds.csv` bằng `MultilabelStratifiedGroupKFold` (5 folds, `seed=42`).

### 3. Phân tích Radiology Reports (Weak Supervision)
- [ ] Kiểm tra tỷ lệ study có cột `Report`, phân bố độ dài (số từ/ký tự), và phân bố **ngôn ngữ**.
- [ ] Trên tập giao giữa Gold labels và Report: đánh giá mức độ khớp thông tin để làm benchmark kiểm chứng bộ trích xuất *silver labels*.
- **Quyết định cần chốt:** Chọn mô hình NLP/LLM đa ngôn ngữ để trích xuất *silver labels* (xác suất mềm).

### 4. Phân tích Ảnh MRI & DICOM Metadata
- [ ] Thống kê phân bố mặt phẳng (**Sagittal, Coronal, Axial**) và chuỗi xung (**T1, T2, PD, STIR / Fat-sat**) trên mỗi study.
- [ ] Thống kê số lát cắt/series (min, p5, median, p95, max) và kích thước ảnh (`Rows x Cols`).
- [ ] Kiểm tra các trường hợp bất thường: DICOM lỗi đọc, thiếu `ImagePositionPatient`, khác hướng quét (`ImageOrientationPatient`), dải giá trị pixel (min/max/percentile).
- **Quyết định cần chốt:** Luật chọn series đại diện, số lát cắt lấy mẫu `K`, cách chuẩn hóa cường độ (percentile clipping + z-score) và kích thước resize chuẩn.

---

## Biểu đồ cần xuất cho Report (`report/figures/eda_*`)
1. `eda_label_distribution.png` — Tần suất & tỷ lệ dương tính 12 nhãn.
2. `eda_label_cooccurrence.png` — Heatmap đồng xuất hiện 12 nhãn.
3. `eda_plane_sequence_stats.png` — Phân bố mặt phẳng & chuỗi xung trên các studies.
4. `eda_slice_count_hist.png` — Phân bố số lát cắt mỗi series & ví dụ lát cắt MRI theo 3 mặt phẳng.

---

## Kết quả Survey thực tế trên Kaggle (Hoàn tất 2026-12-16)
- **Quy mô:** `train.csv` gồm **4,407 studies** (14 cột), `train_series.csv` gồm **24,371 series** (5 cột: `StudyInstanceUID`, `SeriesInstanceUID`, `Fluid_Sensitive`, `Fat_Suppression`, `Anatomical_Plane`), `test.csv` công khai mẫu có 3 studies / 15 series.
- **Nguồn giám sát:** Chỉ **58 studies (1.3%)** có Gold Labels + Report; **4,349 studies (98.7%)** chỉ có Report (12 cột nhãn là `NaN`). 100% tập train đều có `Report`.
- **Phân bố 12 nhãn (Gold n=58):** Cao nhất là `Effusion` (`60.3%`), `Synovitis` (`46.5%`), `Medial Meniscus` (`44.8%`), `ACL` (`41.4%`); thấp nhất là `MCL` (`15.5%`), `Lateral OA` (`19.0%`), `Baker's` (`20.7%`).
- **Tương quan nổi bật:** Nhóm thoái hóa đi cùng nhau (`Baker's ↔ Medial OA: 0.48`, `Medial OA ↔ Medial Meniscus: 0.42`, `Synovitis ↔ Effusion: 0.40`); nhóm chấn thương cấp (`ACL ↔ Contusion: 0.38`, `Contusion ↔ Fracture: 0.33`).
- **Radiology Reports:** Trung vị **129 từ**, viết bằng **đa ngôn ngữ** (Anh, Tây Ban Nha, Thổ Nhĩ Kỳ, Croatia, Hy Lạp, Bulgaria, Đức, Hà Lan, Pháp...).
- **Hình ảnh & Biểu đồ đã xuất tại `report/figures/`:**
  - `eda_supervision_breakdown.png`, `eda_label_distribution.png`, `eda_label_cooccurrence.png`, `eda_report_length.png`, `eda_series_metadata.png`, `eda_sample_mri_slices.png`.
