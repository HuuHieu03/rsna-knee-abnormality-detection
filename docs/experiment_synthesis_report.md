---
id: rsna-knee-experiment-synthesis-2026-12-21
title: Tổng hợp Kiến trúc, Kỹ thuật, Tiền xử lý Dữ liệu & Kết quả Thực nghiệm — RSNA Knee Abnormality Detection
date: 2026-12-21
author: Nguyễn Hữu Hiếu
status: complete
phase: Phase 4 - Iterative Modeling & Ensemble Synthesis
branch: main
tags: [rsna-knee, mri, weak-supervision, 2.5d-cnn, 3d-cnn, convnext, dinov2, ensemble, kaggle]
---

# Tổng hợp Thực nghiệm — RSNA Knee Abnormality Detection

Tài liệu này tổng hợp đầy đủ dữ liệu, quy trình tiền xử lý MRI, chiến lược xử lý nhãn yếu, kiến trúc, kỹ thuật và **toàn bộ kết quả chấm điểm chính thức trên Kaggle Leaderboard** (cập nhật hoàn tất sau khi toàn bộ bài nộp ngày `2026-12-21` hoàn thành).

---

## 1. Cấu trúc Dữ liệu Đầu vào & Bản chất Bài toán

- **Mục tiêu:** Từ dữ liệu chụp cộng hưởng từ (MRI) khớp gối của một bệnh nhân (`StudyInstanceUID`), dự đoán xác suất cho **12 bất thường nhị phân**: `ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`, `Medial OA`, `Lateral OA`, `PF OA`, `Effusion`, `Synovitis`, `Baker's`, `Contusion`, `Fracture`.
- **Thước đo đánh giá:** **Macro-averaged ROC AUC** (trung bình cộng ROC AUC của cả 12 nhãn, trọng số ngang nhau).
- **Quy mô tập Train (`train.csv`, `train_series.csv`):**
  - Tổng cộng **4,407 Studies** và **24,371 Series** (~5.5 series/study).
  - **Giám sát cực yếu (Extreme Weak Supervision):** chỉ có **58 ca Gold (1.3%)** có đủ 12 nhãn chuẩn do chuyên gia gán; **4,349 ca còn lại (98.7%)** để trống toàn bộ 12 cột nhãn (`NaN`) và chỉ có báo cáo chẩn đoán bằng văn bản (`Report`) đa ngôn ngữ (9 nhóm ngôn ngữ chính: Anh `1,475`, Tây Ban Nha `903`, Thổ Nhĩ Kỳ `756`, Croatia `398`, Hy Lạp `321`, Bulgaria `220`, Đức `203`, Pháp `119`, khác/Hà Lan `12`; độ dài trung vị ~129 từ).
  - **Tập Test:** chỉ cung cấp ảnh MRI DICOM và bảng `test_series.csv`, **không có văn bản `Report`**.

### Phân cấp dữ liệu MRI (`Study → Series → Slice → Tensor`)

| Tầng | Định danh | Nội dung thực tế |
| :--- | :--- | :--- |
| **1. Study** | `StudyInstanceUID` | 1 lần chụp MRI của 1 bệnh nhân (gối trái hoặc phải), chứa trung bình ~5.5 thư mục series. |
| **2. Series** | `SeriesInstanceUID` | 1 chuỗi quét liên tục theo một mặt phẳng (`Anatomical_Plane`: Sagittal / Coronal / Axial) và một chế độ xung (`Fluid_Sensitive` nhạy dịch hoặc `T1` cấu trúc xương; `Fat_Suppression`). Trung bình ~30 lát cắt/series. |
| **3. Slice** | `*.dcm` (DICOM) | Gồm **DICOM Header** (`ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing`, `Laterality`) và **Pixel Array** (ma trận ảnh xám 2D 12–16 bit, cỡ `256×256` đến `512×512`). |
| **4. Tensor** | `pixels.npy` + `mask.npy` | Khối ảnh chuẩn hóa kích thước cố định theo cơ chế **Slot** (`3-slot` hoặc `5-slot`) lưu dạng `uint8` để loại bỏ nút thắt đọc DICOM trực tiếp. |

---

## 2. Pipeline Tiền xử lý Dữ liệu & Lưu trữ Cache

Đọc DICOM trực tiếp trong lúc huấn luyện trên GPU mất ~19.2 giờ cho 10 epoch; do đó toàn bộ dữ liệu ảnh được tiền xử lý trước 1 lần bằng **CPU Kaggle (0 giờ GPU)** thành cache `.npy`.

### So sánh hai pipeline tiền xử lý đã thử nghiệm

| Đặc điểm | Pipeline A: `3-slot` (`04_preprocess_mrnet_cpu`) | Pipeline B: `5-slot` chuẩn `howsyourknee` (`10_hyk_preprocess_5slot_cpu`) |
| :--- | :--- | :--- |
| **Cấu trúc ngăn (Slots)** | 3 ngăn theo mặt phẳng: `Sagittal (16)`, `Coronal (16)`, `Axial (16)` — ưu tiên `Fluid_Sensitive`, **bỏ qua hoàn toàn xung T1**. | 5 ngăn tách mặt phẳng × xung: `SAG_FLUID (15)`, `SAG_T1 (12)`, `COR_FLUID (12)`, `COR_T1 (9)`, `AX_FLUID (15)` (bỏ `AX_T1` do chỉ có ở ~19% ca). |
| **Tổng lát cắt / Kích thước** | `48` lát × `224×224` (`uint8`, ~10.6 GB, 4,407 file rời). | **`63` lát** × `224×224` (`uint8`, ~13.9 GB, `pixels.npy` + `mask.npy` + `studies.json`). |
| **Sắp xếp thứ tự lát cắt** | Sắp xếp theo tên file `*.dcm`. | Sắp xếp chính xác theo tọa độ không gian 3D (`ImagePositionPatient` chiếu lên pháp tuyến mặt phẳng). |
| **Crop & Căn chỉnh giải phẫu** | Resize toàn ảnh gốc về `224×224`. | Cắt bỏ `5%` rìa hai đầu, **crop tâm `160mm × 160mm`** theo `PixelSpacing`, rồi resize `224×224`. |
| **Chuẩn hóa trái/phải (`Laterality`)** | Không xử lý. | Nếu header ghi gối phải (`R`): lật ảnh Coronal/Axial và đảo chiều stack Sagittal về quy chuẩn gối trái (`L`) để nhất quán `Medial` ↔ `Lateral`. |
| **Xử lý chuỗi bị thiếu** | Điền ma trận `0`. | Điền ma trận `0` kèm vector **`slot_mask` (5 bit)** để mô hình bỏ qua slot trống khi pooling. |
| **Chuẩn hóa cường độ sáng** | Phân vị `1% – 99%` trên từng lát cắt → `[0, 1]` → `uint8`. | Phân vị `1% – 99%` trên toàn bộ các lát đã lấy mẫu của series → `uint8`, chuẩn hóa `(x/255 - 0.45) / 0.225`. |
| **Tối ưu đọc I/O khi train** | Đọc file rời từng study (~6m/epoch). | Từ `Exp-05/06`: **Preload tuần tự toàn bộ `13.9 GB` vào RAM (~55–65 giây)** thay vì random mmap (~90 phút ở Epoch 1). |

---

## 3. Chiến lược Xử lý Nhãn Yếu, Hiệu chuẩn & `site_bias`

### 3.1. Kiểm định nguồn nhãn yếu trên 58 ca chuẩn vàng (`Gold-58`)

| Nguồn nhãn sinh từ 4,349 báo cáo | Macro-AUC (Gold-58) | Ghi chú |
| :--- | :---: | :--- |
| Regex v1 (từ khóa cơ bản) | `0.6358` | Mù với báo cáo ngoài tiếng Anh, dễ nhầm câu phủ định. |
| Regex v2 (tách mệnh đề + cửa sổ phủ định) | `0.6971` | Cải thiện tiếng Anh nhưng vẫn thất bại trên 8 ngôn ngữ còn lại. |
| LLM đọc mù trực tiếp 58 ca Gold (Antigravity) | `0.8936` | Hiểu ngữ cảnh đa ngôn ngữ và mức độ nặng/nhẹ. |
| **LLM công khai (`llm_labels_v4_blend.csv`) — Đang dùng** | **`0.8927`** | Tương đương mức đọc trực tiếp, phủ đủ 4,349 ca train. |

### 3.2. Kỹ thuật hiệu chuẩn nhãn & khử lệch bệnh viện

1. **Basic Unaddressed Calibration (`Exp-02`, `Exp-03`, `Exp-04`):**
   - Trong `llm_labels_v4_blend.csv`, bệnh lý không được nhắc tới trong báo cáo mang giá trị `0.5`. Thực tế lâm sàng cho thấy "không nhắc tới" gần như đồng nghĩa với âm tính (~5–6% dương tính thật).
   - Map `0.5 → 0.05` với trọng số loss `w = 0.50` (riêng `Synovitis` hay bị bỏ sót nên map `0.5 → 0.10`, `w = 0.25`).
2. **Full-Range Expert-Rate Calibration (`Exp-05`, `Exp-06` — leakage-free, không fit trên Gold-58):**
   - Ánh xạ trơn toàn dải nhãn LLM về thang xác suất dương tính của chuyên gia `[0.05, 0.85]`:
     - Âm tính rõ (`≤ 0.05`) → `0.05` (`w = 1.00`)
     - Không đề cập (`= 0.50`) → `0.06` (`w = 0.50`; `Synovitis`: `0.10`, `w = 0.25`)
     - Nghi ngờ thấp (`0.05..0.50`) → tuyến tính `[0.08, 0.33]` (`w = 0.75`)
     - Nhẹ / cận ngưỡng (`0.50..0.95`) → tuyến tính `[0.33, 0.78]` (`w = 0.85`)
     - Dương tính rõ (`≥ 0.95`) → `0.85` (`w = 1.00`)
3. **Training-only Hospital/Language Offset (`site_bias`, `Exp-02`..`Exp-06`):**
   - Phân nhóm 4,407 báo cáo thành **9 nhóm ngôn ngữ/nguồn bệnh viện** (`en, es, tr, hr, el, bg, de, fr, other`).
   - Khi huấn luyện: $\text{logit}_{\text{train}} = f_{\theta}(x) + b_{\text{site}, t}$ với `site_bias = nn.Embedding(9, 12)` khởi tạo bằng `0` để hấp thụ thói quen ghi nhận khác nhau giữa các bệnh viện.
   - Khi đánh giá (`Gold-58`) và dự đoán test: **bỏ hoàn toàn `site_bias`**, chỉ giữ tín hiệu ảnh thuần $f_{\theta}(x)$.

---

## 4. Chi tiết Kiến trúc & Kỹ thuật của Từng Lần Chạy

### 4.1. Mạch tiến hóa Thực nghiệm (Concept → Thực hiện → Kết quả)

1. **Kiểm định Nguồn Nhãn Yếu (`Silver v1` → `Silver v2` → `LLM`):**
   - **Concept:** 98.7% tập train không có nhãn chuẩn mà chỉ có `Report` đa ngôn ngữ; cần kiểm chứng liệu trích xuất bằng luật/Regex có đủ chất lượng hay bắt buộc phải dùng LLM.
   - **Thực hiện:** Đánh giá trực tiếp trên 58 ca Gold (`03_extract_silver_labels` + blinded test LLM) qua 3 cấp độ: Regex v1 (từ khóa cơ bản), Regex v2 (tách mệnh đề + cửa sổ phủ định), và LLM đa ngôn ngữ (`llm_labels_v4_blend.csv`).
   - **Kết quả:** Regex v1 `0.6358` → Regex v2 `0.6971` (vẫn mù 8 ngôn ngữ ngoài tiếng Anh) → **LLM `0.8927` / `0.8936`**. Chốt sử dụng nhãn LLM làm nguồn nhãn gốc cho toàn bộ các mô hình ảnh.
2. **`Sanity Check` — Untrained MRNet (`07`):**
   - **Concept:** Xác lập mức sàn ngẫu nhiên trước huấn luyện để loại trừ rò rỉ dữ liệu hoặc lỗi hàm chấm điểm.
   - **Thực hiện:** Đánh giá `MRNet` ở Epoch 0 (trọng số ImageNet + head ngẫu nhiên) trên 58 ca Gold.
   - **Kết quả:** Gold-58 = **`0.4818`** (~0.50 ngẫu nhiên), xác nhận pipeline đánh giá sạch.
3. **`Exp-00` — `MRNet Baseline` (`05`, `08`):**
   - **Concept:** Xây dựng baseline theo triết lý bài báo **MRNet (Bien et al., 2018)** — mỗi mặt phẳng giải phẫu (`Sagittal / Coronal / Axial`) dùng một encoder riêng để chuyên biệt hóa đặc trưng, sau đó dùng `MaxPool` chọn lát cắt mang tín hiệu bất thường rõ nhất.
   - **Thực hiện:** Thay AlexNet gốc (`61M` tham số) bằng **3 nhánh `ResNet18` (2D)** (`11.7M`, có skip connection + BatchNorm) trên cache **3-slot** (`16` lát/mặt phẳng), nối 3 vector `512` → `Linear(1536, 12)`, huấn luyện BCE trên `llm_labels_v4`.
   - **Kết quả:** Gold-58 = **`0.8679`** | **Public `0.870` | Private `0.860`**; rất mạnh ở `Effusion (0.938)`, `Contusion (0.917)`, `Fracture (0.864)`.
4. **`Exp-01` — `HYK-3s Adapted` (`06`, `09`):**
   - **Concept:** Kiểm chứng việc thay 3 nhánh 2D bằng **1 backbone hiện đại dùng chung (`EfficientNetV2-S`) dạng 2.5D** + `Mean+Max` pooling trên cùng dữ liệu 3-slot.
   - **Thực hiện:** Chạy `EfficientNetV2-S` shared trên 3-slot, áp dụng **Random Horizontal Flip** như ảnh tự nhiên, chưa dùng calibration hay `site_bias`.
   - **Kết quả:** Suy giảm mạnh xuống Gold-58 = **`0.8289`** | **Public `0.834` | Private `0.817`** (`MCL` rớt xuống `0.7324`). **Bài học:** lật ngang ảnh MRI gối đảo ngược `Medial ↔ Lateral`, phá hỏng trực tiếp nhãn giải phẫu.
5. **`Exp-02` — `HYK-Full` (`11`, `12`):**
   - **Concept:** Kiểm chứng giả thuyết cốt lõi của repo `kain205/howsyourknee`: **tiền xử lý chuẩn giải phẫu (5-slot + `Laterality`) và khử nhiễu báo cáo bệnh viện (`Calibration` + `site_bias`) quan trọng hơn đổi backbone**.
   - **Thực hiện:** Giữ nguyên backbone `EfficientNetV2-S`, chuyển toàn bộ tiền xử lý sang **5-slot gốc (`src/howsyourknee/preprocess.py`: tách `Fluid` và `T1`, sort 3D, crop `160mm`, chuẩn hóa `Laterality`)**, **bỏ H-flip**, hiệu chuẩn `0.5 → 0.05`, và thêm training-only `site_bias` (9 nhóm ngôn ngữ).
   - **Kết quả:** Gold-58 = **`0.8488`** (`MCL` nhảy `+0.161` lên `0.8934`) | **Public `0.880` (+0.046) | Private `0.857` (+0.040)**.
6. **`Exp-03` — `MRNet-v2` (`15`):**
   - **Concept:** Lai ghép điểm mạnh của `Exp-00` (**3 nhánh encoder riêng cho 3 mặt phẳng**) với điểm mạnh của `Exp-02` (**dữ liệu 5-slot 2.5D + `Laterality` + Calibration + `site_bias`**).
   - **Thực hiện:** 3 nhánh `ResNet34` riêng cho Sagittal (9 nhóm Fluid+T1), Coronal (7 nhóm Fluid+T1), Axial (5 nhóm Fluid) + `Mean+Max` pooling → `Linear(3072, 12)`.
   - **Kết quả:** Gold-58 = **`0.8550`** — dẫn đầu đơn lẻ ở `Medial Meniscus (0.917)`, `MCL (0.916)`, `Baker's (0.987)`, `Synovitis (0.783)`.
7. **`Exp-04` — `3D ResNet-18` (`16`, `18`):**
   - **Concept:** Các mô hình 2D/2.5D chỉ nhìn từng cụm lát rời rạc nên dễ bỏ lỡ cấu trúc chạy xiên liên tục theo chiều sâu (như dây chằng `ACL`). Thử **3D CNN thuần (`Conv3D`)** để quét xuyên toàn bộ thể tích từng slot.
   - **Thực hiện:** Đóng gói 5 slot thành 5 khối 3D `(12×112×112)` qua `r3d_18` (pretrained Kinetics-400) + `slot_embed` + `slot_mask` + `site_bias`.
   - **Kết quả:** Gold-58 = **`0.8352`** | **Public `0.859` | Private `0.840`**. Đúng giả thuyết: đứng **#1 toàn bảng ở `ACL (0.9436)`**, nhưng giảm độ sắc nét ở `Fracture (0.724)` do độ phân giải `112×112`.
8. **`Exp-05` — `ConvNeXt-Small in22k` (`19`, `22`):**
   - **Concept:** Khắc phục đồng thời 3 nút thắt của `HYK-Full`: (a) thay `mean_slots` bằng **`Concat + Mask`** để đầu phân loại gán trọng số riêng từng mặt phẳng/xung cho từng bệnh; (b) nâng cấp backbone **`ConvNeXt-Small` (pretrained ImageNet-22k)**; (c) nâng cấp **Expert-Rate Calibration toàn dải `[0.05, 0.85]`** + Differential LR + preload RAM tuần tự (`65.5s`).
   - **Thực hiện:** `convnext_small.fb_in22k_ft_in1k` + `Mean+Max` mỗi slot + `Concat + Mask` (`7,685` chiều) + `LayerNorm` + `site_bias`.
   - **Kết quả:** Gold-58 = **`0.8571`** (#1 trong mọi model 5-slot đơn lẻ; **#1 toàn bảng ở cả 3 bệnh thoái hóa `Medial OA 0.969`, `Lateral OA 0.850`, `PF OA 0.854`**) | **Public `0.868` | Private `0.856`**.
9. **`Exp-06` — `DINOv2 ViT-S/14` (`20`, `23`):**
   - **Concept:** Mở rộng sang họ kiến trúc thứ 4 (**Vision Transformer tự giám sát `DINOv2`**) để kiểm tra khả năng bổ trợ của biểu diễn self-supervised cho CNN.
   - **Thực hiện:** `vit_small_patch14_dinov2` (`[CLS || mean_patch]`) trên cùng cấu hình `Concat + Mask`, Expert-Rate Calibration và `site_bias`, fine-tune toàn bộ 12 block.
   - **Kết quả:** Gold-58 = **`0.7010`** | **Public `0.729` | Private `0.689`** (underfit nặng do ViT thiếu *spatial inductive bias* khi fine-tune full không warmup trên tập nhỏ có nhãn yếu) → chủ động loại khỏi Ensemble.
10. **`Ens-4` (`17`) & `Ens-5` (`21`) — Late Fusion Đa Kiến trúc:**
    - **Concept:** Vì 5 mô hình tốt nhất thuộc các họ kiến trúc khác nhau và mỗi mô hình dẫn đầu một nhóm bệnh lý riêng, trộn xác suất sau `sigmoid` (*Weighted Probability Averaging*) vừa triệt tiêu sai số riêng lẻ vừa tránh lệch thang logit giữa các mô hình có/không calibration.
    - **Thực hiện:** `Ens-4` (`0.25 MRNet + 0.30 HYK-Full + 0.30 MRNet-v2 + 0.15 3D-R18`) và `Ens-5` (`0.22 MRNet + 0.22 HYK-Full + 0.22 MRNet-v2 + 0.12 3D-R18 + 0.22 ConvNeXt-S`).
    - **Kết quả:** `Ens-4` đạt **Gold-58 `0.8925` | Public `0.902` | Private `0.885`**; **`Ens-5`** lập kỷ lục tự train **Gold-58 `0.8945`** (vượt cả nhãn thầy LLM `0.8927`) | **Public `0.902` | Private `0.886`**.
11. **`SOTA Ref` — Tái lập `kain205/howsyourknee` Rank 38 (`14`):**
    - **Concept:** Tái lập nguyên bản giải pháp Rank 38/6,425 làm mốc trần đối chứng (*Upper Bound*) để định lượng chính xác khoảng cách còn lại của hệ tự train.
    - **Thực hiện:** Tải 9 checkpoint (`6× ConvNeXt-S in12k + 3× ConvNeXt-B CLIP`), xác thực `sha256`, chạy pipeline anchored `288px` (`OrthoFoundation`).
    - **Kết quả:** **Public `0.965` | Private `0.954`** (khớp 100% README tác giả).

### 4.2. Bảng đối chiếu Cấu hình Kỹ thuật

| ID | Tên mô hình | Input & Tiền xử lý | Kiến trúc & Cơ chế Pooling / Fusion | Kỹ thuật Train & Augmentation |
| :--- | :--- | :--- | :--- | :--- |
| **Sanity** | `MRNet Untrained` (`07`) | 3-slot (`48×224×224`) | 3 nhánh `ResNet18` (Epoch 0, chưa train) | Kiểm tra baseline ngẫu nhiên (~0.50). |
| **`Exp-00`** | `MRNet Baseline` (`05`, `08`) | 3-slot (`16` lát × 3 mặt phẳng, lặp 3 kênh RGB) | **MRNet-style** (thay AlexNet gốc bằng **3 nhánh `ResNet18` 2D** riêng biệt) + `MaxPool` theo lát + concat `3×512` → `Linear(1536, 12)`. | BCE trên `llm_labels_v4`, không calibration, không `site_bias`, 63m T4 (Best Ep4). |
| **`Exp-01`** | `HYK-3s Adapted` (`06`, `09`) | 3-slot (`16` lát × 3 mặt phẳng) | Shared **`EfficientNetV2-S`** (2.5D) + `Mean+Max` pooling. | BCE thô, **có Random Horizontal Flip (lỗi giải phẫu)**, không `site_bias`, `bs=4, accum=2`, 98m T4 (Best Ep2). |
| **`Exp-02`** | `HYK-Full` (`11`, `12`) | **5-slot gốc** (`21` nhóm × 3 lát 2.5D, `224×224`) | Shared **`EfficientNetV2-S`** + `slot_embed(5)` + **Masked Mean Pooling** qua 5 slot → `Linear(1280, 12)`. | **Bỏ H-flip**, Basic Calibration (`0.5→0.05`), Weighted BCE + `site_bias`, `bs=4, accum=4`, 164m T4 (Best Ep7). |
| **`Exp-03`** | `MRNet-v2` (`15`) | **5-slot gốc** (`21` nhóm 2.5D: 9 Sag, 7 Cor, 5 Ax) | **3 nhánh `ResNet34` 2.5D** riêng cho Sag/Cor/Ax + **`Mean+Max` pooling** mỗi mặt phẳng → `Linear(3072, 12)`. | Bỏ H-flip, brightness/contrast jitter, Basic Calibration, Weighted BCE + `site_bias`, Best Ep10. |
| **`Exp-04`** | `3D-R18` (`16`, `18`) | **5-slot 3D volume** (`5 × 12 × 112 × 112`) | **`r3d_18` (3D ResNet-18, `Conv3D` pretrained Kinetics-400)** + `slot_embed(5)` + `slot_mask` + concat `5×512` → `Linear(2560, 12)`. | Bỏ H-flip, Basic Calibration, Weighted BCE + `site_bias`, Best Ep11. |
| **`Exp-05`** | `ConvNeXt-S` (`19`, `22`) | **5-slot gốc** (`21` nhóm 2.5D, `224×224`) | **`convnext_small.fb_in22k_ft_in1k`** (`timm`, drop_path `0.2`) + `Mean+Max` mỗi slot + `slot_embed` + **`Concat + Mask` (`7685` chiều)** + `LayerNorm`. | **Expert-Rate Calibration `[0.05, 0.85]`**, `site_bias`, **Differential LR** (`enc 5e-5, head 1e-3, site 5e-3`), Cosine LR, intensity + Gaussian noise, RAM preload `65.5s`, `bs=2, accum=8`, Best Ep7. |
| **`Exp-06`** | `DINOv2-S` (`20`, `23`) | **5-slot gốc** (`21` nhóm 2.5D, `224×224`) | **`vit_small_patch14_dinov2.lvd142m`** (`[CLS \|\| mean_patch]` = `768`) + `Mean+Max` + **`Concat + Mask` (`7685` chiều)** + `LayerNorm`. | Expert-Rate Calibration, `site_bias`, Differential LR (`enc 3e-5, head 1e-3, site 5e-3`), RAM preload `55.3s`, `bs=4, accum=4`, Best Ep7 (underfit do fine-tune full ViT không warmup trên tập nhỏ). |
| **`Ens-4`** | `Ensemble 4-Arch` (`17`) | 3-slot + 5-slot (2.5D & 3D) trong 1 pass | Late Fusion (Weighted Probability Averaging sau `sigmoid`): `0.25 MRNet + 0.30 HYK-Full + 0.30 MRNet-v2 + 0.15 3D-R18`. | Không train thêm; bỏ `site_bias` ở inference. |
| **`Ens-5`** | `Ensemble 5-Arch` (`21`) | 3-slot + 5-slot (2.5D & 3D) trong 1 pass | Late Fusion (loại `DINOv2-S`): **`0.22 MRNet + 0.22 HYK-Full + 0.22 MRNet-v2 + 0.12 3D-R18 + 0.22 ConvNeXt-S`**. | Không train thêm; đạt Gold-58 cao nhất (`0.8945`), **vượt cả nhãn LLM gốc (`0.8927`)**. |
| **SOTA Ref** | `HYK Compact` (`14`) | Anchored `288px` crop `256` (`3.5mm` slabs, `OrthoFoundation` anchor) | Tái lập chính thức `kain205/howsyourknee` (Rank 38/6,425): `6× ConvNeXt-S in12k` + `3× ConvNeXt-B CLIP` (sha256 verified), `0.5 σ(mean_S) + 0.5 σ(mean_B)`. | Dùng nhãn 2 LLM (stevenleehans + GPT-6 Luna) + Image Teachers + 29-site offset + gold-in + external fastMRI (3/9 ckpt). |

---

## 5. Bảng Tổng hợp Kết quả Thực nghiệm

### 5.1. Tiến trình Điểm số (Gold-58 nội bộ vs Kaggle Leaderboard)

| Mô hình / Thực nghiệm | Gold-58 Macro-AUC | Kaggle Public LB | Kaggle Private LB | Trạng thái |
| :--- | :---: | :---: | :---: | :--- |
| `MRNet Untrained` (Epoch 0) | `0.4818` | — | — | Hoàn tất |
| `Exp-06` `DINOv2-S` (ViT, underfit) | `0.7010` | `0.729` | `0.689` | Hoàn tất |
| `Exp-01` `HYK-3s` (3-slot, có H-flip) | `0.8289` | `0.834` | `0.817` | Hoàn tất |
| `Exp-04` `3D-R18` (5-slot 3D `112×112`) | `0.8352` | `0.859` | `0.840` | Hoàn tất |
| `Exp-00` `MRNet Baseline` (3-slot `ResNet18`) | `0.8679` | `0.870` | `0.860` | Hoàn tất |
| `Exp-02` `HYK-Full` (5-slot `EffNetV2-S` + `site_bias`) | `0.8488` | `0.880` | `0.857` | Hoàn tất |
| `Exp-03` `MRNet-v2` (5-slot `ResNet34` 2.5D) | `0.8550` | — | — | Hoàn tất (trong Ensemble) |
| `Exp-05` `ConvNeXt-S` (5-slot Concat + Expert-Rate Cal) | `0.8571` | `0.868` | `0.856` | Hoàn tất |
| **`Ens-4` (4 kiến trúc tự train)** | **`0.8925`** | **`0.902`** | **`0.885`** | **Hoàn tất (vượt mốc 0.90 Public)** |
| **`Ens-5` (5 kiến trúc tự train — thêm `ConvNeXt-S`)** | **`0.8945`** | **`0.902`** | **`0.886`** | **Kỷ lục tự train cao nhất (Private +0.001)** |
| *SOTA Reference (`kain205/howsyourknee` 9-ckpt)* | — | *`0.965`* | *`0.954`* | *Đối chứng tái lập thành công* |

*(Tương quan thứ hạng giữa `Gold-58` nội bộ và `Kaggle Private LB` trên toàn bộ 8 mốc chấm điểm đạt gần như đơn điệu tuyệt đối: `0.7010→0.689`, `0.8289→0.817`, `0.8352→0.840`, `0.8488→0.857`, `0.8571→0.856`, `0.8679→0.860`, `0.8925→0.885`, `0.8945→0.886`.)*

### 5.2. Phân tích chi tiết Per-class ROC AUC trên 58 ca Gold

| Nhãn bệnh (12 lớp) | `MRNet` | `HYK-Full` | `MRNet-v2` | `3D-R18` | `ConvNeXt-S` | `DINOv2-S` | `Ens-4` | **`Ens-5`** | Model đơn mạnh nhất |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ACL** | 0.9081 | 0.8799 | 0.9167 | **0.9436** | 0.9087 | 0.7396 | 0.9375 | 0.9350 | `3D-R18` |
| **MCL** | 0.8481 | 0.8934 | **0.9161** | 0.9048 | 0.7959 | 0.6259 | **0.9615** | 0.9456 | `MRNet-v2` |
| **Medial Meniscus** | 0.8281 | 0.8462 | **0.9171** | 0.8089 | 0.8558 | 0.7380 | 0.9099 | **0.9183** | `MRNet-v2` |
| **Lateral Meniscus** | **0.8323** | 0.7093 | 0.7155 | 0.7702 | 0.7385 | 0.5720 | 0.7826 | **0.7826** | `MRNet` |
| **Medial OA** | 0.9349 | 0.9488 | 0.9457 | 0.9581 | **0.9690** | 0.8783 | 0.9643 | **0.9721** | `ConvNeXt-S` |
| **Lateral OA** | 0.8279 | 0.8104 | 0.8037 | 0.7756 | **0.8501** | 0.5861 | 0.8337 | **0.8395** | `ConvNeXt-S` |
| **PF OA** | 0.8172 | 0.7902 | 0.8301 | 0.8417 | **0.8539** | 0.7104 | 0.8314 | **0.8430** | `ConvNeXt-S` |
| **Effusion** | **0.9379** | 0.8714 | 0.8323 | 0.8155 | 0.8882 | 0.8584 | 0.9441 | **0.9553** | `MRNet` |
| **Synovitis** | 0.7467 | 0.7467 | **0.7832** | 0.7151 | 0.7587 | 0.6959 | 0.7682 | **0.7742** | `MRNet-v2` |
| **Baker's** | 0.9529 | 0.9620 | **0.9873** | 0.9420 | 0.9674 | 0.7482 | 0.9891 | **0.9928** | `MRNet-v2` |
| **Contusion** | **0.9170** | 0.9143 | 0.8570 | 0.8232 | 0.8731 | 0.6883 | **0.9366** | 0.9231 | `MRNet` |
| **Fracture** | **0.8639** | 0.8125 | 0.7556 | 0.7236 | 0.8264 | 0.5715 | **0.8514** | **0.8514** | `MRNet` |
| **MACRO-AUC** | **0.8679** | **0.8488** | **0.8550** | **0.8352** | **0.8571** | **0.7010** | **0.8925** | **0.8945** | **Ensemble vượt mọi model đơn** |

---

## 6. Các Phát hiện Kỹ thuật Chính & Hạn chế

1. **Tính toàn vẹn giải phẫu quan trọng hơn độ phức tạp kiến trúc:**
   - So sánh `Exp-01 (0.834 / 0.817)` → `Exp-02 (0.880 / 0.857)` cho thấy việc chuyển sang **5-slot gốc + chuẩn hóa Laterality + bỏ Random Horizontal Flip + Label Calibration + `site_bias`** mang lại **+0.046 Public / +0.040 Private** trên cùng backbone `EfficientNetV2-S`.
2. **Bổ trợ rõ rệt giữa các họ kiến trúc (Architectural Diversity):**
   - `3D-R18` dẫn đầu ở cấu trúc 3D chạy xiên (`ACL 0.9436`), `ConvNeXt-S` dẫn đầu toàn bộ nhóm thoái hóa sụn khớp (`Medial OA 0.9690`, `Lateral OA 0.8501`, `PF OA 0.8539`), `MRNet-v2` dẫn đầu ở `MCL / Medial Meniscus / Synovitis / Baker's`, còn `MRNet` 3-slot giữ lợi thế ở `Effusion / Contusion / Fracture / Lateral Meniscus`.
   - Ghép 5 kiến trúc (`Ens-5`) đạt **`0.8945`** trên Gold-58 — **vượt cả độ chính xác của nhãn thầy LLM (`0.8927`)**, chứng minh học biểu diễn ảnh MRI có thể khử một phần nhiễu báo cáo.
3. **Thất bại có ý nghĩa của `DINOv2-S` (`Gold-58 0.7010` | `Public 0.729` | `Private 0.689`):**
   - Vision Transformer không có thiên kiến không gian cục bộ (*inductive bias*), khi fine-tune toàn bộ 12 block không warmup trên tập dữ liệu nhỏ (4,349 ca) có nhãn yếu nhiễu đã bị underfit nặng (khớp hoàn toàn giữa local `0.7010` và Private LB `0.689`). Việc loại `DINOv2-S` khỏi Ensemble giúp giữ ổn định điểm (`0.8945` so với `0.8885`).
4. **Khoảng cách với SOTA Rank 38 (`0.902 / 0.886` vs `0.965 / 0.954`):**
   - Khoảng cách ~`0.06` chủ yếu đến từ 3 yếu tố nằm ngoài phạm vi tài nguyên hiện tại: (a) bộ nhãn đa nguồn kết hợp **GPT-6 Luna chấm theo rubric** + **Image-Teacher OOF** (`+0.033`), (b) **29-site hospital offset** tinh hơn 9 nhóm ngôn ngữ (`+0.006`), và (c) **knee-anchor crop `288px`** + **fastMRI external data** + huấn luyện trên cả 4,407 ca (`gold-in`).
