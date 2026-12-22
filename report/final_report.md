---
id: rsna-knee-final-report-2026-12-22
title: Phát hiện Đa Bất thường Khớp gối trên Ảnh MRI 3D dưới Điều kiện Giám sát Yếu — RSNA Knee Abnormality Detection
date: 2026-12-22
author: Nguyễn Hữu Hiếu
status: draft_complete
phase: Phase 5 - Final Project Report
branch: main
tags: [rsna-knee, medical-imaging, mri, weak-supervision, mrnet, 2.5d-cnn, 3d-cnn, convnext, dinov2, ensemble]
---

# Phát hiện Đa Bất thường Khớp gối trên Ảnh MRI 3D dưới Điều kiện Giám sát Yếu (RSNA Knee Abnormality Detection)

- **Tác giả:** Nguyễn Hữu Hiếu (`HuuHieu03` / `tomandjerry223`)
- **Nền tảng thực nghiệm:** Kaggle Notebooks (CPU Pre-caching & Tesla T4 GPU)
- **Mã nguồn & Nhật ký thực nghiệm:** [github.com/HuuHieu03/rsna-knee-abnormality-detection](https://github.com/HuuHieu03/rsna-knee-abnormality-detection)

---

## 1. Tóm tắt (Executive Summary)

Bài toán **RSNA Knee Abnormality Detection** yêu cầu xây dựng hệ thống thị giác máy tính dự đoán đồng thời xác suất của **12 bất thường khớp gối** từ ảnh chụp cộng hưởng từ (MRI) đa mặt phẳng, đánh giá bằng **Macro-averaged ROC AUC**. Thách thức cốt lõi nằm ở tình trạng **giám sát cực yếu (extreme weak supervision)**: trong 4,407 ca huấn luyện, chỉ có **58 ca (1.3%)** mang nhãn chuẩn chuyên gia (`Gold`), trong khi **4,349 ca (98.7%)** chỉ có báo cáo chẩn đoán đa ngôn ngữ bằng văn bản (`Report`), còn tập kiểm thử ẩn hoàn toàn không có văn bản.

Qua quá trình khảo sát dữ liệu, thiết kế pipeline tiền xử lý không gian 3D theo cơ chế **5-slot**, kiểm định nguồn nhãn yếu đa ngôn ngữ, hiệu chuẩn xác suất theo tỷ lệ chuyên gia (*Expert-Rate Calibration*), khử lệch bệnh viện bằng *training-only hospital offset* (`site_bias`), và huấn luyện 6 mô hình thuộc 4 họ kiến trúc khác nhau (`2D Multi-plane CNN`, `2.5D CNN/ConvNeXt`, `3D CNN`, `Vision Transformer`), hệ thống đạt được các kết quả chính sau:

1. **Tác động của làm sạch nhãn yếu:** Chuyển từ trích xuất Regex v1 (`0.6358`) → Regex v2 (`0.6971`) → nhãn LLM đa ngôn ngữ (`0.8927` trên Gold-58) là điều kiện tiên quyết để huấn luyện mô hình ảnh.
2. **Tác động của tính toàn vẹn giải phẫu:** Trên cùng backbone `EfficientNetV2-S`, việc bỏ phép lật ngang (*Horizontal Flip* làm đảo nhãn `Medial ↔ Lateral`), chuyển từ `3-slot` sang `5-slot` chuẩn hóa `Laterality`, thêm hiệu chuẩn nhãn và `site_bias` giúp điểm Kaggle tăng **+0.046 Public / +0.040 Private** (`0.834 / 0.817` → `0.880 / 0.857`).
3. **Sức mạnh của đa dạng kiến trúc (`Ens-5`):** Tổ hợp Late Fusion 5 mô hình tự huấn luyện (`MRNet` + `HYK-Full` + `MRNet-v2` + `3D-R18` + `ConvNeXt-S`, loại bỏ `DINOv2-S` bị underfit) đạt **Gold-58 = `0.8945`** (vượt cả độ chính xác nhãn thầy LLM `0.8927`) và đạt **Kaggle Public `0.902` | Private `0.886`** (`+0.032 Public / +0.026 Private` so với MRNet baseline `0.870 / 0.860`).
4. **Độ tin cậy của thước đo nội bộ:** Trên 8 mốc đánh giá có cặp điểm đầy đủ, tương quan giữa `Gold-58` nội bộ và `Kaggle Private LB` đạt mức cực chặt (**Pearson $r = 0.993$, Spearman $\rho = 0.976$**).
5. **Đối chứng SOTA Upper Bound:** Tái lập thành công nguyên bản giải pháp Rank 38/6,425 (`kain205/howsyourknee`, 9 checkpoints, kiểm chứng `sha256`) đạt chính xác **Public `0.965` | Private `0.954`**, từ đó bóc tách định lượng nguyên nhân khoảng cách `~0.06` còn lại.

---

## 2. Đặt vấn đề & Khảo sát Dữ liệu (Problem Formulation & EDA)

### 2.1. Định nghĩa bài toán và Thước đo đánh giá

Cho một ca chụp MRI khớp gối $x_i$ (`StudyInstanceUID`), mô hình cần dự đoán vector xác suất $\hat{p}_i \in [0, 1]^{12}$ tương ứng với $C = 12$ bất thường nhị phân thuộc 4 nhóm giải phẫu:

- **Dây chằng & Sụn chêm:** `ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`
- **Thoái hóa khớp (Osteoarthritis):** `Medial OA`, `Lateral OA`, `PF OA`
- **Dịch & Viêm khớp:** `Effusion`, `Synovitis`, `Baker's`
- **Tổn thương xương:** `Contusion`, `Fracture`

Thước đo chính thức là **Macro-averaged ROC AUC**:

$$\text{Macro-AUC} = \frac{1}{C} \sum_{t=1}^{C} \text{ROC-AUC}\big(y_{:, t},\, \hat{p}_{:, t}\big), \qquad C = 12$$

Vì Macro-AUC đánh giá thứ tự xếp hạng xác suất độc lập trên từng lớp và lấy trung bình đều, các tổn thương hiếm hoặc khó phân biệt (như `Synovitis`, `Lateral Meniscus`, `Fracture`) có trọng số ngang bằng với các tổn thương phổ biến (`Effusion`, `Medial Meniscus`).

### 2.2. Cấu trúc phân cấp dữ liệu MRI (`Study → Series → Slice → Tensor`)

Khác với ảnh tự nhiên 2D thông thường, dữ liệu đầu vào của mỗi bệnh nhân có cấu trúc phân cấp 4 tầng:

1. **Study (`StudyInstanceUID`):** 1 lần chụp của 1 bệnh nhân, chứa trung bình **5.53 series** (`24,371 series / 4,407 studies` ở tập train).
2. **Series (`SeriesInstanceUID`):** 1 chuỗi quét liên tục theo 1 mặt phẳng (`Anatomical_Plane`: Sagittal, Coronal, Axial) và 1 chế độ tương phản (`Fluid_Sensitive` nhạy dịch hoặc `T1` cấu trúc xương; `Fat_Suppression`). Trung bình ~30 lát cắt/series.
3. **Slice (`*.dcm`):** mỗi file DICOM chứa **Header kỹ thuật** (`ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing`, `Laterality`) và **Pixel Array** (ma trận ảnh xám 2D 12–16 bit, kích thước phổ biến `256×256` đến `512×512`, thang cường độ sáng không cố định giữa các máy chụp).
4. **Tensor (`pixels.npy` + `mask.npy`):** khối dữ liệu sau tiền xử lý chuẩn hóa về kích thước cố định theo cơ chế **Slot**.

![Minh họa lát cắt MRI khớp gối đa mặt phẳng trong tập RSNA](figures/eda_sample_mri_slices.png)
*Hình 1: Ảnh lát cắt MRI khớp gối thực tế trích từ dữ liệu DICOM RSNA trên các mặt phẳng giải phẫu (Sagittal, Coronal, Axial) và các chế độ xung khác nhau.*

### 2.3. Các phát hiện chính từ Khảo sát Dữ liệu (EDA)

Phân tích toàn bộ `train.csv` (4,407 dòng) và `train_series.csv` (24,371 dòng) trên Kaggle CPU (`01_eda_metadata_reports`) cho thấy 4 đặc trưng quyết định kiến trúc giải pháp:

1. **Mất cân bằng nguồn giám sát cực đoan:** Chỉ `58 / 4,407` ca (1.3%) có nhãn chuẩn `Gold`; `4,349` ca (98.7%) có toàn bộ 12 cột nhãn bằng `NaN` và chỉ đi kèm `Report`. Do đó, toàn bộ 58 ca Gold được giữ cố định làm **tập kiểm định chuẩn (Gold-58 Validation)**, tuyệt đối không dùng để fit tham số mô hình hay tham số hiệu chuẩn.
2. **Đa ngôn ngữ và khác biệt bệnh viện trong `Report`:** Báo cáo trải rộng trên **9 nhóm ngôn ngữ** (`en: 1,475`, `es: 903`, `tr: 756`, `hr: 398`, `el: 321`, `bg: 220`, `de: 203`, `fr: 119`, `other/nl: 12`), độ dài trung vị ~129 từ. Các bệnh viện/quốc gia có ngưỡng ghi nhận bệnh lý rất khác nhau (ví dụ tỷ lệ gọi dương tính `Lateral OA` chênh lệch lớn giữa báo cáo Croatia và Bulgaria).
3. **Mất cân bằng lớp và đồng xuất hiện giải phẫu:** `Effusion` và `Medial Meniscus` xuất hiện với tần suất cao, trong khi `Fracture`, `MCL`, `Lateral OA` hiếm hơn đáng kể. Các cặp tổn thương có tương quan sinh học mạnh (ví dụ `ACL` ↔ `Contusion` / `Effusion`; `Medial OA` ↔ `Medial Meniscus`).
4. **Độ phủ chuỗi chụp không đồng nhất:** Không phải ca nào cũng chụp đủ mọi chuỗi (ví dụ `Coronal T1` vắng mặt ở ~23% ca, `Axial T1` chỉ xuất hiện ở ~19% ca), đòi hỏi cơ chế xử lý chuỗi khuyết bằng mặt nạ (`slot_mask`).

![Phân bố nguồn giám sát Gold vs Report-only](figures/eda_supervision_breakdown.png)
*Hình 2: Tỷ lệ cực thấp của nhãn chuẩn chuyên gia (1.3% Gold) so với dữ liệu chỉ có báo cáo văn bản (98.7% Report-only).*

![Phân bố 12 nhãn bệnh lý trên 58 ca Gold](figures/eda_label_distribution.png)
*Hình 3: Tần suất dương tính của 12 bất thường khớp gối trên tập chuẩn vàng Gold-58.*

![Ma trận đồng xuất hiện giữa 12 bất thường khớp gối](figures/eda_label_cooccurrence.png)
*Hình 4: Ma trận đồng xuất hiện (co-occurrence) phản ánh mối liên hệ cơ chế chấn thương và thoái hóa khớp gối.*

![Thống kê metadata chuỗi chụp MRI và độ dài báo cáo](figures/eda_series_metadata.png)
*Hình 5: Phân bố số lượng series mỗi study, mặt phẳng giải phẫu và chế độ xung Fluid-Sensitive / Fat-Suppression trong `train_series.csv`.*

![Phân bố độ dài báo cáo chẩn đoán y khoa](figures/eda_report_length.png)
*Hình 6: Phân bố độ dài (số từ) của báo cáo chẩn đoán đa ngôn ngữ trong tập huấn luyện.*

---

## 3. Phương pháp & Kiến trúc Hệ thống (Methodology)

### 3.1. Tổng quan luồng xử lý End-to-End

```mermaid
flowchart LR
    A["DICOM Study\n(~5.5 Series, ~30 Slices/Series)"] --> B["5-Slot Preprocess (CPU Cache)\n3D Sort + 160mm Crop + Laterality\n+ 1-99% Norm -> (63, 224, 224)"]
    C["4,349 Multilingual Reports"] --> D["LLM Weak Labels (v4_blend)\nGold-58 AUC = 0.8927"]
    D --> E["Expert-Rate Calibration [0.05, 0.85]\n+ 9-Site Language Groups"]
    B --> F["5 Diverse Architectures\nMRNet (2D) | HYK-Full (2.5D)\nMRNet-v2 (2.5D) | 3D-R18 (3D)\nConvNeXt-S (2.5D Concat)"]
    E --> G["Weighted BCE Loss\n+ Training-only site_bias"]
    F --> G
    F --> H["Inference (site_bias DROPPED)\nLate Fusion Weighted Prob Avg\nEns-5 -> 12 Probabilities"]
```

### 3.2. Tiền xử lý MRI theo cơ chế 5-Slot và Tối ưu I/O

Thử nghiệm đo thời gian cho thấy đọc DICOM trực tiếp lúc train trên GPU mất ~19.2 giờ/10 epoch. Do đó toàn bộ 4,407 studies được tiền xử lý 1 lần trên Kaggle CPU (0 giờ GPU) thành cache `uint8`.

Để chuẩn hóa số lượng series thay đổi giữa các bệnh nhân về cấu trúc tensor cố định, hai cấu hình slot được so sánh trực tiếp:

| Thành phần tiền xử lý | Cấu hình `3-slot` (`Exp-00`, `Exp-01`) | Cấu hình `5-slot` chuẩn `howsyourknee` (`Exp-02`..`Exp-06`) |
| :--- | :--- | :--- |
| **Danh sách Slot & Ngân sách lát** | `Sagittal (16)`, `Coronal (16)`, `Axial (16)` — tổng 48 lát (bỏ toàn bộ T1). | `SAG_FLUID (15)`, `SAG_T1 (12)`, `COR_FLUID (12)`, `COR_T1 (9)`, `AX_FLUID (15)` — tổng **63 lát** (21 khung 2.5D × 3 lát kề). |
| **Sắp xếp không gian** | Theo tên file `*.dcm`. | Chiếu tọa độ 3D `ImagePositionPatient` lên vector pháp tuyến mặt phẳng. |
| **Crop giải phẫu** | Resize trực tiếp toàn ảnh về `224×224`. | Cắt 5% rìa hai đầu, **crop tâm `160mm × 160mm`** theo `PixelSpacing`, resize `224×224`. |
| **Chuẩn hóa trái/phải (`Laterality`)** | Không xử lý. | Khi gối phải (`R`): lật ảnh Coronal/Axial và đảo thứ tự stack Sagittal về quy chuẩn gối trái (`L`). |
| **Xử lý chuỗi thiếu** | Ma trận `0`. | Ma trận `0` kèm vector **`slot_mask` $\in \{0, 1\}^5$**. |
| **Chuẩn hóa độ sáng & Tối ưu I/O** | Phân vị `1%–99%` mỗi lát (`10.6 GB` file rời). | Phân vị `1%–99%` toàn series (`13.9 GB` `pixels.npy`); ở `Exp-05/06` áp dụng **preload tuần tự vào 29.6 GB RAM trong 55–65s** (giảm từ ~90 phút random-seek mmap ở Epoch 1). |

### 3.3. Xử lý nhãn yếu, Hiệu chuẩn theo Tỷ lệ Chuyên gia & `site_bias`

Kiểm định trên 58 ca Gold chứng minh nhãn Regex thuần thất bại nặng do rào cản đa ngôn ngữ (`Regex v1: 0.6358`, `Regex v2: 0.6971`), trong khi nhãn trích xuất bằng LLM đạt `0.8936` (đọc mù trực tiếp) và `0.8927` (`llm_labels_v4_blend.csv`). Toàn bộ thực nghiệm huấn luyện sử dụng `llm_labels_v4_blend.csv` kết hợp hai cơ chế khử nhiễu:

1. **Hiệu chuẩn nhãn toàn dải (*Expert-Rate Calibration*, leakage-free):** Trong báo cáo lâm sàng, giá trị `0.5` biểu thị "không đề cập" — thực tế chỉ dương tính ở ~5–6% ca chuyên gia; đồng thời báo cáo dương tính cứng `1.0` cũng có ~15% ca nhẹ dưới ngưỡng chấm điểm RSNA. Ở `Exp-05/06`, nhãn thô $r_{i,t} \in [0, 1]$ được ánh xạ cố định (không fit trên Gold-58) sang cặp mục tiêu mềm $y^{\text{cal}}_{i,t} \in [0.05, 0.85]$ và trọng số tin cậy $w_{i,t} \in [0.25, 1.0]$:
   - $r_{i,t} \le 0.05 \Rightarrow y^{\text{cal}} = 0.05,\, w = 1.00$
   - $|r_{i,t} - 0.5| < 10^{-4} \Rightarrow y^{\text{cal}} = 0.06,\, w = 0.50$ (riêng `Synovitis`: $y^{\text{cal}} = 0.10,\, w = 0.25$)
   - $0.05 < r_{i,t} < 0.50 \Rightarrow y^{\text{cal}} \in (0.08, 0.33),\, w = 0.75$ (nội suy tuyến tính)
   - $0.50 < r_{i,t} < 0.95 \Rightarrow y^{\text{cal}} \in (0.33, 0.78),\, w = 0.85$ (nội suy tuyến tính)
   - $r_{i,t} \ge 0.95 \Rightarrow y^{\text{cal}} = 0.85,\, w = 1.00$

2. **Training-only Hospital/Language Offset (`site_bias`):** Mô hình hóa xác suất ghi nhận trong báo cáo như tổng của tín hiệu ảnh MRI $f_\theta(x_i)_t$ và độ lệch thói quen báo cáo $b_{s(i),t}$ của nhóm ngôn ngữ/bệnh viện $s(i) \in \{1,\dots,9\}$:

$$\Pr\big(y^{\text{report}}_{i,t} = 1 \mid x_i\big) = \sigma\Big(f_\theta(x_i)_t + b_{s(i),t}\Big), \qquad \hat{p}^{\text{test}}_{i,t} = \sigma\big(f_\theta(x_i)_t\big)$$

Hàm mất mát **Weighted Binary Cross-Entropy** tối ưu trong quá trình huấn luyện là:

$$\mathcal{L}(\theta, b) = \frac{\sum_{i=1}^{B} \sum_{t=1}^{12} w_{i,t}\,\text{BCE}\!\left(\sigma\big(f_\theta(x_i)_t + b_{s(i),t}\big),\, y^{\text{cal}}_{i,t}\right)}{\sum_{i=1}^{B} \sum_{t=1}^{12} w_{i,t}}$$

Khi đánh giá trên Gold-58 và suy luận tập test, toàn bộ tham số $b_{s,t}$ bị **loại bỏ hoàn toàn**, buộc trọng số ảnh $f_\theta$ học biểu diễn giải phẫu bất biến với bệnh viện.

### 3.4. Thiết kế các Họ Kiến trúc & Cơ chế Late Fusion

```mermaid
flowchart TD
    subgraph M1["Exp-00: MRNet-Style 2D (3-Slot)"]
        A1["Sag (16x3) -> ResNet18 -> MaxPool (512)"]
        A2["Cor (16x3) -> ResNet18 -> MaxPool (512)"]
        A3["Ax  (16x3) -> ResNet18 -> MaxPool (512)"]
        A1 & A2 & A3 --> A4["Concat (1536) -> Linear(12)"]
    end

    subgraph M2["Exp-05: ConvNeXt-S 2.5D Concat (5-Slot)"]
        B1["21 Groups (3 adj slices, 224x224)\n-> Shared ConvNeXt-Small in22k (768)"]
        B1 --> B2["Per-Slot Mean+Max Pool (1536)\n+ slot_embed * slot_mask"]
        B2 --> B3["Concat 5 Slots + 5-bit Mask (7685)\n-> LayerNorm -> Dropout -> Linear(12)"]
    end

    subgraph M3["Exp-04: True 3D CNN (5-Slot Volume)"]
        C1["5 Volumes (12x112x112)\n-> Shared r3d_18 Conv3D (512)"]
        C1 --> C2["(+ slot_embed) * slot_mask"]
        C2 --> C3["Concat 5 Slots (2560) -> Linear(12)"]
    end
```

Các họ kiến trúc triển khai gồm:
- **`Exp-00` MRNet Baseline & `Exp-03` MRNet-v2:** Giữ triết lý 3 nhánh mặt phẳng tách biệt của MRNet gốc (Bien et al., 2018), nhưng hiện đại hóa backbone từ AlexNet (`61M` tham số, dễ overfit) sang **`ResNet18` (`11.7M`)** và **`ResNet34` (2.5D + `Mean+Max` pooling)** tận dụng kết nối tắt (*skip connection*) $y = F(x) + x$ giúp truyền gradient ổn định và giữ chi tiết tổn thương mảnh.
- **`Exp-01` HYK-3s & `Exp-02` HYK-Full:** Backbone `EfficientNetV2-S` dùng chung qua các khung 2.5D; `Exp-02` nâng lên 5-slot, thêm `slot_embed`, Masked Mean Pooling và `site_bias`, đồng thời loại bỏ Horizontal Flip.
- **`Exp-04` 3D ResNet-18 (`r3d_18`):** Mô hình tích chập 3 chiều thuần (`Conv3D` pretrained Kinetics-400) quét đồng thời mặt phẳng $(H, W)$ và chiều xuyên lát $D$ trên 5 khối `(12×112×112)` để nắm bắt cấu trúc giải phẫu 3D chạy xiên như dây chằng `ACL`.
- **`Exp-05` ConvNeXt-Small (`in22k`):** Nâng cấp kiến trúc gộp từ `mean_slots` sang **`Concat + Mask` (`7,685` chiều)** kết hợp `Mean+Max` pooling trên từng slot, cho phép đầu phân loại gán trọng số riêng biệt theo từng cặp (bệnh lý × mặt phẳng/xung), huấn luyện bằng **Differential LR** (`encoder 5e-5`, `head 1e-3`, `site_bias 5e-3`).
- **`Exp-06` DINOv2 ViT-S/14:** Vision Transformer tự giám sát (`[CLS || mean_patch] = 768`), huấn luyện trên cùng thiết lập `Concat + Mask` và Expert-Rate Calibration.
- **Tổ hợp `Ens-5` (Late Fusion):** Do các mô hình có thang logit khác nhau (có/không calibration và `site_bias`), các đầu ra được đưa qua hàm `sigmoid` về miền xác suất $[0, 1]$ trước khi trộn tuyến tính:

$$\hat{p}_{\text{Ens-5}} = 0.22\,p_{\text{MRNet}} + 0.22\,p_{\text{HYK-Full}} + 0.22\,p_{\text{MRNet-v2}} + 0.12\,p_{\text{3D-R18}} + 0.22\,p_{\text{ConvNeXt-S}}$$

---

## 4. Kết quả Thực nghiệm & Phân tích Ablation (Experiments & Results)

### 4.1. Mạch tiến hóa Thực nghiệm (Concept → Thực hiện → Kết quả)

Toàn bộ các lần chạy được thiết kế theo chuỗi kiểm chứng giả thuyết nối tiếp nhau, trong đó mỗi thử nghiệm mới giải quyết trực tiếp điểm nghẽn phát hiện từ thử nghiệm trước:

1. **Kiểm định nguồn nhãn yếu (`Silver v1 → v2 → LLM`):** Kiểm tra giả thuyết liệu Regex có đủ thay thế LLM trên báo cáo đa ngôn ngữ. Kết quả trên 58 ca Gold (`Regex v1: 0.6358` → `Regex v2: 0.6971` → `LLM: 0.8927 / 0.8936`) khẳng định bắt buộc phải dùng nhãn LLM làm gốc huấn luyện.
2. **`Sanity Check` — Untrained MRNet (`07`):** Đo mức sàn Epoch 0 trước khi train (`0.4818` trên Gold-58), xác nhận pipeline đánh giá không rò rỉ dữ liệu.
3. **`Exp-00` — `MRNet Baseline` (`05`, `08`):** Hiện đại hóa triết lý 3 nhánh mặt phẳng tách biệt của MRNet (Bien et al., 2018) bằng 3 nhánh `ResNet18` (2D) + `MaxPool` trên cache 3-slot. Đạt mốc chuẩn cao **`0.8679` Gold-58 | `0.870 Public` | `0.860 Private`**.
4. **`Exp-01` — `HYK-3s Adapted` (`06`, `09`):** Thử chuyển sang 1 backbone 2.5D dùng chung (`EfficientNetV2-S`) trên cùng cache 3-slot và thêm Random Horizontal Flip. Điểm tụt xuống **`0.8289` Gold-58 | `0.834 Public` | `0.817 Private`** (`MCL` giảm mạnh xuống `0.7324`), phát hiện lỗi giải phẫu nghiêm trọng do lật ngang đảo `Medial ↔ Lateral`.
5. **`Exp-02` — `HYK-Full` (`11`, `12`):** Giữ nguyên backbone `EfficientNetV2-S`, chuyển sang tiền xử lý **5-slot gốc từ repo `kain205/howsyourknee` (`src/howsyourknee/preprocess.py`)**, bỏ Horizontal Flip, thêm hiệu chuẩn `0.5 → 0.05` và `site_bias` 9 nhóm ngôn ngữ. Điểm bật tăng **`+0.046 Public / +0.040 Private`** lên **`0.880 / 0.857`** (`MCL` phục hồi `+0.161` lên `0.8934`), chứng minh tính toàn vẹn giải phẫu là đòn bẩy quan trọng nhất.
6. **`Exp-03` — `MRNet-v2` (`15`):** Lai ghép thiết kế 3 nhánh riêng theo mặt phẳng (`3× ResNet34 2.5D` + `Mean+Max`) với dữ liệu 5-slot, Calibration và `site_bias`. Đạt **`0.8550` Gold-58**, đứng #1 đơn lẻ ở `Medial Meniscus (0.917)`, `MCL (0.916)`, `Baker's (0.987)` và `Synovitis (0.783)`.
7. **`Exp-04` — `3D ResNet-18` (`16`, `18`):** Kiểm chứng giả thuyết tích chập 3 chiều (`r3d_18`, `5×12×112×112`) nắm bắt tốt cấu trúc giải phẫu chạy xiên liên tục. Đạt **`0.8352` Gold-58 | `0.859 Public` | `0.840 Private`** và đứng **#1 toàn bảng ở `ACL (0.9436)`**, dù chịu thiệt ở `Fracture (0.724)` do độ phân giải `112×112`.
8. **`Exp-05` — `ConvNeXt-Small in22k` (`19`, `22`):** Khắc phục nút thắt `mean_slots` của `HYK-Full` bằng **`Concat + Mask` (`7,685` chiều)**, nâng cấp backbone `ConvNeXt-Small` (pretrained ImageNet-22k), áp dụng **Expert-Rate Calibration toàn dải `[0.05, 0.85]`**, Differential LR và preload tuần tự 13.9 GB vào RAM (`65.5s`). Đạt **`0.8571` Gold-58** (#1 trong các model 5-slot đơn lẻ; dẫn đầu cả 3 nhóm `OA`) | **`0.868 Public` | `0.856 Private`**.
9. **`Exp-06` — `DINOv2 ViT-S/14` (`20`, `23`):** Kiểm chứng họ kiến trúc thứ 4 (Vision Transformer tự giám sát) trên cùng thiết lập `Concat + Mask`. Kết quả **`0.7010` Gold-58 | `0.729 Public` | `0.689 Private`** cho thấy ViT bị underfit khi fine-tune toàn bộ 12 block không warmup trên tập nhỏ có nhãn yếu → chủ động loại khỏi Ensemble.
10. **`Ens-4` (`17`) & `Ens-5` (`21`) — Late Fusion Đa Kiến trúc:** Trộn xác suất sau `sigmoid` để khai thác tính bổ trợ giữa các họ kiến trúc mà không bị lệch thang logit. `Ens-4` đạt **`0.8925` Gold-58 | `0.902 Public` | `0.885 Private`**; bổ sung `ConvNeXt-S` vào **`Ens-5`** lập kỷ lục tự train **`0.8945` Gold-58** (vượt cả nhãn thầy LLM `0.8927`) | **`0.902 Public` | `0.886 Private`**.
11. **`SOTA Ref` (`14`):** Tái lập nguyên bản 9 checkpoint (`sha256` verified) của `kain205/howsyourknee` đạt **`0.965 Public` | `0.954 Private`**, thiết lập mốc trần định lượng cho phần phân tích khoảng cách ở Mục 5.3.

### 4.2. Tiến trình điểm số trên Gold-58 và Kaggle Leaderboard

| ID | Mô hình & Cấu hình chính | Gold-58 AUC | Kaggle Public LB | Kaggle Private LB | Nhận xét chính |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Sanity | `MRNet Untrained` (Epoch 0) | `0.4818` | — | — | Kiểm chứng mức ngẫu nhiên trước train. |
| `Exp-06` | `DINOv2-S` (ViT, 5-slot Concat) | `0.7010` | `0.729` | `0.689` | Underfit khi fine-tune full ViT không warmup trên tập nhỏ. |
| `Exp-01` | `HYK-3s` (`EffNetV2-S`, 3-slot, **có H-flip**) | `0.8289` | `0.834` | `0.817` | Bị suy giảm nặng do lật ngang đảo `Medial ↔ Lateral`. |
| `Exp-04` | `3D-R18` (`r3d_18`, 5-slot `112×112` + `site_bias`) | `0.8352` | `0.859` | `0.840` | Dẫn đầu đơn lẻ ở `ACL (0.9436)`; giới hạn độ phân giải `112px`. |
| `Exp-00` | `MRNet Baseline` (3× `ResNet18`, 3-slot) | `0.8679` | `0.870` | `0.860` | Baseline 3 nhánh rất mạnh và ổn định trên Private LB. |
| `Exp-02` | `HYK-Full` (`EffNetV2-S`, 5-slot + Cal + `site_bias`) | `0.8488` | `0.880` | `0.857` | Tăng **+0.046 Public / +0.040 Private** so với `Exp-01`. |
| `Exp-03` | `MRNet-v2` (3× `ResNet34` 2.5D, 5-slot + `site_bias`) | `0.8550` | — | — | Mạnh nhất ở `MCL`, `Medial Meniscus`, `Synovitis`, `Baker's`. |
| `Exp-05` | `ConvNeXt-S in22k` (5-slot Concat + Expert Cal) | `0.8571` | `0.868` | `0.856` | #1 model 5-slot đơn lẻ; dẫn đầu cả 3 nhóm `OA`. |
| **`Ens-4`** | **Ensemble 4 kiến trúc** (`MRNet+HYK-F+MRNV2+3D`) | `0.8925` | **`0.902`** | `0.885` | Lần đầu vượt mốc `0.90` Public LB (`+0.032` so với MRNet). |
| **`Ens-5`** | **Ensemble 5 kiến trúc** (`Ens-4 + ConvNeXt-S`) | **`0.8945`** | **`0.902`** | **`0.886`** | **Kỷ lục tự train cao nhất**; vượt cả nhãn thầy LLM (`0.8927`). |
| *SOTA Ref* | *`kain205/howsyourknee` (9-ckpt, Rank 38)* | — | *`0.965`* | *`0.954`* | *Mốc đối chứng tái lập khớp 100% README tác giả.* |

![Tiến trình điểm số qua các thực nghiệm và tương quan Local Gold-58 vs Kaggle Private LB](figures/fig01_lb_progression.png)
*Hình 7: (a) Tiến trình Macro-AUC từ baseline chưa train tới `Ens-5` và SOTA đối chứng; (b) Tương quan tuyến tính và thứ hạng cực chặt giữa `Gold-58` nội bộ và `Kaggle Private LB` (Pearson $r = 0.993$, Spearman $\rho = 0.976$).*

![Đường cong huấn luyện và kiểm định Gold-58 qua các epoch](figures/fig02_training_curves.png)
*Hình 8: (a) Diễn biến Weighted BCE Training Loss và (b) Gold-58 Validation Macro-AUC qua 12 epoch của 7 mô hình tự huấn luyện. `DINOv2-S` (đường chấm xám) hội tụ rất chậm và dừng ở mức `0.701`, trong khi các mô hình 5-slot CNN/ConvNeXt/3D tăng đều và ổn định.*

### 4.3. Tính bổ trợ giữa các họ kiến trúc trên 12 bệnh lý

![Heatmap ROC AUC từng bệnh lý trên 6 mô hình đơn và 2 tổ hợp Ensemble](figures/fig03_per_class_heatmap.png)
*Hình 9: Ma trận ROC AUC theo từng bệnh lý trên Gold-58. Mỗi họ kiến trúc nắm giữ thế mạnh giải phẫu khác nhau, tạo ra mức tăng cộng hưởng rõ rệt khi ghép vào `Ens-5`.*

![Đường cong ROC của cả 12 bất thường khớp gối trên Gold-58](figures/fig04_roc_curves_12classes.png)
*Hình 10: So sánh đường cong ROC chi tiết trên cả 12 nhãn giữa 4 mô hình đơn tiêu biểu và tổ hợp `Ens-5` (đường đỏ đậm).*

Các quy luật bổ trợ nổi bật:
- **`3D-R18`** đạt điểm đơn lẻ cao nhất ở **`ACL` (`0.9436`)** nhờ tích chập 3D theo dõi liên tục dây chằng chéo trước qua các lát cắt liên tiếp, nhưng yếu ở `Fracture` (`0.7236`) và `Synovitis` (`0.7151`) do ảnh bị hạ xuống `112×112`.
- **`ConvNeXt-S` (5-slot Concat)** dẫn đầu tuyệt đối cả 3 bệnh lý thoái hóa sụn khớp: **`Medial OA` (`0.9690`)**, **`Lateral OA` (`0.8501`)**, và **`PF OA` (`0.8539`)**, chứng minh hiệu quả của việc giữ tách biệt đặc trưng từng slot (như `AX_FLUID` cho `PF OA` và `T1` cho khe khớp xương).
- **`MRNet-v2` (3× `ResNet34` 2.5D)** dẫn đầu ở **`Medial Meniscus` (`0.9171`)**, **`MCL` (`0.9161`)**, **`Baker's` (`0.9873`)**, và **`Synovitis` (`0.7832`)**.
- **`MRNet` (3-slot `ResNet18`)** vẫn mạnh nhất ở **`Fracture` (`0.8639`)**, **`Effusion` (`0.9379`)**, **`Contusion` (`0.9170`)**, và **`Lateral Meniscus` (`0.8323`)**.

---

## 5. Phân tích Lỗi, Đối chiếu SOTA & Thảo luận (Error Analysis & Discussion)

![Phân tích tách biệt xác suất trên nhóm bệnh khó vs dễ và mức tăng AUC của Ens-5 so với MRNet](figures/fig05_error_analysis.png)
*Hình 11: (a) Phân bố xác suất dự đoán của `Ens-5` giữa ca âm tính và dương tính thật trên 4 bệnh khó nhất vs 4 bệnh dễ nhất; (b) Chênh lệch ROC AUC của `Ens-5` so với `MRNet Baseline` trên từng bệnh (`+0.0266` trung bình).*

### 5.1. Phân tích nguyên nhân trên các lớp khó nhất

1. **`Synovitis` (`Ens-5 = 0.7742`):** Là lớp khó nhất trên mọi mô hình. Trong Hình 11(a), độ phân tách giữa phân bố xác suất dương tính và âm tính hẹp nhất. Nguyên nhân kép: (a) bác sĩ chẩn đoán hình ảnh rất hay bỏ qua không ghi nhận viêm màng hoạt dịch nhẹ trong `Report` (khiến nhãn yếu nhiễu nhất trong 12 lớp), và (b) dấu hiệu hình ảnh chồng lấn mạnh với `Effusion` (tràn dịch khớp).
2. **`Lateral Meniscus` (`Ens-5 = 0.7826`) & `Lateral OA` (`0.8395`):** Tỷ lệ dương tính thấp hơn nhiều so với khoang trong (`Medial`), tổn thương rách sụn chêm ngoài thường nhỏ và nằm rìa lát cắt, dễ bị mất thông tin khi lấy mẫu thưa (12 lát Coronal).
3. **`PF OA` (`0.8430`) & `Fracture` (`0.8514`):** `PF OA` phụ thuộc chủ yếu vào chuỗi `Axial`, còn `Fracture` xuất hiện hiếm với đường nứt mảnh đòi hỏi độ phân giải không gian cao (`≥ 288px`) thay vì `224px` hay `112px`.

### 5.2. Bài học từ hai thất bại thực nghiệm có kiểm soát

- **Lỗi giải phẫu của Random Horizontal Flip (`Exp-01`):** Lật ngang ảnh MRI gối làm hoán đổi hoàn toàn khoang trong (`Medial`) ↔ khoang ngoài (`Lateral`), khiến `MCL` tụt xuống `0.7324` và LB chỉ đạt `0.834 / 0.817`. Loại bỏ H-flip kết hợp chuẩn hóa `Laterality` phục hồi ngay `MCL` lên `0.8934` (`+0.161`) và `0.9615` trong `Ens-4`.
- **Underfitting của Vision Transformer (`Exp-06` `DINOv2-S`):** Đạt `0.7010` Gold-58 và `0.729 / 0.689` LB. Do ViT thiếu thiên kiến quy nạp không gian cục bộ (*spatial inductive bias*), việc fine-tune toàn bộ 12 tầng transformer không có giai đoạn warmup/đóng băng tầng đầu trên tập dữ liệu cỡ trung bình (4,349 ca) có nhãn yếu nhiễu dẫn đến suy giảm biểu diễn. Việc phát hiện sớm trên Gold-58 giúp loại `DINOv2-S` khỏi `Ens-5`, tránh kéo tụt điểm ensemble.

### 5.3. Bóc tách khoảng cách với mốc SOTA Rank 38 (`0.902 / 0.886` vs `0.965 / 0.954`)

Khoảng chênh `~0.06` giữa hệ thống tự huấn luyện `Ens-5` trên Kaggle T4 và mốc đối chứng `kain205/howsyourknee` (được tái lập thành công tại `14_submit_hyk_compact_ensemble`) đến từ 4 yếu tố đã được định lượng:

1. **Đa nguồn nhãn LLM chấm theo rubric + Self-Distillation Image Teacher (`~+0.033`):** Đội Rank 38 kết hợp nhãn của `stevenleehans` với GPT-6 Luna chấm riêng từng tiêu chuẩn định lượng (vd mức độ hẹp khe khớp >50% cho OA, kích thước tràn dịch trung bình trở lên), sau đó trộn `50%` với dự đoán OOF của mô hình ảnh.
2. **Độ mịn của `site_bias` (`~+0.006`):** Nhóm 29 cụm bệnh viện/máy chụp thay vì 9 nhóm ngôn ngữ thô.
3. **Định vị khớp gối (*Knee Anchor*) & độ phân giải `288px` (`~+0.012`):** Dùng mô hình định vị giải phẫu (pretrained trên SKM-TEA) cắt chính xác vùng khớp ở độ phân giải cao hơn (`288px`, `3.5mm` slabs) kết hợp huấn luyện trên toàn bộ 4,407 ca (`gold-in`).
4. **Dữ liệu ngoài (`fastMRI knee` + `fastMRI+`) & mô hình lớn hơn (`ConvNeXt-B CLIP`):** Mở rộng quy mô dữ liệu và pretraining đa phương thức vượt quá giới hạn tài nguyên Kaggle free trong 6 ngày.

---

## 6. Kết luận & Hướng phát triển (Conclusion & Future Work)

Dự án đã xây dựng thành công một pipeline hoàn chỉnh, tái lập được và có kiểm chứng ablation chặt chẽ cho bài toán phát hiện 12 bất thường khớp gối trên MRI 3D dưới điều kiện giám sát yếu. Kết quả nổi bật nhất là tổ hợp **`Ens-5` đạt `0.902 Public / 0.886 Private` (`0.8945` Gold-58)** — vượt mốc `0.90` trên Public LB và vượt cả độ chính xác của bộ nhãn yếu LLM dùng để huấn luyện.

Các hướng phát triển khả thi tiếp theo nếu mở rộng tài nguyên:
1. **Self-Distillation (Image-Teacher OOF):** Huấn luyện 2-fold hoặc 5-fold cho 5 kiến trúc hiện có để tạo dự đoán OOF trên 4,349 ca train, trộn `0.5 Report + 0.5 Image Teacher` nhằm làm sạch tiếp nhãn `Synovitis` và `Lateral Meniscus`.
2. **Sửa công thức huấn luyện Vision Transformer (`DINOv2-S`):** Đóng băng 6–8 block đầu trong 3 epoch warmup rồi mở dần (*layer-wise LR decay*) để khai thác sức mạnh biểu diễn tự giám sát của ViT.
3. **Nâng cấp 3D CNN và Augmentation an toàn giải phẫu:** Thử nghiệm `r2plus1d_18` ở độ phân giải `160×160` cùng phép xoay/dịch chuyển nhẹ đồng nhất theo volume (`±6°`, `±5%`) và Study-level Mixup.

---

## 7. Tài liệu tham khảo & Phụ lục Tái lập

1. Bien, N., Rajpurkar, P., Ball, R. L., et al. (2018). *Deep-learning-assisted diagnosis for knee magnetic resonance imaging: Development and retrospective validation of MRNet.* PLOS Medicine, 15(11), e1002699.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.
3. Liu, Z., Mao, H., Wu, C.-Y., et al. (2022). *A ConvNet for the 2020s (ConvNeXt).* CVPR 2022.
4. Oquab, M., Darcet, T., Moutakanni, T., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision.* TMLR.
5. RSNA Knee Abnormality Detection Competition (Kaggle): `https://www.kaggle.com/competitions/rsna-knee-abnormality-detection`
6. `kain205/howsyourknee` (Rank 38/6,425 Solution): `https://github.com/kain205/howsyourknee`
7. `stevenleehans/rsna-knee-llm-report-labels` (Public LLM Report Labels): `https://www.kaggle.com/datasets/stevenleehans/rsna-knee-llm-report-labels`
8. **Nhật ký thực nghiệm chi tiết & Toàn bộ 23 Kaggle Notebooks:** lưu tại [docs/experiment_log.csv](../docs/experiment_log.csv), [docs/experiment_synthesis_report.md](../docs/experiment_synthesis_report.md), và `notebooks/01` → `notebooks/23`.
