# Team Worklogs — RSNA Knee Abnormality Detection

Thư mục này lưu nhật ký làm việc hằng ngày của từng thành viên trong nhóm để:
1. Đồng bộ tiến độ thực nghiệm, tránh chạy trùng GPU Kaggle.
2. Ghi lại kết quả (`Macro-AUC`), link Kaggle Notebook/Dataset mới tạo và các lỗi gặp phải.
3. Làm tư liệu tổng hợp cho phần **Methodology & Experiments** trong báo cáo cuối kỳ.

---

## Cấu trúc thư mục
```text
worklogs/
├── README.md          # File hướng dẫn này
├── TEMPLATE.md        # Mẫu worklog chuẩn cho mỗi ngày
├── member_01/         # Đổi tên thành tên/handle thành viên 1 (vd: duc/, minh/...)
├── member_02/         # Thành viên 2
├── member_03/         # Thành viên 3
└── member_04/         # Thành viên 4 (thêm/xóa tùy sĩ số nhóm)
```

## Quy ước đặt tên file & cập nhật
- **Tên file:** `YYYY-MM-DD.md` (ví dụ: `2026-12-16.md`) đặt trong folder của mình.
- **Cách viết:** Copy nội dung từ [TEMPLATE.md](TEMPLATE.md) và điền ngắn gọn cuối mỗi buổi làm việc.
- **Quy tắc đồng bộ:**
  - Nếu có chạy training mới $\rightarrow$ cập nhật thêm 1 dòng vào `docs/experiment_log.csv`.
  - Nếu có tạo Kaggle Dataset / OOF mới $\rightarrow$ dán link & version vào mục **Artifacts / Kaggle Links**.
  - Ghi rõ **GPU Quota còn lại** trên tài khoản Kaggle để nhóm chủ động phân bổ.
