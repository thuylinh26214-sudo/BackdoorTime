# Registry thí nghiệm Paper A

Chạy module từ thư mục gốc repository để các đường dẫn tương đối tới `configs/`,
`data/` và `experiments/` trỏ đúng vị trí. Cột điểm chạy ghi tên module để
dùng với `python -m`.

| Pipeline | Điểm chạy | Đầu vào và đầu ra |
| --- | --- | --- |
| Clean baseline | `scripts.paper_a.baselines.train_clean_baseline` | Đọc [protocol](../paper_a/configs/pems_fedformer.yaml), cấu hình model và PEMS. Mỗi lượt mới tạo checkpoint, metrics, history và manifest trong `runs/clean_baseline/`. |
| Kiểm tra baseline | `scripts.paper_a.evaluation.verify_clean_run` | Mặc định kiểm tra [baseline lịch sử](../experiments/clean_baseline/PEMS03_FEDformer_seed2026/final_metrics.txt). Truyền thư mục run để kiểm tra manifest và checksum của lượt mới. |
| Kiểm tra archive gradient | `scripts.paper_a.gradient_geometry.verify_gradient_archive` | Đọc chỉ số cửa sổ, Gram matrix và eigensystem V1/V2 hiện có trong `experiments/`. |
| So sánh raw/unit từ CSV | `scripts.paper_a.gradient_geometry.geometry.compare_v2_independent_raw_unit` | Đọc tám CSV batch và summary của Test1/Test2 × raw/unit. Tạo ba bảng trong [raw_unit_independent_comparison](../experiments/clean_gradient_subspace_v2/raw_unit_independent_comparison/). Script đời cũ ghi lại CSV ở đường dẫn cố định. |
| Kiểm tra tích hợp | `tests.test_research_smoke` | Nạp cấu hình, đọc PEMS03/04/08, đọc checkpoint sạch lịch sử và dự báo một cửa sổ bằng CPU. |
| Kiểm tra workspace | `scripts.maintenance.verify_layout` | Kiểm tra phân loại mã và [manifest archive](../paper_a/archive_manifest.tsv). Dùng `--full` để tính lại tất cả SHA-256. |

## Inventory và phân loại lịch sử

- [Inventory trước khi chuyển](reference/script-inventory-before-analysis-move.tsv) và
  [inventory hiện tại](script-inventory.tsv) ghi import tĩnh trong repo và chuỗi
  đường dẫn tìm thấy trong mã. Đường dẫn ghép động và điểm chuyển tiếp `runpy`
  cần được đối chiếu với mã. Các CSV đầu vào của bước raw/unit là dependency dữ
  liệu, dù bước này không import script tạo CSV.
- Các script cũ dùng `run.parser_args` vẫn phụ thuộc module gốc và `easydict`.
  Những script functional operator hoặc chẩn đoán gradient tương ứng còn trong
  nhóm lịch sử của [danh mục mã](../paper_a/layout.toml).
- [Bản FP32 backup](../scripts/archive/compare_functional_operators_fp32_backup.py)
  được lưu sau khi kiểm tra inventory không có import trỏ tới bản này.
  Bản backup dùng chung đường dẫn CSV với phiên bản cũ, nên chỉ dùng để tra cứu.

```powershell
.\.venv\Scripts\python.exe -m tests.test_research_smoke
.\.venv\Scripts\python.exe -m scripts.maintenance.inventory
.\.venv\Scripts\python.exe -m scripts.maintenance.verify_layout --full
```
