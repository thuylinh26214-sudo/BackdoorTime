# Workspace nghiên cứu Paper A

Đối chiếu theo *Paper A: Clean-Label, Functional, Spectrally-Certified Backdoors on Multivariate Forecasting* (`á.pdf`, 16/11/2026).

[Experiment registry và inventory](experiment-registry.md)

## Ranh giới mã và artifact

[Danh mục mã](../paper_a/layout.toml) ghi nguồn gốc và vai trò theo đường dẫn. Mốc BackTime
trong Git là `ae79408`. `dataset.py` thuộc lớp dùng chung và đã được điều chỉnh
cho nghiên cứu. Hai luồng tiếp tục dùng các forecaster và dữ liệu PEMS hiện có.

| Vai trò | Phạm vi |
| --- | --- |
| `backtime_reference` | Điểm chạy, trainer, mã và cấu hình tham chiếu của BackTime ở gốc repo. |
| `shared` | Dataset, forecaster, time features và cấu hình mặc định dùng chung. |
| `paper_a_maintained` | Protocol, clean baseline, metadata và các phép kiểm tra chính thức của workspace. |
| `paper_a_experimental` | Script dựng clean-gradient basis và phân tích thăm dò, kể cả các script bắt đầu bằng `test_` trong `analysis/`. |
| `compatibility` | Điểm chuyển tiếp cho tên module magnitude/direction đã dùng trước đây. |
| `historical_experiment` | Script nghiên cứu cũ ở gốc repo, được giữ để truy nguồn các kết quả đã có. |
| `archived_backup` | Bản dự phòng trong `scripts/archive/`, dùng để tra cứu nguồn. |

[Manifest archive](../paper_a/archive_manifest.tsv) lưu đường dẫn, kích thước và SHA-256
của dữ liệu, checkpoint tham chiếu, kết quả lịch sử, log và snapshot đã có.
Manifest giúp phát hiện tệp bị mất hoặc thay đổi. Bản sao của dữ liệu vẫn cần
được lưu ở nơi bạn dùng để lưu trữ artifact. Lượt chạy mới tiếp tục vào
`runs/` và dùng manifest riêng của từng lượt.

```powershell
.\.venv\Scripts\python.exe -m scripts.maintenance.verify_layout --list
.\.venv\Scripts\python.exe -m scripts.maintenance.verify_layout --full
```

Lệnh mặc định kiểm tra vai trò của mã, cú pháp, đường dẫn module duy trì và
kích thước toàn bộ archive. Nó tính lại SHA-256 cho các tệp đến 16 MiB.
Dùng `--full` để kiểm tra SHA-256 của cả gradient và checkpoint lớn, hoặc
`--code-only` khi chỉ có checkout mã. Verifier kiểm tra module qua đường dẫn mà không thực thi thân script.

Khi bổ sung mã, đặt phần được duy trì vào protocol, baseline hoặc checks
tương ứng và đặt phân tích thăm dò vào `analysis/`. Nếu thêm nhóm mới,
đăng ký đường dẫn trong danh mục. Ghi kết quả mới vào một thư mục chạy riêng
để các đường dẫn lịch sử vẫn đối chiếu được với manifest.

## Quy trình tái lập

[Protocol PEMS/FEDformer](../paper_a/configs/pems_fedformer.yaml) mặc định dùng PEMS03,
seed 2026, 100 epoch và batch size 16. Dữ liệu chia theo thời gian thành
60% train, 20% validation và 20% test. Mean và standard deviation lấy từ
train. Checkpoint chọn theo validation RMSE, sau đó dùng để tính test MAE/RMSE.
Có thể đặt `--dataset` thành PEMS04 hoặc PEMS08 và đặt `--seed` cho mỗi lần chạy.

```powershell
.\.venv\Scripts\python.exe -m scripts.paper_a.evaluation.verify_clean_run
.\.venv\Scripts\python.exe -m scripts.paper_a.gradient_geometry.verify_gradient_archive
.\.venv\Scripts\python.exe -m scripts.paper_a.baselines.train_clean_baseline --epochs 1 --limit-batches 1 --device cuda
.\.venv\Scripts\python.exe -m scripts.paper_a.evaluation.verify_clean_run runs/clean_baseline/PEMS03_FEDformer_seed2026_smoke
```

`--limit-batches` đánh dấu lượt smoke trong manifest. Để chạy toàn bộ protocol,
bỏ `--epochs` và `--limit-batches`. Mỗi lần chạy ghi vào một thư mục mới trong
`runs/clean_baseline/`. Dùng `--out` để chọn đường dẫn khác.

| Đầu ra | Dùng để kiểm chứng |
| --- | --- |
| `manifest.json` | Protocol đã áp dụng, ranh giới split, thống kê chuẩn hóa, môi trường, SHA-256 của đầu vào, mã liên quan và đầu ra. Trạng thái `complete` chỉ xuất hiện khi đã có đầy đủ kết quả. |
| `history.csv` | Loss train, validation MAE/RMSE và epoch của checkpoint tốt nhất. |
| `best_model.pth`, `final_metrics.txt` | Checkpoint và số liệu báo cáo theo protocol. |

`verify_clean_run` đối chiếu epoch và metrics với history, rồi kiểm tra SHA-256
của đầu ra cho các lượt mới. Với kết quả lịch sử, công cụ kiểm tra history,
metrics và sự hiện diện của checkpoint. `verify_gradient_archive` đối chiếu
Gram matrix và eigensystem V1/V2 đã lưu. Phép kiểm này sử dụng ma trận lưu sẵn,
không tính lại gradient từ checkpoint.

## Vị trí của mã và kết quả BackTime

README gốc, `run.py`, `trainer.py`, `attack.py`, `trigger.py` và
`checkpoints/` là bản tham chiếu BackTime. Các script đầu dò lịch sử ở
gốc repo có thể phụ thuộc vào đó. Luồng clean baseline trong `paper_a/`
đọc cấu hình forecaster trực tiếp từ `configs/default_config.yaml`.
Các script phân tích cũ vẫn đọc checkpoint lịch sử từ `experiments/`,
còn các lượt clean baseline mới ghi vào `runs/`.

## Cây thư mục đã triển khai

| Lớp | Vị trí |
| --- | --- |
| BackTime tham chiếu và mã dùng chung | Các tệp BackTime ở gốc repo, `configs/`, `data/`, `forecast_models/` và `Figs/`. |
| Package Paper A | `paper_a/configs/` cho protocol, `core/` cho clean baseline và metadata, `gradient_geometry/` cho kiểm chứng phổ, `evaluation/` cho kiểm chứng baseline. |
| Điểm chạy và script nghiên cứu | `scripts/paper_a/baselines/`, `gradient_geometry/`, `diagnostics/`, `evaluation/` và `scripts/maintenance/`. |
| Test và tài liệu | `tests/` và `docs/`. |
| Kết quả | `experiments/`, `logs/`, `runs/` và `RESEARCH_TRACKER/`. Các đường dẫn đã ghi trong manifest được giữ nguyên. |

Các tên module cũ dưới `paper_a.baselines`, `paper_a.checks`,
`paper_a.clean_gradients` và `paper_a.analysis` tiếp tục dùng được từ gốc repo.
`paper_a/protocols/` giữ bản YAML mà các manifest smoke test cũ đã ghi.
Hai tệp nguồn của lượt smoke cũ được lưu trong [reference/](reference/).

Các mục đích `functional_attack/`, `trigger/`, `graph_selection/`, `defenses/`,
`theory/`, `scripts/paper_a/functional_operator/` và thư mục kết quả mới
thuộc phần cấu trúc dự kiến. Các script functional operator hiện có vẫn được
đăng ký là thí nghiệm lịch sử trong danh mục mã.

## Đối chiếu với Paper A

| Mục | Mã và bằng chứng hiện có |
| --- | --- |
| §2 · Hợp đồng clean-label | [Test nhãn của dataset](../tests/test_clean_label.py) kiểm tra input có thể đổi trong khi nhãn trả về giữ nguyên. Phạm vi của test là `TimeDataset.__getitem__`. |
| §3.1–3.2 · Functional target và gradient matching | Có [bảng so sánh operator](../experiments/functional_operator_abc/operator_abc_summary.csv) từ thí nghiệm trên checkpoint cố định. Huấn luyện và đánh giá đầu-cuối theo Paper A còn thiếu. |
| §3.3 · Clean-gradient subspace | [Thu thập V2](../scripts/paper_a/gradient_geometry/clean_gradients/build_clean_gradient_subspace_v2.py) và [dựng basis V2](../scripts/paper_a/gradient_geometry/clean_gradients/build_clean_gradient_basis_v2.py) tạo artifact. Các phân tích bên dưới kiểm tra tính nhất quán của basis và độ nhạy theo batch. |
| §3.4–3.7 · Trigger trực giao, graph influence, phổ và điều kiện khả thi | Các hạng mục này còn thiếu triển khai hoặc bằng chứng tương ứng. Principal angles hiện có đo giữa các ước lượng clean-gradient subspace. |
| §4 · Baseline và đánh giá | Có [kết quả FEDformer/PEMS03](../experiments/clean_baseline/PEMS03_FEDformer_seed2026/final_metrics.txt) cho seed 2026. Chưa có ma trận đánh giá nhiều seed, nhiều forecaster và defense theo kế hoạch. |

## Tra cứu phân tích và kết quả đã lưu

| Câu hỏi | Script | Artifact |
| --- | --- | --- |
| Dựng basis V2 và kiểm tra tính trực chuẩn | [Dựng basis](../scripts/paper_a/gradient_geometry/clean_gradients/build_clean_gradient_basis_v2.py) | [Orthonormality report](../experiments/clean_gradient_subspace_v2/basis_orthonormality_report.csv) |
| Centering làm đổi hình học subspace ra sao? | [Centered/uncentered](../scripts/paper_a/gradient_geometry/geometry/compare_v2_centered_uncentered.py) | [Báo cáo so sánh](../experiments/clean_gradient_subspace_v2/centered_uncentered_comparison_v1/centered_uncentered_summary.txt) |
| Raw và unit ổn định đến đâu khi chia lại các batch? | [Thống kê theo rank](../scripts/paper_a/gradient_geometry/stability/analyze_v2_rankwise_paired_statistics.py) | [Thống kê split-half](../experiments/clean_gradient_subspace_v2/rankwise_paired_statistics/rankwise_paired_statistics.csv) |
| Kết quả nhạy thế nào khi bỏ một batch? | [Leave-one-batch-out](../scripts/paper_a/diagnostics/influence/test_v2_leave_one_batch_out.py) | [Tóm tắt 80 batch](../experiments/clean_gradient_subspace_v2/leave_one_batch_out.csv) |
| Magnitude và direction đóng góp ra sao? | [Đối chứng magnitude/direction](../scripts/paper_a/diagnostics/influence/analyze_v2_magnitude_direction_ablation.py) | [Tóm tắt đối chứng](../experiments/clean_gradient_subspace_v2/magnitude_direction_ablation_v1/ablation_summary.csv) |

## Chạy từ thư mục gốc repo

Các script dùng đường dẫn tương đối tới `configs/`, `data/` và `experiments/`.

```powershell
.\.venv\Scripts\python.exe -m tests.test_clean_label
.\.venv\Scripts\python.exe -m scripts.paper_a.diagnostics.influence.analyze_v2_magnitude_direction_ablation
```

Các script import `parser_args` cần `easydict==1.13` trong `requirements.txt`.
Trước khi chạy lại một thí nghiệm, xem đường dẫn đầu ra trong script. Một số
script từ chối ghi nếu thư mục đã tồn tại, trong khi một số script ghi lại CSV.
