# Molded Fiber Pakaging Screens to Circle packing problems with XGBoost

Dự án nghiên cứu áp dụng **thuật toán xếp vòng tròn (circle packing)** để tối ưu hoá độ rỗng khuôn lưới lọc (screens) trong sản xuất bao bì sợi hữu cơ (molded fiber packaging). Mục tiêu là tối đa hoá **porosity** — tỉ lệ diện tích các vòng tròn trên tổng diện tích hộp chứa — tương đương xếp được càng nhiều lỗ tròn càng tốt vào một khung hình vuông.

Phương pháp: Hybrid thuật toán Maximum Hole Degree và Tabu Search, kết hợp tăng tốc bằng ranker Extreme Gradient Boosting. 

Pipeline gồm 2 stage chính:

```
Stage 1: Sinh dữ liệu       →  MHD + Tabu Search
         Huấn luyện Ranker  →  XGBoost Ranker (rank:ndcg)
Stage 2: Benchmark          →  So sánh Baseline vs Ranker-K
```

---

## Cài đặt

**Yêu cầu:** Python ≥ 3.9

```bash
pip install -r requirements.txt
```

> **Lưu ý lần chạy đầu tiên:** Numba sẽ JIT-compile các kernel (~20–30 giây). Những lần sau dùng cache, không mất thêm thời gian.

---

## Cấu trúc project

```
.
├── configs/
│   ├── stage1.yaml                     # Cấu hình MHD + Tabu Search
│   └── stage2.yaml                     # Cấu hình benchmark Stage 2
│
├── src/
│   ├── config.py                       # Dataclass Stage1Config
│   ├── data_generate.py                # Entry point Stage 1
│   ├── run_baseline.py                 # Entry point Stage 2 — Baseline
│   ├── run_ranker.py                   # Entry point Stage 2 — Ranker-K
│   ├── core/
│   │   ├── mhd_placer.py               # MHD placer thuần Python (tham chiếu)
│   │   ├── mhd_placer_fast.py          # MHD placer tăng tốc Numba (dùng chính)
│   │   ├── tabu_search.py              # Tabu Search optimizer
│   │   └── ts_ranker_integration.py   # Stage 2 runner: tích hợp Ranker vào TS loop
│   ├── utils/
│   │   ├── dataset_writer.py           # Ghi metadata.jsonl + .npy per sample
│   │   ├── geometry.py                 # Primitive hình học
│   │   ├── numba_kernels.py            # Kernel Numba: candidate gen + filter/score
│   │   └── spatial_hash.py            # Grid spatial hash cho collision query
│   └── aggregate/
│       └── log_information_sumarize.py # Tổng hợp JSONL logs → summary txt
│
├── rankerXGB/
│   ├── config.py                       # Paths + hyperparameters cho XGBoost pipeline
│   ├── data_preprocessing.ipynb        # Notebook: rawdata → parquet train/val/test
│   ├── optimize_xgb.py                 # Optuna search space (import vào train.py)
│   ├── train.py                        # Train XGBoost Ranker với Optuna tuning
│   ├── dataset/
│   │   ├── radii.npy
│   │   ├── train.parquet
│   │   ├── val.parquet
│   │   └── test.parquet
│   ├── model/
│   │   └── artifacts/
│   │       └── xgb_ranker.json         # Model active (dùng bởi run_ranker.py)
│   ├── runs/
│   │   └── <timestamp>_<run_name>/     # Lưu lại mỗi lần train
│   │       ├── params.json
│   │       ├── study_results.csv
│   │       ├── evaluation.txt
│   │       ├── optimization_history.png
│   │       └── xgb_ranker_<timestamp>_N<n>.json
│   └── utils/
│       ├── features.py                 # Feature extraction (16 features), FEATURE_COLS
│       ├── groups.py                   # Xây dựng ranking groups cho XGBoost
│       └── metrics.py                 # NDCG@K, Hit@K, Top-K Regret
│
├── data/
│   ├── dataset.csv
│   ├── rawdata.zip
│   └── rawdata/                        # Output của Stage 1
│       ├── metadata.jsonl              # 1 dòng JSON per MHD evaluation
│       ├── radii/
│       │   └── base_radii.npy          # Mảng bán kính cố định
│       └── sequences/
│           ├── sample_0000000_order.npy
│           ├── sample_0000001_order.npy
│           └── ...                     # Permutation array của mỗi sample
│
├── outputs/
│   ├── logs/                           # Stage 2 JSONL logs + checkpoints TS
│   │   ├── baseline_seed3.jsonl
│   │   ├── baseline_seed6.jsonl
│   │   ├── ranker_K8_seed6.jsonl
│   │   ├── _ckpt_baseline_seed3/
│   │   ├── _ckpt_baseline_seed6/
│   │   └── _ckpt_ranker_K8_seed6/
│   └── MHDTSXGB/                       # DatasetWriter output của Stage 2
│       ├── baseline_seed3/
│       ├── baseline_seed6/
│       ├── ranker_K4_seed3/
│       └── ranker_K8_seed6/
│
├── results/
│   ├── summary_raw.txt                 # Chi tiết từng run (Section 0–3)
│   └── summary_information.txt        # Phân tích so sánh (Section 4–10)
│
└── requirements.txt
```

---

## Cách chạy — Luồng đầy đủ

### Stage 1 — Sinh dữ liệu (MHD + Tabu Search)

(hiện tại có file rawdata.zip chứa data đã chạy,

có thể giải nén để chạy chuyển sang stage 2 chạy luôn [Link drive](https://drive.google.com/drive/folders/1xc1oZDKnZVXBSOexNsx-jYGxQdIVJVl5?usp=sharing),

nếu muốn thực nghiệm các cấu hình khác chạy lại theo hướng dẫn)

```bash
python src/data_generate.py --config configs/stage1.yaml
```

**Kết quả lưu vào `data/rawdata/`:**
- `radii/base_radii.npy` — sinh 1 lần, tái dùng cho mọi run sau
- `metadata.jsonl` — mỗi lần MHD evaluate = 1 dòng JSON (porosity, placed_count, move_type, ...)
- `sequences/sample_XXXXXXX_order.npy` — permutation array của từng sample

**Tham số hữu ích:**
```bash
python src/data_generate.py --config configs/stage1.yaml --max-iter 5        # smoke test
python src/data_generate.py --config configs/stage1.yaml --run-name "v2"     # thư mục riêng
python src/data_generate.py --config configs/stage1.yaml --resume            # tiếp từ checkpoint
python src/data_generate.py --config configs/stage1.yaml --force             # ghi đè dữ liệu cũ
```

---

### Tiền xử lý & Huấn luyện XGBoost Ranker

(phần này cũng có sẵn mô hình và dataset đa xử lý, có thể dùng trực tiếp,

nếu muốn thực nghiệm các cấu hình khác chạy lại theo hướng dẫn)

**Tiền xử lý** (chạy trong Notebook):
```
rankerXGB/data_preprocessing.ipynb
```
Đọc `data/rawdata/metadata.jsonl` + sequences → trích xuất 16 features → split train/val/test.

Kết quả lưu vào `rankerXGB/dataset/`: `radii.npy`, `train.parquet`, `val.parquet`, `test.parquet`

**Huấn luyện:**
```bash
python rankerXGB/train.py                        # full 100 Optuna trials
python rankerXGB/train.py --trials 10            # smoke test
python rankerXGB/train.py --run-name "v2_n16127" # đặt tên run
```

**Kết quả lưu vào `rankerXGB/runs/<timestamp>_<run_name>/`:**
- `params.json` — best hyperparameters + metrics
- `study_results.csv` — lịch sử tất cả Optuna trials
- `evaluation.txt` — NDCG@K, Hit@K, Top-K Regret trên test set
- `optimization_history.png` — biểu đồ hội tụ Optuna
- `xgb_ranker_<timestamp>_N<n>.json` — bản lưu trữ model của run này

Model active (dùng bởi Stage 2) luôn ghi vào: `rankerXGB/model/artifacts/xgb_ranker.json`

---

### Stage 2 — Benchmark

**Baseline** — TS với toàn bộ M=50 neighbors qua MHD:
```bash
python src/run_baseline.py
python src/run_baseline.py --iterations 3   # smoke test
python src/run_baseline.py --force          # ghi đè log cũ
```

**Ranker** — TS với XGBoost pre-filter top-K:
```bash
python src/run_ranker.py --K 8
python src/run_ranker.py --K 4 --iterations 5   # smoke test
python src/run_ranker.py --K 16 --force
```
Stage 2 hiện đọc cố định:

configs/stage2.yaml

Muốn thay đổi cấu hình benchmark, hãy chỉnh trực tiếp file này trước khi chạy.

**Kết quả lưu vào `outputs/logs/`:**
- `baseline_seed6.jsonl` — 1 dòng JSON/iteration
- `ranker_K8_seed6.jsonl`
- `_ckpt_<run_id>/` — checkpoint Tabu Search của mỗi run

Mỗi dòng JSONL ghi: `iteration`, `wall_clock_sec`, `best_so_far_porosity`, `mhd_total_time_sec`, `ranker_time_sec`, `neighbors_generated`, `neighbors_evaluated_by_mhd`, `ram_process_mb`, `cpu_process_pct`, ...

---

### Tổng hợp kết quả

```bash
python src/aggregate/log_information_sumarize.py
```

Đọc tất cả JSONL logs trong `outputs/logs/` → xuất báo cáo vào `results/`.

---

## Dữ liệu có sẵn

| File | Mô tả |
|------|-------|
| `data/rawdata/radii/base_radii.npy` | 16 127 bán kính, uniform ∈ [0.35, 0.60] mm, seed=42 |
| `data/rawdata/metadata.jsonl` | ~1.4 MB metadata từ Stage 1 |
| `data/rawdata/sequences/` | 16 127 × số samples permutation arrays (~64 KB/file) |
| `rankerXGB/dataset/train.parquet` | ~291 KB |
| `rankerXGB/dataset/val.parquet` | ~51 KB |
| `rankerXGB/dataset/test.parquet` | ~58 KB |
| `rankerXGB/model/artifacts/xgb_ranker.json` | Model XGBoost Ranker đã train (~74 KB) |

> Box: 99.6 × 99.6 mm

---

## Thư mục `results/`

(kết quả đang có hiện tại là kết quả phương pháp Baseline, ranker (K = 2, 4, 8, 16) 

với seed 3, 6, 9, 42, 72)

```
results/
├── summary_raw.txt
│   ├── Section 0: Kiểm tra file log có tồn tại không
│   ├── Section 1: Bảng tóm tắt tất cả runs (iterations, MHD calls, wall time, porosity)
│   ├── Section 2: Chi tiết từng seed — Baseline (trajectory, RAM/CPU, move types)
│   └── Section 3: Chi tiết từng K và seed — Ranker (overhead, MHD reduction%)
│
└── summary_information.txt
    ├── Section 4:  So sánh seed cố định, thay đổi K → tradeoff speedup vs quality
    ├── Section 5:  So sánh K cố định, thay đổi seed → stability
    ├── Section 6:  Overhead XGBoost (feature extract time, ranker inference time)
    ├── Section 7:  Porosity loss của Ranker so với Baseline
    ├── Section 8:  Phân tích hội tụ — first/last improvement iteration
    ├── Section 9:  Tài nguyên hệ thống — RAM & CPU theo run
    └── Section 10: Key findings — speedup thực nghiệm, efficiency%, porosity loss%
```

---

## Gợi ý cải thiện & đóng góp

- **Mở rộng tập dữ liệu Stage 1:** Chạy thêm seeds, tăng `MAX_ITER`, thử `BOX_SIZE` và phân phối bán kính khác.
- **Cải thiện feature engineering:** 
- **Thử ranker khác:** LightGBM, CatBoost, hoặc neural ranking model nhỏ (LambdaRank).
- **Tăng NEIGHBOR_COUNT (M):** Hiện M=50; tăng lên 100–200 kết hợp K nhỏ có thể cải thiện quality mà vẫn giữ tốc độ.
- **Parallel MHD evaluation:** Các MHD evaluation hiện chạy tuần tự — có thể song song hoá bằng `concurrent.futures.ProcessPoolExecutor`.
- **Chạy cùng wall clock** để so sánh mức độ cải thiện độ rỗng trên cùng một đơn vị thời giam
---

## Thực hiện tiếp

- [ ] **Flattening** — ...
