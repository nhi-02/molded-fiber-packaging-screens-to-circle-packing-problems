"""
02_log_info.py

Đọc toàn bộ JSONL logs cho seed 3, 6, 9 (baseline + K=2,4,8,16) và ghi ra 369_inf.txt.
Tổ chức theo các nhóm thông tin rõ ràng.

Chạy từ thư mục gốc của project:
    python src/aggregate/log_information_sumarize.py
"""
from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
import yaml

OUT_RAW  = ROOT / "results" / "summary_raw.txt"
OUT_INFO = ROOT / "results" / "summary_information.txt"

SEEDS      = [3, 6, 9, 42, 72]
K_VARIANTS = [2, 4, 8, 16]
LOG_DIR    = ROOT / "outputs" / "stage2" / "logs"


def sep(char: str = "=", n: int = 72) -> str:
    return char * n


def header(title: str) -> str:
    return f"\n{sep()}\n{title}\n{sep()}\n"


def subheader(title: str) -> str:
    return f"\n{sep('-', 62)}\n{title}\n{sep('-', 62)}\n"


def sub2(title: str) -> str:
    return f"\n  >>> {title} <<<"


def _load_jsonl(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return pd.DataFrame(records) if records else None


def _run_key(method: str, k: Optional[int], seed: int) -> str:
    if method == "baseline":
        return f"baseline_seed{seed}"
    return f"ranker_K{k}_seed{seed}"


def _log_path(method: str, k: Optional[int], seed: int) -> Path:
    return LOG_DIR / f"{_run_key(method, k, seed)}.jsonl"


def summarize(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {}
    wall_sec   = float(df["wall_clock_sec"].iloc[-1])
    imp_iters  = df.loc[df["is_improvement"], "iteration"]
    last_imp   = int(imp_iters.iloc[-1]) if not imp_iters.empty else -1
    first_imp  = int(imp_iters.iloc[0])  if not imp_iters.empty else -1
    n_imp      = int(imp_iters.count())

    ram_col    = "ram_process_mb"
    cpu_col    = "cpu_process_pct"
    sys_ram    = "ram_system_pct"

    s = {
        "total_iterations"        : len(df),
        "total_mhd_calls"         : int(df["neighbors_evaluated_by_mhd"].sum()),
        "neighbors_generated_total": int(df["neighbors_generated"].sum()),
        "total_wall_clock_sec"    : wall_sec,
        "total_wall_clock_min"    : round(wall_sec / 60, 2),
        "total_wall_clock_hours"  : round(wall_sec / 3600, 4),
        "final_best_porosity"     : float(df["best_so_far_porosity"].iloc[-1]),
        "initial_porosity"        : float(df["best_so_far_porosity"].iloc[0]),  # best_so_far sau iter 1, không phải nghiệm khởi đầu thật
        "n_improvement_iterations": n_imp,
        "first_improvement_iter"  : first_imp,
        "last_improvement_iter"   : last_imp,
        "convergence_pct"         : round(100 * last_imp / len(df), 2) if len(df) > 0 else 0,
        # Iteration time
        "mean_iter_time_sec"      : float(df["iteration_time_sec"].mean()),
        "std_iter_time_sec"       : float(df["iteration_time_sec"].std()),
        "min_iter_time_sec"       : float(df["iteration_time_sec"].min()),
        "max_iter_time_sec"       : float(df["iteration_time_sec"].max()),
        "median_iter_time_sec"    : float(df["iteration_time_sec"].median()),
        # MHD time
        "mean_mhd_time_sec"       : float(df["mhd_total_time_sec"].mean()),
        "total_mhd_time_sec"      : float(df["mhd_total_time_sec"].sum()),
        # Ranker / feature time
        "total_ranker_time_sec"   : float(df["ranker_time_sec"].sum()),
        "mean_ranker_time_sec"    : float(df["ranker_time_sec"].mean()),
        "total_feature_time_sec"  : float(df["feature_extract_time_sec"].sum()),
        "mean_feature_time_sec"   : float(df["feature_extract_time_sec"].mean()),
        # Move types
        "move_type_counts"        : df["best_move_type"].value_counts().to_dict() if "best_move_type" in df.columns else {},
        # Placed count
        "mean_placed_count"       : float(df["best_placed_count"].mean()) if "best_placed_count" in df.columns else None,
        # RAM / CPU
        "max_ram_mb"              : float(df[ram_col].max()) if ram_col in df.columns else None,
        "mean_ram_mb"             : float(df[ram_col].mean()) if ram_col in df.columns else None,
        "min_ram_mb"              : float(df[ram_col].min()) if ram_col in df.columns else None,
        "max_cpu_pct"             : float(df[cpu_col].max()) if cpu_col in df.columns else None,
        "mean_cpu_pct"            : float(df[cpu_col].mean()) if cpu_col in df.columns else None,
        "max_sys_ram_pct"         : float(df[sys_ram].max()) if sys_ram in df.columns else None,
        "mean_sys_ram_pct"        : float(df[sys_ram].mean()) if sys_ram in df.columns else None,
        # Porosity trajectory
        "porosity_trajectory"     : df["best_so_far_porosity"].tolist(),
        "current_porosity_trajectory": df["current_best_porosity"].tolist() if "current_best_porosity" in df.columns else [],
    }
    return s


def main() -> None:
    buf_raw  = StringIO()   # sections 0-3  → summary_raw.txt
    buf_info = StringIO()   # sections 4-10 → summary_information.txt

    # Active buffer — switch between raw and info
    _active: list = [buf_raw]

    def w(text: str = "") -> None:
        _active[0].write(text + "\n")

    def switch_to_info() -> None:
        _active[0] = buf_info

    import datetime
    _ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # --- RAW header ---
    w(sep("=", 72))
    w("THÔNG TIN TỔNG HỢP TỪ LOGS — SEED 3, 6, 9, 42, 72")
    w("Baseline + Ranker K=2, 4, 8, 16")
    w()
    w(f"Thời điểm        : {_ts}")
    w(f"Log directory    : {LOG_DIR}")
    w(f"Seeds            : {SEEDS}")
    w(f"K variants       : {K_VARIANTS}")

    # Kiểm tra file tồn tại
    w(header("0. KIỂM TRA LOG FILES"))
    all_methods = [("baseline", None)] + [("ranker", k) for k in K_VARIANTS]
    for method, k in all_methods:
        for seed in SEEDS:
            p = _log_path(method, k, seed)
            status = "OK" if p.exists() else "MISSING"
            size   = f"{p.stat().st_size / 1024:.1f} KB" if p.exists() else "—"
            w(f"  [{status:7s}] {p.name:<35s}  {size}")

    # Load tất cả data
    data: Dict[str, Optional[pd.DataFrame]] = {}
    summaries: Dict[str, dict] = {}
    for method, k in all_methods:
        for seed in SEEDS:
            rid = _run_key(method, k, seed)
            df  = _load_jsonl(_log_path(method, k, seed))
            data[rid]      = df
            summaries[rid] = summarize(df)

    w(header("1. BẢNG TÓM TẮT TỔNG QUAN — TẤT CẢ RUN"))
    w(f"  {'Run ID':<32}  {'Iters':>6}  {'MHD calls':>10}  {'Wall(min)':>10}  {'Best porosity':>14}  {'#Improve':>9}")
    w(f"  {'-'*32}  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*14}  {'-'*9}")
    for method, k in all_methods:
        for seed in SEEDS:
            rid = _run_key(method, k, seed)
            s   = summaries[rid]
            if s:
                w(f"  {rid:<32}  {s['total_iterations']:>6}  {s['total_mhd_calls']:>10,}  "
                  f"{s['total_wall_clock_min']:>10.2f}  {s['final_best_porosity']:>14.8f}  "
                  f"{s['n_improvement_iterations']:>9}")
            else:
                w(f"  {rid:<32}  {'MISSING':>6}")

    w(header("2. BASELINE — CHI TIẾT TỪNG SEED"))
    for seed in SEEDS:
        rid = _run_key("baseline", None, seed)
        df  = data[rid]
        s   = summaries[rid]
        w(subheader(f"2.{SEEDS.index(seed)+1} {rid}"))

        if df is None or not s:
            w(f"  [MISSING]\n")
            continue

        w(f"  Tổng iterations          : {s['total_iterations']}")
        w(f"  Tổng MHD calls           : {s['total_mhd_calls']:,}")
        w(f"  Tổng neighbors sinh ra   : {s['neighbors_generated_total']:,}")
        w(f"  Porosity ban đầu         : {s['initial_porosity']:.8f}")
        w(f"  Porosity tốt nhất cuối   : {s['final_best_porosity']:.8f}")
        w(f"  Cải thiện tuyệt đối      : {s['final_best_porosity'] - s['initial_porosity']:.8f}")
        w()
        w(f"  Wall-clock (giây)        : {s['total_wall_clock_sec']:.3f}")
        w(f"  Wall-clock (phút)        : {s['total_wall_clock_min']:.2f}")
        w(f"  Wall-clock (giờ)         : {s['total_wall_clock_hours']:.4f}")
        w()
        w(f"  Số iterations cải thiện  : {s['n_improvement_iterations']}")
        w(f"  Iteration cải thiện đầu  : {s['first_improvement_iter']}")
        w(f"  Iteration cải thiện cuối : {s['last_improvement_iter']}")
        w(f"  Hội tụ tại               : {s['convergence_pct']:.1f}% tổng iterations")
        w()
        w(f"  Iteration time (giây):")
        w(f"    Mean   : {s['mean_iter_time_sec']:.4f}")
        w(f"    Std    : {s['std_iter_time_sec']:.4f}")
        w(f"    Min    : {s['min_iter_time_sec']:.4f}")
        w(f"    Max    : {s['max_iter_time_sec']:.4f}")
        w(f"    Median : {s['median_iter_time_sec']:.4f}")
        w()
        w(f"  Tổng thời gian MHD       : {s['total_mhd_time_sec']:.2f}s  (mean/iter: {s['mean_mhd_time_sec']:.4f}s)")
        w(f"  Ranker time              : {s['total_ranker_time_sec']:.4f}s  (baseline = 0)")
        w(f"  Feature extract time     : {s['total_feature_time_sec']:.4f}s  (baseline = 0)")

        if s["mean_placed_count"] is not None:
            w(f"\n  Mean placed count (best move): {s['mean_placed_count']:.1f}")

        if s["move_type_counts"]:
            w(f"\n  Phân phối move type (best move chọn):")
            for mt, cnt in sorted(s["move_type_counts"].items(), key=lambda x: -x[1]):
                w(f"    {mt:<22s}: {cnt:>5} ({100*cnt/s['total_iterations']:.1f}%)")

        if s["max_ram_mb"] is not None:
            w(f"\n  RAM tiến trình (MB):")
            w(f"    Max  : {s['max_ram_mb']:.1f}")
            w(f"    Mean : {s['mean_ram_mb']:.1f}")
            w(f"    Min  : {s['min_ram_mb']:.1f}")
        if s["max_cpu_pct"] is not None:
            w(f"  CPU process (%):")
            w(f"    Max  : {s['max_cpu_pct']:.1f}")
            w(f"    Mean : {s['mean_cpu_pct']:.1f}")
        if s["max_sys_ram_pct"] is not None:
            w(f"  RAM hệ thống (%):")
            w(f"    Max  : {s['max_sys_ram_pct']:.1f}")
            w(f"    Mean : {s['mean_sys_ram_pct']:.1f}")

        # Porosity trajectory milestones
        traj = s["porosity_trajectory"]
        if traj:
            w(f"\n  Trajectory porosity (best_so_far) tại các mốc:")
            n = len(traj)
            milestones = [0, 1, 2, 4] + [n//4, n//2, 3*n//4, n-2, n-1]
            milestones = sorted(set(m for m in milestones if 0 <= m < n))
            w(f"  {'Iter':>6}  {'Best porosity':>16}  {'Current porosity':>18}")
            w(f"  {'-'*6}  {'-'*16}  {'-'*18}")
            cur_traj = s["current_porosity_trajectory"]
            for m in milestones:
                cur = cur_traj[m] if cur_traj and m < len(cur_traj) else float("nan")
                w(f"  {m+1:>6}  {traj[m]:>16.8f}  {cur:>18.8f}")

    w(header("3. RANKER — CHI TIẾT TỪNG K VÀ SEED"))
    for k in K_VARIANTS:
        w(subheader(f"3.{K_VARIANTS.index(k)+1} Ranker K={k}  (seeds {SEEDS})"))
        for seed in SEEDS:
            rid = _run_key("ranker", k, seed)
            df  = data[rid]
            s   = summaries[rid]
            w(sub2(f"{rid}"))

            if df is None or not s:
                w(f"  [MISSING]\n")
                continue

            w(f"  Tổng iterations           : {s['total_iterations']}")
            w(f"  Tổng MHD calls            : {s['total_mhd_calls']:,}  (vs baseline: {50*s['total_iterations']:,})")
            w(f"  MHD reduction             : {100*(1 - s['total_mhd_calls']/(50*s['total_iterations'])):.1f}%")
            w(f"  Tổng neighbors sinh ra    : {s['neighbors_generated_total']:,}")
            w(f"  Porosity ban đầu          : {s['initial_porosity']:.8f}")
            w(f"  Porosity tốt nhất cuối    : {s['final_best_porosity']:.8f}")
            w()
            w(f"  Wall-clock (giây)         : {s['total_wall_clock_sec']:.3f}")
            w(f"  Wall-clock (phút)         : {s['total_wall_clock_min']:.2f}")
            w(f"  Wall-clock (giờ)          : {s['total_wall_clock_hours']:.4f}")
            w()
            w(f"  Số iterations cải thiện   : {s['n_improvement_iterations']}")
            w(f"  Iteration cải thiện đầu   : {s['first_improvement_iter']}")
            w(f"  Iteration cải thiện cuối  : {s['last_improvement_iter']}")
            w(f"  Hội tụ tại                : {s['convergence_pct']:.1f}% tổng iterations")
            w()
            w(f"  Iteration time (giây):")
            w(f"    Mean   : {s['mean_iter_time_sec']:.4f}")
            w(f"    Std    : {s['std_iter_time_sec']:.4f}")
            w(f"    Median : {s['median_iter_time_sec']:.4f}")
            w()
            w(f"  Overhead XGBoost Ranker:")
            w(f"    Tổng ranker time         : {s['total_ranker_time_sec']:.4f}s")
            w(f"    Mean ranker/iter         : {s['mean_ranker_time_sec']:.6f}s")
            w(f"    Tổng feature extract     : {s['total_feature_time_sec']:.4f}s")
            w(f"    Mean feature/iter        : {s['mean_feature_time_sec']:.6f}s")
            total_overhead = s['total_ranker_time_sec'] + s['total_feature_time_sec']
            overhead_pct   = 100 * total_overhead / s['total_wall_clock_sec'] if s['total_wall_clock_sec'] > 0 else 0
            w(f"    Total overhead/run       : {total_overhead:.4f}s  ({overhead_pct:.2f}% of wall-clock)")
            w(f"    Tổng MHD time            : {s['total_mhd_time_sec']:.4f}s")

            if s["move_type_counts"]:
                w(f"\n  Phân phối move type:")
                for mt, cnt in sorted(s["move_type_counts"].items(), key=lambda x: -x[1]):
                    w(f"    {mt:<22s}: {cnt:>5} ({100*cnt/s['total_iterations']:.1f}%)")

            if s["max_ram_mb"] is not None:
                w(f"\n  RAM max (MB): {s['max_ram_mb']:.1f}  |  Mean: {s['mean_ram_mb']:.1f}")
            if s["max_cpu_pct"] is not None:
                w(f"  CPU max (%):  {s['max_cpu_pct']:.1f}  |  Mean: {s['mean_cpu_pct']:.1f}")

            traj = s["porosity_trajectory"]
            if traj:
                w(f"\n  Trajectory porosity tại các mốc:")
                n = len(traj)
                milestones = [0, 1, 2, 4] + [n//4, n//2, 3*n//4, n-2, n-1]
                milestones = sorted(set(m for m in milestones if 0 <= m < n))
                w(f"  {'Iter':>6}  {'Best porosity':>16}")
                for m in milestones:
                    w(f"  {m+1:>6}  {traj[m]:>16.8f}")
            w()

    # Switch output buffer to summary_information.txt from section 4 onwards
    switch_to_info()
    w(header("4. SO SÁNH NGANG — SEED CỐ ĐỊNH, THAY ĐỔI K"))
    for seed in SEEDS:
        w(subheader(f"4.{SEEDS.index(seed)+1} Seed {seed}: Baseline vs K=2,4,8,16"))
        base_rid = _run_key("baseline", None, seed)
        base_s   = summaries[base_rid]

        if not base_s:
            w(f"  Baseline MISSING — bỏ qua seed {seed}\n")
            continue

        base_time = base_s["total_wall_clock_sec"]
        base_mhd  = base_s["total_mhd_calls"]
        base_por  = base_s["final_best_porosity"]

        w(f"  {'Method':<22}  {'Wall(s)':>10}  {'Speedup':>8}  {'MHD':>10}  {'MHD_red%':>9}  {'Porosity':>14}  {'Por_gap':>12}")
        w(f"  {'-'*22}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*9}  {'-'*14}  {'-'*12}")

        # Baseline row
        w(f"  {'baseline':<22}  {base_time:>10.2f}  {'1.00x':>8}  {base_mhd:>10,}  {'—':>9}  {base_por:>14.8f}  {'0':>12}")

        for k in K_VARIANTS:
            rid = _run_key("ranker", k, seed)
            s   = summaries[rid]
            if not s:
                w(f"  {'ranker_K'+str(k):<22}  {'MISSING':>10}")
                continue
            speedup   = base_time / s["total_wall_clock_sec"] if s["total_wall_clock_sec"] > 0 else float("nan")
            mhd_red   = 100 * (1 - s["total_mhd_calls"] / base_mhd) if base_mhd > 0 else 0
            por_gap   = base_por - s["final_best_porosity"]
            method    = f"ranker_K{k}"
            w(f"  {method:<22}  {s['total_wall_clock_sec']:>10.2f}  {speedup:>7.2f}x  "
              f"{s['total_mhd_calls']:>10,}  {mhd_red:>8.1f}%  "
              f"{s['final_best_porosity']:>14.8f}  {por_gap:>12.8f}")
        w()

    w(header("5. SO SÁNH NGANG — K CỐ ĐỊNH, THAY ĐỔI SEED"))
    for method, k in [("baseline", None)] + [("ranker", kk) for kk in K_VARIANTS]:
        label = "baseline" if method == "baseline" else f"ranker_K{k}"
        w(subheader(f"5.{([('baseline',None)]+[('ranker',kk) for kk in K_VARIANTS]).index((method,k))+1} {label}: seed 3 vs 6 vs 9"))

        rows_s = [(seed, summaries[_run_key(method, k, seed)]) for seed in SEEDS]
        valid  = [(seed, s) for seed, s in rows_s if s]

        if len(valid) < 2:
            w(f"  Không đủ dữ liệu để so sánh seeds\n")
            continue

        # Table
        w(f"  {'Seed':>6}  {'Wall(s)':>10}  {'Wall(min)':>10}  {'MHD calls':>10}  {'Best porosity':>14}  {'#Improve':>9}  {'Conv%':>6}")
        w(f"  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*14}  {'-'*9}  {'-'*6}")
        for seed, s in valid:
            w(f"  {seed:>6}  {s['total_wall_clock_sec']:>10.2f}  {s['total_wall_clock_min']:>10.2f}  "
              f"{s['total_mhd_calls']:>10,}  {s['final_best_porosity']:>14.8f}  "
              f"{s['n_improvement_iterations']:>9}  {s['convergence_pct']:>6.1f}%")

        # Cross-seed stats
        times = np.array([s["total_wall_clock_sec"] for _, s in valid])
        pors  = np.array([s["final_best_porosity"]  for _, s in valid])
        mhds  = np.array([s["total_mhd_calls"]       for _, s in valid])
        w(f"\n  Cross-seed statistics:")
        w(f"    Wall-clock: mean={np.mean(times):.2f}s  std={np.std(times):.2f}s  cv={100*np.std(times)/np.mean(times):.1f}%")
        w(f"    Porosity  : mean={np.mean(pors):.8f}  std={np.std(pors):.8f}  range={pors.max()-pors.min():.8f}")
        w(f"    MHD calls : mean={np.mean(mhds):.0f}  std={np.std(mhds):.0f}")
        w()

    w(header("6. OVERHEAD XGBoost RANKER — PHÂN TÍCH THEO K VÀ SEED"))
    w(f"  {'Run ID':<32}  {'K':>3}  {'Ranker(s)':>10}  {'Feat(s)':>8}  {'MHD(s)':>8}  {'Total(s)':>10}  {'OH%':>6}")
    w(f"  {'-'*32}  {'-'*3}  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*10}  {'-'*6}")
    for k in K_VARIANTS:
        for seed in SEEDS:
            rid = _run_key("ranker", k, seed)
            s   = summaries[rid]
            if not s:
                continue
            total    = s["total_wall_clock_sec"]
            overhead = s["total_ranker_time_sec"] + s["total_feature_time_sec"]
            oh_pct   = 100 * overhead / total if total > 0 else 0
            w(f"  {rid:<32}  {k:>3}  {s['total_ranker_time_sec']:>10.4f}  "
              f"{s['total_feature_time_sec']:>8.4f}  {s['total_mhd_time_sec']:>8.2f}  "
              f"{total:>10.2f}  {oh_pct:>5.2f}%")

    # Mean overhead by K
    w(f"\n  Trung bình overhead theo K (trên các seeds có dữ liệu):")
    w(f"  {'K':>3}  {'Mean ranker(s)':>15}  {'Mean feat(s)':>14}  {'Mean total OH%':>15}")
    w(f"  {'-'*3}  {'-'*15}  {'-'*14}  {'-'*15}")
    for k in K_VARIANTS:
        valid_rows = [summaries[_run_key("ranker", k, seed)] for seed in SEEDS
                      if summaries.get(_run_key("ranker", k, seed))]
        if not valid_rows:
            continue
        mr = np.mean([r["total_ranker_time_sec"] for r in valid_rows])
        mf = np.mean([r["total_feature_time_sec"] for r in valid_rows])
        oh = np.mean([(r["total_ranker_time_sec"]+r["total_feature_time_sec"])/r["total_wall_clock_sec"]*100
                      for r in valid_rows])
        w(f"  {k:>3}  {mr:>15.4f}  {mf:>14.4f}  {oh:>14.2f}%")

    w(header("7. CHẤT LƯỢNG NGHIỆM — PHÂN TÍCH POROSITY"))

    w(subheader("7.1 Porosity tốt nhất — tất cả runs"))
    all_pors = {}
    for method, k in all_methods:
        for seed in SEEDS:
            rid = _run_key(method, k, seed)
            s   = summaries[rid]
            if s:
                all_pors[rid] = s["final_best_porosity"]

    if all_pors:
        best_run  = max(all_pors, key=all_pors.get)
        worst_run = min(all_pors, key=all_pors.get)
        w(f"  Run tốt nhất  : {best_run}  →  {all_pors[best_run]:.8f}")
        w(f"  Run kém nhất  : {worst_run}  →  {all_pors[worst_run]:.8f}")
        w(f"  Range         : {all_pors[best_run] - all_pors[worst_run]:.8f}")

    w(subheader("7.2 Porosity loss của Ranker so với Baseline — theo seed"))
    for seed in SEEDS:
        base_rid = _run_key("baseline", None, seed)
        base_s   = summaries[base_rid]
        if not base_s:
            continue
        base_por = base_s["final_best_porosity"]
        w(f"\n  Seed {seed} — Baseline: {base_por:.8f}")
        for k in K_VARIANTS:
            rid = _run_key("ranker", k, seed)
            s   = summaries[rid]
            if not s:
                w(f"    K={k:>2}: MISSING")
                continue
            loss    = base_por - s["final_best_porosity"]
            loss_pct = 100 * loss / base_por if base_por > 0 else 0
            w(f"    K={k:>2}: {s['final_best_porosity']:.8f}  loss={loss:.8f}  ({loss_pct:.4f}%)")

    w(header("8. HỘI TỤ — PHÂN TÍCH THEO K VÀ SEED"))
    w(f"  {'Run ID':<32}  {'#Iters':>7}  {'First_imp':>9}  {'Last_imp':>9}  {'N_imp':>6}  {'Conv%':>6}")
    w(f"  {'-'*32}  {'-'*7}  {'-'*9}  {'-'*9}  {'-'*6}  {'-'*6}")
    for method, k in all_methods:
        for seed in SEEDS:
            rid = _run_key(method, k, seed)
            s   = summaries[rid]
            if not s:
                continue
            w(f"  {rid:<32}  {s['total_iterations']:>7}  {s['first_improvement_iter']:>9}  "
              f"{s['last_improvement_iter']:>9}  {s['n_improvement_iterations']:>6}  "
              f"{s['convergence_pct']:>5.1f}%")

    w(header("9. TÀI NGUYÊN HỆ THỐNG — RAM & CPU"))
    w(f"  {'Run ID':<32}  {'RAM max(MB)':>12}  {'RAM mean(MB)':>13}  {'CPU max(%)':>11}  {'CPU mean(%)':>12}")
    w(f"  {'-'*32}  {'-'*12}  {'-'*13}  {'-'*11}  {'-'*12}")
    for method, k in all_methods:
        for seed in SEEDS:
            rid = _run_key(method, k, seed)
            s   = summaries[rid]
            if not s or s["max_ram_mb"] is None:
                continue
            w(f"  {rid:<32}  {s['max_ram_mb']:>12.1f}  {s['mean_ram_mb']:>13.1f}  "
              f"{s['max_cpu_pct']:>11.1f}  {s['mean_cpu_pct']:>12.1f}")

    w(header("10. KEY FINDINGS — TÓM TẮT KẾT QUẢ"))

    # Compute aggregated stats
    base_times_all = [summaries[_run_key("baseline", None, s)]["total_wall_clock_sec"]
                      for s in SEEDS if summaries.get(_run_key("baseline", None, s))]
    base_pors_all  = [summaries[_run_key("baseline", None, s)]["final_best_porosity"]
                      for s in SEEDS if summaries.get(_run_key("baseline", None, s))]

    if base_times_all:
        w(f"  Baseline (seeds {[s for s in SEEDS if summaries.get(_run_key('baseline', None, s))]}):")
        w(f"    Mean wall-clock : {np.mean(base_times_all):.2f}s ({np.mean(base_times_all)/60:.2f} min)")
        w(f"    Mean porosity   : {np.mean(base_pors_all):.8f}")
        w(f"    Std porosity    : {np.std(base_pors_all):.8f}")

    w()
    w(f"  Speedup thực nghiệm vs baseline (trung bình trên seeds):")
    for k in K_VARIANTS:
        valid = [summaries[_run_key("ranker", k, s)] for s in SEEDS
                 if summaries.get(_run_key("ranker", k, s))]
        if not valid or not base_times_all:
            continue
        mean_t    = np.mean([r["total_wall_clock_sec"] for r in valid])
        speedup   = np.mean(base_times_all) / mean_t
        por_loss  = np.mean(base_pors_all)  - np.mean([r["final_best_porosity"] for r in valid])
        por_loss_pct = 100 * por_loss / np.mean(base_pors_all) if np.mean(base_pors_all) > 0 else 0
        theo_speedup = 50.0 / k
        w(f"    K={k:>2}: speedup_actual={speedup:.2f}x  speedup_theo={theo_speedup:.1f}x  "
          f"efficiency={100*speedup/theo_speedup:.0f}%  porosity_loss={por_loss:.8f}({por_loss_pct:.4f}%)")

    w()
    w(sep("=", 72))
    w("END OF LOG INFO REPORT")
    w(sep("=", 72))

    raw_content  = buf_raw.getvalue()
    info_content = buf_info.getvalue()

    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_RAW, "w", encoding="utf-8") as f:
        f.write(raw_content)
    print(f"[OK] summary_raw.txt     saved -> {OUT_RAW}  ({len(raw_content)//1024} KB)")

    OUT_INFO.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_INFO, "w", encoding="utf-8") as f:
        f.write(info_content)
    print(f"[OK] summary_information.txt saved -> {OUT_INFO}  ({len(info_content)//1024} KB)")


if __name__ == "__main__":
    main()
