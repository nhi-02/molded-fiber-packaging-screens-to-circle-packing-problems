"""
train.py — Optimize + Train XGBoost Ranker.

Mỗi lần chạy file này:
  1. Load train/val data từ rankerXGB/config.py
  2. Chạy Optuna tìm best hyperparameter (tham chiếu optimize_xgb.py)
  3. Train lại model với best params + full early stopping
  4. Lưu model → cfg.MODEL_PATH  (dùng bởi run_ranker.py)
  5. Lưu params → rankerXGB/runs/<timestamp>_<run_name>/params.json

Usage:
    # Chạy đầy đủ 100 trials:
    python rankerXGB/train.py

    # Smoke test nhanh:
    python rankerXGB/train.py --trials 10

    # Đặt tên cho lần chạy:
    python rankerXGB/train.py --run-name "v2_n20000_box120"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler

import rankerXGB.config as cfg
from rankerXGB.utils.features import FEATURE_COLS
from rankerXGB.utils.metrics import ndcg_at_k, hit_at_k, topk_regret, random_topk_regret
from rankerXGB.optimize_xgb import (
    make_objective,
    N_TRIALS,
    MAX_ROUNDS,
    EARLY_STOPPING,
    SEED,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

RUNS_DIR = Path(__file__).parent / "runs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_dmatrix(df: pd.DataFrame) -> xgb.DMatrix:
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df["relevance"].values.astype(np.float32)
    dm = xgb.DMatrix(X, label=y, feature_names=FEATURE_COLS)
    dm.set_group(df.groupby("group_id", sort=True).size().values)
    return dm


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Optimize + train XGBoost Ranker, ghi lịch sử mỗi lần chạy."
    )
    p.add_argument(
        "--trials", type=int, default=N_TRIALS,
        help=f"Số Optuna trials (default={N_TRIALS}). Dùng --trials 10 để smoke test.",
    )
    p.add_argument(
        "--run-name", type=str, default=None,
        help="Nhãn cho lần chạy này, ví dụ 'v2_n20000_box120'. "
             "Dùng timestamp nếu không đặt.",
    )
    args = p.parse_args()

    radii = np.load(str(cfg.RADII_PATH))
    n_circles = len(radii)

    ts       = time.strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"N{n_circles}"
    run_dir  = RUNS_DIR / f"{ts}_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Load data
    # -----------------------------------------------------------------------
    train_df = pd.read_parquet(str(cfg.TRAIN_PATH))
    val_df   = pd.read_parquet(str(cfg.VAL_PATH))
    dtrain   = make_dmatrix(train_df)
    dval     = make_dmatrix(val_df)

    print(f"Run         : {run_name}  ({ts})")
    print(f"Train       : {len(train_df)} rows, {train_df['group_id'].nunique()} groups")
    print(f"Val         : {len(val_df)} rows,   {val_df['group_id'].nunique()} groups")
    print(f"Run dir     : {run_dir}")

    # -----------------------------------------------------------------------
    # 2. Optuna search
    # -----------------------------------------------------------------------
    print(f"\nOptuna: {args.trials} trials  (seed={SEED})")
    print("-" * 50)

    sampler = TPESampler(seed=SEED)
    pruner  = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=30)
    study   = optuna.create_study(
        direction  = "maximize",
        sampler    = sampler,
        pruner     = pruner,
        study_name = f"xgb_ranker_{run_name}",
    )

    t_opt0 = time.time()
    study.optimize(
        make_objective(dtrain, dval),
        n_trials          = args.trials,
        show_progress_bar = True,
    )
    opt_elapsed = time.time() - t_opt0

    best = study.best_trial
    print(f"\nBest trial  : #{best.number}")
    print(f"Val ndcg@8  : {best.value:.6f}")
    print(f"Best round  : {best.user_attrs.get('best_round', '?')}")
    print(f"Optuna time : {opt_elapsed:.0f}s")
    print("\nBest params:")
    for k, v in best.params.items():
        print(f"  {k:<22s}: {v}")

    # Lưu study CSV vào run_dir
    trials_df = study.trials_dataframe()
    trials_df.to_csv(str(run_dir / "study_results.csv"), index=False)

    # -----------------------------------------------------------------------
    # 3. Retrain với best params
    # -----------------------------------------------------------------------
    best_params = {
        "objective":   "rank:ndcg",
        "eval_metric": ["ndcg@8"],
        "seed":        SEED,
        "verbosity":   1,
        **best.params,
    }

    evals_result: dict = {}
    t_train0 = time.time()
    best_model = xgb.train(
        params                = best_params,
        dtrain                = dtrain,
        num_boost_round       = MAX_ROUNDS,
        evals                 = [(dtrain, "train"), (dval, "val")],
        early_stopping_rounds = EARLY_STOPPING,
        evals_result          = evals_result,
        verbose_eval          = 10,
    )
    train_elapsed = time.time() - t_train0

    final_ndcg8 = evals_result["val"]["ndcg@8"][best_model.best_iteration]
    print(f"\nFinal model  best_round={best_model.best_iteration}"
          f"  ndcg@8={final_ndcg8:.6f}  train_time={train_elapsed:.0f}s")

    # -----------------------------------------------------------------------
    # 4. Lưu model
    # -----------------------------------------------------------------------
    model_name = f"xgb_ranker_{ts}_N{n_circles}.json"
    archive_model_path = run_dir / model_name
    best_model.save_model(str(archive_model_path))
    
    cfg.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_model.save_model(str(cfg.MODEL_PATH))
    
    print(f"Model archived: {archive_model_path}")
    print(f"Model active  : {cfg.MODEL_PATH}")

    # Feature importance
    fi    = best_model.get_score(importance_type="gain")
    total = sum(fi.values()) or 1.0
    top5  = sorted(fi.items(), key=lambda x: -x[1])[:5]
    fi_dict = {k: round(v / total, 4) for k, v in fi.items()}

    print("\nTop 5 feature importances (gain fraction):")
    for feat, gain in top5:
        print(f"  {feat:<25s}  {gain/total:.4f}")

    # -----------------------------------------------------------------------
    # 5. Snapshot params → run_dir/params.json
    # -----------------------------------------------------------------------
    snapshot = {
        "timestamp":      ts,
        "run_name":       run_name,
        "val_ndcg8":      round(final_ndcg8, 6),
        "best_round":     int(best_model.best_iteration),
        "n_trials":       args.trials,
        "best_trial_no":  int(best.number),
        "opt_elapsed_sec": round(opt_elapsed, 1),
        "train_elapsed_sec": round(train_elapsed, 1),
        "params":         best_params,
        "feature_importance_gain": fi_dict,
        "data": {
            "train_rows":   int(len(train_df)),
            "val_rows":     int(len(val_df)),
            "train_groups": int(train_df["group_id"].nunique()),
            "val_groups":   int(val_df["group_id"].nunique()),
            "train_path":   str(cfg.TRAIN_PATH),
            "val_path":     str(cfg.VAL_PATH),
        },
        "model_active_path":  str(cfg.MODEL_PATH),
        "model_archive_path": str(archive_model_path),
    }

    params_path = run_dir / "params.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)
    print(f"Params saved: {params_path}")

    # Biểu đồ hội tụ (optional)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = optuna.visualization.matplotlib.plot_optimization_history(study)
        plt.tight_layout()
        fig_path = run_dir / "optimization_history.png"
        plt.savefig(str(fig_path), dpi=120)
        plt.close()
        print(f"Plot saved  : {fig_path}")
    except Exception:
        pass

    # -----------------------------------------------------------------------
    # 6. Offline Evaluation on Test Set
    # -----------------------------------------------------------------------
    print("\n[Evaluation] Running offline metrics on test set...")
    test_df = pd.read_parquet(str(cfg.TEST_PATH))
    X_test = test_df[FEATURE_COLS].values.astype(np.float32)
    dtest = xgb.DMatrix(X_test, feature_names=FEATURE_COLS)
    preds = best_model.predict(dtest)
    test_df = test_df.copy()
    test_df["pred_score"] = preds
    
    K = cfg.EVAL_K
    rng_eval = np.random.default_rng(42)
    hits, regrets, ndcgs, rand_regrets = [], [], [], []
    for _, grp in test_df.groupby("group_id"):
        true_rel = grp["relevance"].values.astype(float)
        true_por = grp["porosity"].values.astype(float)
        pred_sc  = grp["pred_score"].values.astype(float)
        k_eff    = min(K, len(grp))
        hits.append(hit_at_k(true_por, pred_sc, k_eff))
        regrets.append(topk_regret(true_por, pred_sc, k_eff))
        ndcgs.append(ndcg_at_k(true_rel, pred_sc, k_eff))
        rand_regrets.append(random_topk_regret(true_por, k_eff, cfg.RANDOM_BASELINE_DRAWS, rng_eval))
        
    mean_ndcg = float(np.mean(ndcgs))
    hit_rate = float(np.mean(hits))
    mean_regret = float(np.mean(regrets))
    med_regret = float(np.median(regrets))
    max_regret = float(np.max(regrets))
    rnd_regret = float(np.mean(rand_regrets))
    improvement = (1.0 - mean_regret / rnd_regret) * 100 if rnd_regret > 0 else float("nan")

    eval_txt = (
        "======================================================\n"
        f"XGBoost Ranker -- Test Set Results (K={K})\n"
        "======================================================\n"
        f"N test groups:       {test_df['group_id'].nunique()}\n"
        f"Mean group size:     {len(test_df)/test_df['group_id'].nunique():.1f}\n"
        f"Mean NDCG@{K}:         {mean_ndcg:.4f}\n"
        f"Hit@{K} rate:          {hit_rate:.4f}\n"
        f"Mean top-K regret:   {mean_regret:.6f}\n"
        f"Median top-K regret: {med_regret:.6f}\n"
        f"Max top-K regret:    {max_regret:.6f}\n\n"
        f"Random baseline mean regret: {rnd_regret:.6f}\n"
        f"XGBoost vs Random improvement: {improvement:.1f}%\n"
        "======================================================\n"
    )
    
    eval_txt_path = run_dir / "evaluation.txt"
    with open(eval_txt_path, "w", encoding="utf-8") as f:
        f.write(eval_txt)
    
    print(eval_txt)
    print(f"Evaluation saved to: {eval_txt_path}")

    print("\n=== DONE ===")
    print(f"  val ndcg@8 = {final_ndcg8:.6f}")
    print(f"  Model      : {cfg.MODEL_PATH}")
    print(f"  Run dir    : {run_dir}")


if __name__ == "__main__":
    main()
