"""
optimize_xgb.py — Static Optuna search space for XGBoost Ranker.

File này chỉ định nghĩa search space và objective factory.
KHÔNG chạy trực tiếp — import vào train.py để sử dụng.

Thay đổi search space tại đây khi muốn điều chỉnh vùng tìm kiếm hyperparameter.
"""
from __future__ import annotations

import optuna
import xgboost as xgb

# ---------------------------------------------------------------------------
# Optuna study constants
# ---------------------------------------------------------------------------

N_TRIALS: int        = 100   # số trial Optuna mỗi lần chạy
MAX_ROUNDS: int      = 500   # max boosting rounds mỗi trial
EARLY_STOPPING: int  = 50    # dừng sớm nếu val không cải thiện
SEED: int            = 42    # seed cố định để trial reproducible


# ---------------------------------------------------------------------------
# Objective factory
# ---------------------------------------------------------------------------

def make_objective(dtrain: xgb.DMatrix, dval: xgb.DMatrix):
    """
    Trả về hàm objective cho Optuna.

    Tách thành factory để dtrain/dval được capture qua closure,
    tránh biến global — train.py có thể truyền bất kỳ DMatrix nào.

    Parameters
    ----------
    dtrain : DMatrix train split
    dval   : DMatrix validation split

    Returns
    -------
    objective : Callable[[optuna.Trial], float]
        Hàm objective trả về val ndcg@8 tốt nhất của trial.
    """
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective":        "rank:ndcg",
            "eval_metric":      "ndcg@8",
            "eta":              trial.suggest_float("eta",              0.01, 0.3,  log=True),
            "max_depth":        trial.suggest_int  ("max_depth",        3,    8),
            "min_child_weight": trial.suggest_int  ("min_child_weight", 3,    50),
            "subsample":        trial.suggest_float("subsample",        0.5,  1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4,  1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha",        1e-4, 10.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda",       1e-2, 20.0, log=True),
            "seed":             SEED,
            "verbosity":        0,
        }

        pruning_cb = optuna.integration.XGBoostPruningCallback(trial, "val-ndcg@8")
        evals_result: dict = {}
        model = xgb.train(
            params                = params,
            dtrain                = dtrain,
            num_boost_round       = MAX_ROUNDS,
            evals                 = [(dval, "val")],
            early_stopping_rounds = EARLY_STOPPING,
            evals_result          = evals_result,
            callbacks             = [pruning_cb],
            verbose_eval          = False,
        )
        best_score = max(evals_result["val"]["ndcg@8"])
        trial.set_user_attr("best_round", model.best_iteration)
        return best_score

    return objective
