"""
ts_ranker_integration.py — Stage 3 benchmark runner.

Wraps the existing TabuSearch to insert an XGBoost Ranker filter between
candidate generation and MHD evaluation. No existing file is modified.

Two modes:
  baseline  (K=None)  all M neighbors evaluated with MHD
  ranker    (K=int)   ranker scores M candidates, top-K sent to MHD
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Stage1Config
from src.core.tabu_search import TabuSearch, MoveResult
import rankerXGB.config as mcfg
from rankerXGB.utils.features import FEATURE_COLS, extract_features_single

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# NullDatasetWriter — satisfies TabuSearch's writer interface without I/O
# ---------------------------------------------------------------------------

class NullDatasetWriter:
    """No-op DatasetWriter for Stage 3 (benchmark only, no data collection)."""

    def record(self, **kwargs: Any) -> None:
        pass

    def save_best(self, order: np.ndarray, result: Any) -> None:
        pass

    def next_sample_id(self) -> int:
        return 0

    def __enter__(self) -> "NullDatasetWriter":
        return self

    def __exit__(self, *args: Any) -> None:
        pass


# ---------------------------------------------------------------------------
# Stage2TSRunner
# ---------------------------------------------------------------------------

class Stage2TSRunner:
    """
    MHD+TS benchmark loop for Stage 3.

    Parameters
    ----------
    base_radii   : fixed radius array from Stage 1
    stage1_cfg   : geometry and TS hyperparameters (same as Stage 1 run)
    K            : None → baseline (all M evaluated);  int → top-K filter
    run_id       : label written into every JSONL record
    log_path     : output JSONL file (flushed after every iteration)
    ranker_path  : path to xgb_ranker.json (required when K is not None)
    seed         : RNG seed passed to TabuSearch
    """

    def __init__(
        self,
        base_radii: np.ndarray,
        stage1_cfg: Stage1Config,
        K: Optional[int],
        run_id: str,
        log_path: str | Path,
        ranker_path: Optional[str | Path] = None,
        seed: int = 42,
        dataset_writer: Optional[Any] = None,
    ) -> None:
        self._K = K
        self._run_id = run_id
        self._log_path = Path(log_path)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._base_radii = base_radii
        self._writer = dataset_writer

        if K is not None:
            if ranker_path is None:
                raise ValueError("ranker_path required when K is set")
            self._ranker: Optional[xgb.Booster] = xgb.Booster()
            self._ranker.load_model(str(ranker_path))
            logger.info("Ranker loaded from %s", ranker_path)
        else:
            self._ranker = None

        rng = np.random.default_rng(seed)
        ckpt_dir = self._log_path.parent / f"_ckpt_{run_id}"
        self._ts = TabuSearch(
            base_radii=base_radii,
            cfg=stage1_cfg,
            dataset_writer=NullDatasetWriter(),
            checkpoint_dir=ckpt_dir,
            rng=rng,
        )
        self._cfg = stage1_cfg
        self._M = (
            stage1_cfg.N_GROUP_BREAKPOINT
            + stage1_cfg.N_GROUP_LOW_DENSITY
            + stage1_cfg.N_GROUP_WINDOW_SHUFFLE
            + stage1_cfg.N_GROUP_RANDOM_SWAP
        )

        # Save base_radii once if writer provided
        if self._writer is not None:
            self._writer.save_base_radii(self._base_radii)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def run(self, n_iterations: int) -> Dict[str, Any]:
        """
        Execute the benchmark loop.

        Returns a summary dict with final metrics.
        Writes one JSONL record per iteration to log_path (flushed immediately).
        """
        ts = self._ts
        run_id = self._run_id

        with open(self._log_path, "w", encoding="utf-8") as log_fh:
            # Evaluate initial solution (iteration 0)
            logger.info("[%s] Evaluating initial solution …", run_id)
            init_order = ts.current_order
            init_result = ts.placer.place(
                self._base_radii[init_order],
                original_indices=init_order,
                compute_density=True,
            )
            ts.current_result = init_result
            ts.best_result = init_result
            ts.best_order = init_order.copy()
            logger.info(
                "[%s] Initial porosity=%.6f  placed=%d",
                run_id, init_result.porosity, init_result.placed_count,
            )

            # Record initial solution
            if self._writer is not None:
                self._writer.record(
                    order=init_order,
                    result=init_result,
                    iteration=0,
                    neighbor_id=None,
                    move_type="initial",
                    move_detail={},
                    is_best_so_far=True,
                    source="initial",
                )
                self._writer.save_best(init_order, init_result)

            wall_start = time.time()
            last_best_iter = 0
            _proc = psutil.Process()
            _proc.cpu_percent(interval=None)  # prime; first call always returns 0.0

            for it in range(1, n_iterations + 1):
                ts.iteration = it
                iter_t0 = time.perf_counter()
                parent_porosity = ts.best_result.porosity

                # --- Generate M candidate moves (no MHD yet) ---
                candidates: List[MoveResult] = ts._generate_neighbors()
                if not candidates:
                    logger.warning("[%s] iter=%d: no candidates; skipping.", run_id, it)
                    continue

                # --- Ranker filter (ranker runs only) ---
                feat_elapsed = 0.0
                rank_elapsed = 0.0

                if self._K is not None:
                    top_k, feat_elapsed, rank_elapsed = self._rank_and_filter(
                        candidates, it, parent_porosity, last_best_iter
                    )
                else:
                    top_k = candidates

                # --- MHD evaluation on top-K (or all M for baseline) ---
                mhd_t0 = time.perf_counter()
                evaluated = self._evaluate_with_mhd(top_k, ts.best_result.porosity, it)
                mhd_elapsed = time.perf_counter() - mhd_t0

                # --- Select best neighbor ---
                evaluated.sort(key=lambda m: m.result.porosity, reverse=True)
                best_move = evaluated[0]

                improved = best_move.result.porosity > ts.best_result.porosity
                if improved:
                    ts.best_result = best_move.result
                    ts.best_order = best_move.order.copy()
                    last_best_iter = it
                    if self._writer is not None:
                        self._writer.save_best(best_move.order, best_move.result)

                # Move to best neighbor (ALLOW_SIDEWAYS=True means always accept)
                ts.current_order = best_move.order.copy()
                ts.current_result = best_move.result
                ts._add_tabu(best_move.tabu_keys)
                ts._best_history.append(ts.best_result.porosity)

                iter_elapsed = time.perf_counter() - iter_t0
                wall_elapsed = time.time() - wall_start

                # --- System resource snapshot ---
                mem_info = _proc.memory_info()
                ram_mb = round(mem_info.rss / 1_048_576, 1)
                cpu_pct = round(_proc.cpu_percent(interval=None), 1)
                sys_ram_pct = round(psutil.virtual_memory().percent, 1)

                # --- Write JSONL record ---
                record = {
                    "run_id": run_id,
                    "iteration": it,
                    "wall_clock_sec": round(wall_elapsed, 3),
                    "iteration_time_sec": round(iter_elapsed, 3),
                    "mhd_total_time_sec": round(mhd_elapsed, 3),
                    "ranker_time_sec": round(rank_elapsed, 4),
                    "feature_extract_time_sec": round(feat_elapsed, 4),
                    "neighbors_generated": len(candidates),
                    "neighbors_evaluated_by_mhd": len(top_k),
                    "current_best_porosity": round(ts.current_result.porosity, 8),
                    "best_so_far_porosity": round(ts.best_result.porosity, 8),
                    "is_improvement": improved,
                    "best_move_type": best_move.move_type,
                    "best_placed_count": best_move.result.placed_count,
                    "ram_process_mb": ram_mb,
                    "cpu_process_pct": cpu_pct,
                    "ram_system_pct": sys_ram_pct,
                }
                log_fh.write(json.dumps(record) + "\n")
                log_fh.flush()

                logger.info(
                    "[%s] iter=%d/%d  best=%.6f  cur=%.6f  "
                    "MHD=%d  feat=%.2fs  rank=%.3fs  mhd=%.1fs  wall=%.0fs",
                    run_id, it, n_iterations,
                    ts.best_result.porosity, ts.current_result.porosity,
                    len(top_k), feat_elapsed, rank_elapsed, mhd_elapsed, wall_elapsed,
                )

                # --- Convergence check ---
                if ts._has_converged():
                    logger.info("[%s] Converged at iter=%d.", run_id, it)
                    break

        return {
            "run_id": run_id,
            "iterations_completed": ts.iteration,
            "final_best_porosity": ts.best_result.porosity if ts.best_result else 0.0,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _evaluate_with_mhd(
        self,
        candidates: List[MoveResult],
        best_porosity: float,
        iteration: int = 0,
    ) -> List[MoveResult]:
        """Run MHD on each candidate; apply aspiration criterion; optionally record samples."""
        ts = self._ts
        evaluated: List[MoveResult] = []

        for nb_id, move in enumerate(candidates):
            result = ts.placer.place(
                self._base_radii[move.order],
                original_indices=move.order,
                compute_density=True,
            )
            move.result = result

            if self._writer is not None:
                self._writer.record(
                    order=move.order,
                    result=result,
                    iteration=iteration,
                    neighbor_id=nb_id,
                    move_type=move.move_type,
                    move_detail=move.move_detail,
                    is_best_so_far=result.porosity > best_porosity,
                    source="tabu_neighbor",
                )

            # Aspiration: tabu move is allowed if it beats the global best
            any_tabu = any(ts._is_tabu(k) for k in move.tabu_keys)
            if any_tabu and result.porosity <= best_porosity:
                continue
            evaluated.append(move)

        return evaluated if evaluated else candidates  # safety: never return empty

    def _rank_and_filter(
        self,
        candidates: List[MoveResult],
        it: int,
        parent_porosity: float,
        last_best_iter: int,
    ) -> Tuple[List[MoveResult], float, float]:
        """
        Extract features for all M candidates, score with ranker, return top-K.

        Returns (top_k_candidates, feat_elapsed_sec, rank_elapsed_sec).
        Candidates for which features cannot be extracted get score -inf
        and are ranked last.
        """
        # Feature extraction
        feat_t0 = time.perf_counter()
        rows: List[List[float]] = []
        valid_idx: List[int] = []

        for i, move in enumerate(candidates):
            feat = extract_features_single(
                sample_meta={
                    "iteration": it,
                    "neighbor_id": i,
                    "move_type": move.move_type,
                    "move_detail": move.move_detail,
                    "sample_id": i,
                    # Passthrough fields — not used by model, required by function signature
                    "porosity": 0.0,
                    "placed_count": 0,
                    "skipped_count": 0,
                    "n_stop": 0,
                    "total_circle_area": 0.0,
                    "runtime_sec": 0.0,
                    "is_best_so_far": False,
                },
                order=move.order,
                parent_porosity=parent_porosity,
                last_best_iter=last_best_iter,
                radii_global=self._base_radii,
                move_type_map=mcfg.MOVE_TYPE_MAP,
                window_radius=mcfg.WINDOW_RADIUS,
            )
            if feat is not None:
                rows.append([feat[col] for col in FEATURE_COLS])
                valid_idx.append(i)

        feat_elapsed = time.perf_counter() - feat_t0

        if not rows:
            # No features extractable — fall back to taking first K candidates
            K = min(self._K, len(candidates))  # type: ignore[arg-type]
            return candidates[:K], feat_elapsed, 0.0

        # Ranker scoring
        rank_t0 = time.perf_counter()
        X = np.array(rows, dtype=np.float32)
        dm = xgb.DMatrix(X, feature_names=FEATURE_COLS)
        scores = self._ranker.predict(dm)  # type: ignore[union-attr]
        rank_elapsed = time.perf_counter() - rank_t0

        # Map scores back to full candidate list; unscored → -inf (ranked last)
        full_scores = np.full(len(candidates), -np.inf)
        for local_i, cand_i in enumerate(valid_idx):
            full_scores[cand_i] = float(scores[local_i])

        K = min(self._K, len(candidates))  # type: ignore[arg-type]
        top_k_idx = np.argsort(full_scores)[-K:][::-1]  # highest score first
        return [candidates[j] for j in top_k_idx], feat_elapsed, rank_elapsed
