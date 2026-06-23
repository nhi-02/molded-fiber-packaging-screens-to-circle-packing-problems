"""
Tabu Search optimizer for circle-packing permutations (Stage 1).

Operates on an integer permutation (order) over base_radii.
Every candidate neighbour is evaluated by the real MHD placer — no surrogate.

Stage-3 hook points are marked with # STAGE2-HOOK so they are easy to locate
when adding LSTM-based surrogate filtering later.
"""
from __future__ import annotations

import logging
import math
import pickle
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from src.config import Stage1Config, DEFAULT_CONFIG
from src.core.mhd_placer import MHDPlacer, MHDResult
from src.core.mhd_placer_fast import FastMHDPlacer
from src.utils.dataset_writer import DatasetWriter

logger = logging.getLogger(__name__)


# Move descriptors
@dataclass
class MoveResult:
    order: np.ndarray
    result: MHDResult
    move_type: str
    move_detail: Dict[str, Any]
    tabu_keys: List[Tuple[int, int]]   # swap pairs to forbid


# Checkpoint state
@dataclass
class CheckpointState:
    current_order: np.ndarray
    best_order: np.ndarray
    current_porosity: float
    best_porosity: float
    tabu_list: List[Tuple[int, int]]   # ordered list (oldest first)
    iteration: int
    no_improve_count: int
    next_sample_id: int
    rng_state: Any


# TabuSearch
class TabuSearch:
    """
    Parameters
    ----------
    base_radii :
        Fixed array of N radii (never mutated).
    cfg :
        Stage1Config.
    dataset_writer :
        Open DatasetWriter for recording every evaluation.
    checkpoint_dir :
        Path to save / load checkpoints.
    initial_order :
        If given, start from this permutation; otherwise built from cfg.INITIAL_ORDER.
    rng :
        Optional seeded numpy random generator.
    """

    def __init__(
        self,
        base_radii: np.ndarray,
        cfg: Stage1Config,
        dataset_writer: DatasetWriter,
        checkpoint_dir: str | Path,
        initial_order: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.base_radii = base_radii
        self.cfg = cfg
        self.writer = dataset_writer
        self.ckpt_dir = Path(checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.placer = FastMHDPlacer(cfg)
        self.rng = rng if rng is not None else np.random.default_rng(cfg.RANDOM_SEED)

        N = len(base_radii)
        self.N = N

        # Build or use initial order
        if initial_order is not None:
            self.current_order: np.ndarray = initial_order.copy()
        else:
            self.current_order = self._build_initial_order()

        # Tabu structures
        self._tabu_queue: Deque[Tuple[int, int]] = deque()
        self._tabu_set: Set[Tuple[int, int]] = set()

        # State (overwritten on resume)
        self.iteration = 0
        self.current_result: Optional[MHDResult] = None
        self.best_order: np.ndarray = self.current_order.copy()
        self.best_result: Optional[MHDResult] = None
        self._t_start = time.perf_counter()

        # Sliding window của best porosity để kiểm tra hội tụ
        self._best_history: Deque[float] = deque(maxlen=cfg.CONVERGENCE_WINDOW)

    # Public
    def run(self) -> Tuple[np.ndarray, MHDResult]:
        """
        Execute the Tabu Search loop.
        Returns (best_order, best_result).
        """
        cfg = self.cfg

        # Evaluate initial solution if not resumed
        if self.current_result is None:
            logger.info("Evaluating initial solution …")
            self.current_result = self._evaluate_and_record(
                self.current_order,
                iteration=0,
                neighbor_id=None,
                move_type="initial",
                move_detail={},
            )
            self.best_result = self.current_result
            self.best_order = self.current_order.copy()
            self._log_iteration()

        for it in range(self.iteration + 1, cfg.MAX_ITER + 1):
            self.iteration = it

            if self._over_time_limit():
                logger.warning("Hard time limit (%.0f s) reached — stopping.", cfg.MAX_RUNTIME_SEC)
                break

            # Generate neighbours
            candidates = self._generate_neighbors()

            if not candidates:
                logger.warning("No non-tabu neighbours generated at iter %d.", it)
            else:
                # Evaluate all neighbours (Stage-1: real MHD)
                #   to prune `candidates` down to top-K before calling MHD.
                evaluated = self._evaluate_neighbors(candidates)

                # Select best neighbour
                evaluated.sort(key=lambda m: m.result.porosity, reverse=True)
                best_move = evaluated[0]

                improved = best_move.result.porosity > (self.best_result.porosity if self.best_result else -1)
                current_improved = best_move.result.porosity > self.current_result.porosity

                if improved:
                    self.best_result = best_move.result
                    self.best_order = best_move.order.copy()
                    self.writer.save_best(self.best_order, self.best_result)
                    logger.info(
                        "*** NEW BEST  iter=%d  porosity=%.6f  placed=%d  n_stop=%d",
                        it,
                        self.best_result.porosity,
                        self.best_result.placed_count,
                        self.best_result.n_stop,
                    )

                # Move to best neighbour (allow sideways by default)
                if current_improved or cfg.ALLOW_SIDEWAYS:
                    self.current_order = best_move.order.copy()
                    self.current_result = best_move.result
                    self._add_tabu(best_move.tabu_keys)

            # Cập nhật sliding window 
            best_por = self.best_result.porosity if self.best_result else 0.0
            self._best_history.append(best_por)

            self._log_iteration()

            # Checkpoint
            if it % cfg.CHECKPOINT_EVERY == 0:
                self._save_checkpoint()

            # Convergence check
            if self._has_converged():
                delta = self._best_history[-1] - self._best_history[0]
                logger.info(
                    "Converged: max-min best porosity = %.2e over last %d iters "
                    "(eps=%.2e).",
                    delta, cfg.CONVERGENCE_WINDOW, cfg.CONVERGENCE_EPS,
                )
                break

        self._save_checkpoint()
        return self.best_order, self.best_result  # type: ignore[return-value]

    # Neighbour generation
    def _generate_neighbors(self) -> List[MoveResult]:
        """
        Produce up to NEIGHBOR_COUNT candidate orders via 4 move groups.
        Tabu moves are skipped unless aspiration applies (handled during eval).
        """
        cfg = self.cfg
        result = self.current_result
        order = self.current_order
        moves: List[MoveResult] = []

        rng = self.rng
        N = self.N

        # Group A: Breakpoint swaps (15)
        n_stop = result.n_stop if result else N // 2
        moves += self._group_breakpoint(order, n_stop, cfg.N_GROUP_BREAKPOINT, rng)

        # Group B: Low-density swaps (15)
        moves += self._group_low_density(order, result, cfg.N_GROUP_LOW_DENSITY, rng)

        # Group C: Window shuffle (10)
        moves += self._group_window_shuffle(order, n_stop, cfg.N_GROUP_WINDOW_SHUFFLE, rng)

        # Group D: Random swaps (10)
        moves += self._group_random_swap(order, cfg.N_GROUP_RANDOM_SWAP, rng)

        return moves

    # Group implementations

    def _group_breakpoint(
        self,
        order: np.ndarray,
        n_stop: int,
        count: int,
        rng: np.random.Generator,
    ) -> List[MoveResult]:
        moves = []
        N = self.N
        for _ in range(count):
            if n_stop < N and n_stop > 0:
                stuck_pos = n_stop  # first skipped position
                swap_with = int(rng.integers(0, n_stop))
            else:
                # fallback: random swap in first half
                stuck_pos = int(rng.integers(0, N // 2))
                swap_with = int(rng.integers(0, N // 2))

            if stuck_pos == swap_with:
                swap_with = (swap_with + 1) % max(n_stop, 1)

            key = (min(stuck_pos, swap_with), max(stuck_pos, swap_with))
            if self._is_tabu(key):
                # Try a nearby position
                alt = (swap_with + 1) % N
                key = (min(stuck_pos, alt), max(stuck_pos, alt))
                swap_with = alt

            new_order = order.copy()
            new_order[stuck_pos], new_order[swap_with] = new_order[swap_with], new_order[stuck_pos]
            moves.append(MoveResult(
                order=new_order,
                result=None,  # type: ignore[arg-type]
                move_type="breakpoint_swap",
                move_detail={"pos_a": int(stuck_pos), "pos_b": int(swap_with)},
                tabu_keys=[key],
            ))
        return moves

    def _group_low_density(
        self,
        order: np.ndarray,
        result: Optional[MHDResult],
        count: int,
        rng: np.random.Generator,
    ) -> List[MoveResult]:
        moves = []
        N = self.N
        n_stop = (result.n_stop if result else N // 2)
        tail_start = max(n_stop, int(N * 0.7))
        head_boundary = n_stop  # head segment = [0, n_stop): circles placed before first failure

        low_density_circle_positions: List[int] = []
        if result and result.low_density_cells:
            # Map low-density cells → placed circle IDs → positions in order
            # We find order positions of placed circles near low-density cells.
            # placed_circles[i].original_index is the base_radii index.
            # order[pos] = original_index → need reverse map.
            orig_to_pos = {int(order[p]): p for p in range(N)}
            from src.utils.spatial_hash import SpatialHash
            sh_temp = SpatialHash(self.cfg.BOX_SIZE, self.cfg.SPATIAL_CELL_SIZE)
            for pc in result.placed_circles:
                sh_temp.insert(pc.original_index, pc.x, pc.y, pc.r)

            for (row, col, density) in result.low_density_cells[:5]:
                nearby_ids = sh_temp.circles_near_cell(row, col)
                for oid in nearby_ids:
                    pos = orig_to_pos.get(oid)
                    if pos is not None and pos < head_boundary:
                        low_density_circle_positions.append(pos)
        for _ in range(count):
            if low_density_circle_positions:
                pos_a = int(rng.choice(low_density_circle_positions))
            else:
                pos_a = int(rng.integers(0, max(head_boundary, 1)))

            pos_b = int(rng.integers(tail_start, N)) if tail_start < N else int(rng.integers(0, N))
            if pos_a == pos_b:
                pos_b = (pos_b + 1) % N

            key = (min(pos_a, pos_b), max(pos_a, pos_b))
            if self._is_tabu(key):
                pos_b = int(rng.integers(tail_start, N)) if tail_start < N else int(rng.integers(0, N))
                if pos_a == pos_b:                       # giữ guard sau khi resample
                    pos_b = (pos_b + 1) % N
                key = (min(pos_a, pos_b), max(pos_a, pos_b))

            new_order = order.copy()
            new_order[pos_a], new_order[pos_b] = new_order[pos_b], new_order[pos_a]
            moves.append(MoveResult(
                order=new_order,
                result=None,  # type: ignore[arg-type]
                move_type="low_density_swap",
                move_detail={"pos_a": int(pos_a), "pos_b": int(pos_b)},
                tabu_keys=[key],
            ))
        return moves

    def _group_window_shuffle(
        self,
        order: np.ndarray,
        n_stop: int,
        count: int,
        rng: np.random.Generator,
    ) -> List[MoveResult]:
        moves = []
        N = self.N

        for _ in range(count):
            # Pick window start so window mostly falls before n_stop
            W = int(rng.integers(2, self.cfg.WINDOW_SIZE + 1))  # ℓ ~ Uniform{2, …, WINDOW_SIZE}
            upper = max(n_stop - W // 2, 1) if n_stop > W else 1
            k = int(rng.integers(0, max(upper, 1)))
            start = max(0, k - W // 2)
            end = min(start + W, N)
            start = max(0, end - W)

            key_sig = ("window", start, end)

            new_order = order.copy()
            window = new_order[start:end].copy()
            rng.shuffle(window)
            new_order[start:end] = window

            # For tabu: record the window signature as a pseudo-key.
            # We store as (start, end) — never matches a simple swap key.
            moves.append(MoveResult(
                order=new_order,
                result=None,  # type: ignore[arg-type]
                move_type="window_shuffle",
                move_detail={"window_start": start, "window_end": end},
                tabu_keys=[(start, end)],
            ))
        return moves

    def _group_random_swap(
        self,
        order: np.ndarray,
        count: int,
        rng: np.random.Generator,
    ) -> List[MoveResult]:
        moves = []
        N = self.N
        for _ in range(count):
            pos_a = int(rng.integers(0, N))
            pos_b = int(rng.integers(0, N))
            while pos_b == pos_a:
                pos_b = int(rng.integers(0, N))

            key = (min(pos_a, pos_b), max(pos_a, pos_b))
            new_order = order.copy()
            new_order[pos_a], new_order[pos_b] = new_order[pos_b], new_order[pos_a]
            moves.append(MoveResult(
                order=new_order,
                result=None,  # type: ignore[arg-type]
                move_type="random_swap",
                move_detail={"pos_a": int(pos_a), "pos_b": int(pos_b)},
                tabu_keys=[key],
            ))
        return moves

    # Evaluation
    def _evaluate_neighbors(self, candidates: List[MoveResult]) -> List[MoveResult]:
        """
        Evaluate every candidate with real MHD (Stage 1).
        Each result is recorded to the dataset.
        Aspiration: a tabu move is allowed if it beats best porosity.
        """
        evaluated: List[MoveResult] = []
        best_por = self.best_result.porosity if self.best_result else -1.0

        for nb_id, move in enumerate(candidates):
            result = self._evaluate_and_record(
                move.order,
                iteration=self.iteration,
                neighbor_id=nb_id,
                move_type=move.move_type,
                move_detail=move.move_detail,
            )
            move.result = result

            # Aspiration: allow tabu move if it's a new global best
            any_tabu = any(self._is_tabu(k) for k in move.tabu_keys)
            if any_tabu and result.porosity <= best_por:
                continue  # blocked by tabu

            evaluated.append(move)

        return evaluated if evaluated else candidates  # safety: return something

    def _evaluate_and_record(
        self,
        order: np.ndarray,
        iteration: int,
        neighbor_id: Optional[int],
        move_type: str,
        move_detail: Dict[str, Any],
    ) -> MHDResult:
        """Run MHD and write one dataset record. Returns MHDResult."""
        radii_seq = self.base_radii[order]
        result = self.placer.place(
            radii_seq,
            original_indices=order,
            compute_density=True,
        )
        is_best = (
            self.best_result is None
            or result.porosity > self.best_result.porosity
        )
        self.writer.record(
            order=order,
            result=result,
            iteration=iteration,
            neighbor_id=neighbor_id,
            move_type=move_type,
            move_detail=move_detail,
            is_best_so_far=is_best,
            source="initial" if move_type == "initial" else "tabu_neighbor",
        )
        return result

    # Tabu list management
    def _is_tabu(self, key: Tuple[int, int]) -> bool:
        return key in self._tabu_set

    def _add_tabu(self, keys: List[Tuple[int, int]]) -> None:
        tenure = self.cfg.TABU_TENURE
        for k in keys:
            if k not in self._tabu_set:
                self._tabu_queue.append(k)
                self._tabu_set.add(k)
        # Expire old entries
        while len(self._tabu_queue) > tenure:
            expired = self._tabu_queue.popleft()
            self._tabu_set.discard(expired)

    # Initial order

    def _build_initial_order(self) -> np.ndarray:
        mode = self.cfg.INITIAL_ORDER
        if mode == "descending":
            return np.argsort(self.base_radii)[::-1].copy()
        elif mode == "ascending":
            return np.argsort(self.base_radii).copy()
        else:  # random
            order = np.arange(self.N)
            self.rng.shuffle(order)
            return order

    # Checkpoint

    def _save_checkpoint(self) -> None:
        state = CheckpointState(
            current_order=self.current_order.copy(),
            best_order=self.best_order.copy(),
            current_porosity=self.current_result.porosity if self.current_result else 0.0,
            best_porosity=self.best_result.porosity if self.best_result else 0.0,
            tabu_list=list(self._tabu_queue),
            iteration=self.iteration,
            no_improve_count=0,
            next_sample_id=self.writer.next_sample_id(),
            rng_state=self.rng.bit_generator.state,
        )
        ckpt_path = self.ckpt_dir / "latest_checkpoint.pkl"
        tmp_path = self.ckpt_dir / "latest_checkpoint.pkl.tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(state, f)
        tmp_path.replace(ckpt_path)
        logger.debug("Checkpoint saved (iter=%d).", self.iteration)

    def load_checkpoint(self) -> bool:
        """
        Load from latest_checkpoint.pkl if it exists.
        Returns True if a checkpoint was loaded.
        """
        ckpt_path = self.ckpt_dir / "latest_checkpoint.pkl"
        if not ckpt_path.exists():
            return False
        with open(ckpt_path, "rb") as f:
            state: CheckpointState = pickle.load(f)

        self.current_order = state.current_order
        self.best_order = state.best_order
        self.iteration = state.iteration

        self._tabu_queue = deque(state.tabu_list)
        self._tabu_set = set(state.tabu_list)

        self.rng.bit_generator.state = state.rng_state

        # We don't restore MHDResult objects (just re-evaluate if needed)
        # Caller should pass current_result from checkpoint porosity info.
        logger.info(
            "Resumed from checkpoint: iter=%d  best_porosity=%.6f",
            self.iteration,
            state.best_porosity,
        )
        return True

    # Logging

    def _has_converged(self) -> bool:
        """
        True khi window đã đầy VÀ best porosity thay đổi < CONVERGENCE_EPS
        trong toàn bộ cửa sổ CONVERGENCE_WINDOW iteration.
        """
        cfg = self.cfg
        if len(self._best_history) < cfg.CONVERGENCE_WINDOW:
            return False
        delta = max(self._best_history) - min(self._best_history)
        return delta < cfg.CONVERGENCE_EPS

    def _log_iteration(self) -> None:
        cr = self.current_result
        br = self.best_result
        elapsed = time.perf_counter() - self._t_start
        # delta porosity trong window hiện tại
        if len(self._best_history) >= 2:
            window_delta = self._best_history[-1] - self._best_history[0]
        else:
            window_delta = 0.0
        logger.info(
            "iter=%d  best=%.6f(%d)  cur=%.6f(%d)  n_stop=%d  "
            "Δ(win)=%.2e  tabu=%d  samples=%d  elapsed=%.1fs",
            self.iteration,
            br.porosity if br else 0.0,
            br.placed_count if br else 0,
            cr.porosity if cr else 0.0,
            cr.placed_count if cr else 0,
            cr.n_stop if cr else 0,
            window_delta,
            len(self._tabu_set),
            self.writer.next_sample_id(),
            elapsed,
        )

    def _over_time_limit(self) -> bool:
        return (time.perf_counter() - self._t_start) >= self.cfg.MAX_RUNTIME_SEC
