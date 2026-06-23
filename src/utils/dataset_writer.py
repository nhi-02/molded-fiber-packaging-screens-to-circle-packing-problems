"""
Dataset writer for Stage 1.

Each MHD evaluation produces one record consisting of:
  - A metadata entry written to metadata.jsonl
  - The permutation order saved to sequences/sample_XXXXXX_order.npy

base_radii is saved once to radii/base_radii.npy.
Best results (order + summary JSON) are kept in results/.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class _NumpyEncoder(json.JSONEncoder):
    """Serialise numpy scalar types to native Python equivalents."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

from src.core.mhd_placer import MHDResult


class DatasetWriter:
    """
    Manages the on-disk dataset for Stage 1.

    Parameters
    
    dataset_dir : str | Path
        Root directory.  Sub-directories are created automatically.
    config_hash : str
        Short hash of the config — stored in each metadata record.
    seed : int
        RANDOM_SEED from config — stored in each metadata record.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        config_hash: str,
        seed: int,
    ) -> None:
        self.root = Path(dataset_dir)
        self.config_hash = config_hash
        self.seed = seed

        self._seq_dir = self.root / "sequences"
        self._rad_dir = self.root / "radii"
        self._res_dir = self.root / "results"
        self._meta_path = self.root / "metadata.jsonl"

        for d in (self._seq_dir, self._rad_dir, self._res_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._sample_id = self._recover_sample_id()
        self._meta_file = open(self._meta_path, "a", encoding="utf-8")

    # Public API

    def save_base_radii(self, base_radii: np.ndarray) -> Path:
        """Save base_radii array once.  Idempotent (overwrites if exists)."""
        p = self._rad_dir / "base_radii.npy"
        np.save(str(p), base_radii)
        return p

    def record(
        self,
        order: np.ndarray,
        result: MHDResult,
        iteration: int,
        neighbor_id: Optional[int],
        move_type: str,
        move_detail: Dict[str, Any],
        is_best_so_far: bool,
        source: str = "tabu_neighbor",
    ) -> int:
        """
        Persist one evaluation result.

        Parameters
        order :
            Permutation array (index into base_radii).
        result :
            MHDResult from MHDPlacer.place().
        iteration :
            Current TS iteration (0 = initial).
        neighbor_id :
            Index within the neighbor batch (None for initial solution).
        move_type :
            One of: "initial" | "breakpoint_swap" | "low_density_swap" |
                    "window_shuffle" | "random_swap"
        move_detail :
            Arbitrary dict describing the specific move (swap indices, etc.).
        is_best_so_far :
            True if this is a new best at the time of recording.
        source :
            "initial" or "tabu_neighbor".

        Returns

        sample_id assigned to this record.
        """
        sid = self._sample_id
        self._sample_id += 1

        # Save order array
        order_rel = f"sequences/sample_{sid:07d}_order.npy"
        np.save(str(self.root / order_rel), order.astype(np.int32))

        meta: Dict[str, Any] = {
            "sample_id": sid,
            "iteration": iteration,
            "neighbor_id": neighbor_id,
            "stage": "stage1",
            "source": source,
            "move_type": move_type,
            "move_detail": move_detail,
            "order_file": order_rel,
            "porosity": result.porosity,
            "porosity_percent": round(result.porosity * 100, 6),
            "placed_count": result.placed_count,
            "skipped_count": result.skipped_count,
            "n_stop": result.n_stop,
            "total_circle_area": result.total_circle_area,
            "runtime_sec": result.runtime_sec,
            "is_best_so_far": is_best_so_far,
            "seed": self.seed,
            "config_hash": self.config_hash,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._meta_file.write(json.dumps(meta, cls=_NumpyEncoder) + "\n")
        self._meta_file.flush()

        return sid

    def save_best(self, order: np.ndarray, result: MHDResult) -> None:
        """Overwrite best_order.npy and best_result.json."""
        np.save(str(self._res_dir / "best_order.npy"), order.astype(np.int32))
        summary = {
            "porosity": result.porosity,
            "porosity_percent": result.porosity * 100,
            "placed_count": result.placed_count,
            "skipped_count": result.skipped_count,
            "n_stop": result.n_stop,
            "total_circle_area": result.total_circle_area,
            "runtime_sec": result.runtime_sec,
        }
        with open(self._res_dir / "best_result.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def next_sample_id(self) -> int:
        return self._sample_id

    def close(self) -> None:
        self._meta_file.close()

    def __enter__(self) -> "DatasetWriter":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # Internal helpers

    def _recover_sample_id(self) -> int:
        """Scan existing metadata.jsonl to find the next sample_id."""
        if not self._meta_path.exists():
            return 0
        last_id = -1
        with open(self._meta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    last_id = max(last_id, obj.get("sample_id", -1))
                except json.JSONDecodeError:
                    pass
        return last_id + 1
