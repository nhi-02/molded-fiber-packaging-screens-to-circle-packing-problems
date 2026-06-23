"""
Central configuration for Stage 1: MHD + Tabu Search circle packing.
All tunable parameters live here — never hard-code them in other modules.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Stage1Config:
    # --- Domain ---
    BOX_SIZE: float = 99.6          # mm, side of the square container
    N_CIRCLES: int = 23380          # total radii generated
    R_MIN: float = 0.35             # mm
    R_MAX: float = 0.60             # mm
    RANDOM_SEED: int = 42

    # --- Spatial hash ---
    SPATIAL_CELL_SIZE: float = 1.2  # = 2 * R_MAX  (safe upper bound for diameter)

    # --- MHD placer ---
    CONTACT_EPS: float = 1e-6       # tolerance for "touching" detection
    GEOM_EPS: float = 1e-9          # floating-point guard in geometry
    MAX_FRONTIER_SIZE: int = 500    # cap on frontier circles used for candidates
    CORNER_CANDIDATES: bool = True  # always add 4 corner candidates

    # --- Tabu Search ---
    MAX_ITER: int = 5000
    NEIGHBOR_COUNT: int = 50        # total neighbors evaluated per iteration
    TABU_TENURE: int = 100          # how many iters a move stays forbidden

    # Convergence: stop khi best porosity thay đổi < CONVERGENCE_EPS
    # trong CONVERGENCE_WINDOW iteration liên tiếp.
    # Mặc định: ε_min = π × R_MIN² / BOX_SIZE² ≈ 3.85e-5
    # (tương đương đặt thêm đúng 1 circle nhỏ nhất)
    CONVERGENCE_EPS: float = 3.85e-5
    CONVERGENCE_WINDOW: int = 50

    # Neighbor group sizes (must sum to NEIGHBOR_COUNT)
    N_GROUP_BREAKPOINT: int = 15
    N_GROUP_LOW_DENSITY: int = 15
    N_GROUP_WINDOW_SHUFFLE: int = 10
    N_GROUP_RANDOM_SWAP: int = 10
    WINDOW_SIZE: int = 100          # window for group-3 shuffle

    # Initial order: "descending" | "ascending" | "random"
    INITIAL_ORDER: str = "descending"

    # Allow TS to move to best neighbor even if not better than current
    ALLOW_SIDEWAYS: bool = True

    # --- Dataset ---
    DATASET_DIR: str = "data/rawdata"
    SAVE_ORDER_SEQUENCES: bool = True   # save full permutation arrays as .npy

    # --- Checkpointing ---
    CHECKPOINT_DIR: str = "outputs/checkpoints"
    CHECKPOINT_EVERY: int = 10      # save checkpoint every N iterations

    # --- Logging ---
    LOG_DIR: str = "outputs/logs"

    # --- Safety ---
    MAX_RUNTIME_SEC: float = 7200.0  # 2 hours hard limit

    def as_dict(self) -> dict:
        return asdict(self)

    def config_hash(self) -> str:
        """Stable short hash of all params — stored in dataset metadata."""
        raw = json.dumps(self.as_dict(), sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:12]

    @classmethod
    def from_dict(cls, d: dict) -> "Stage1Config":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# Module-level default instance (import and override fields as needed)
DEFAULT_CONFIG = Stage1Config()
