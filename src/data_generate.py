"""
Entry point for Stage 1: MHD + Tabu Search circle packing optimiser.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# Allow `python src/run_stage1.py` as well as `python -m src.run_stage1`
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Stage1Config
from src.utils.dataset_writer import DatasetWriter
from src.core.mhd_placer_fast import FastMHDPlacer
from src.core.tabu_search import TabuSearch


# Logging setup
def _setup_logging(log_dir: str, level: int = logging.INFO) -> None:
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_dir_path / f"stage1_{ts}.log"

    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(log_file), encoding="utf-8"),
        ],
    )
    logging.getLogger(__name__).info("Log file: %s", log_file)

# Base radii generation / loading
def get_base_radii(cfg: Stage1Config, dataset_dir: Path) -> np.ndarray:
    """
    Load base_radii from disk if it exists (ensures reproducibility across runs).
    Otherwise generate and save it.
    """
    radii_path = dataset_dir / "radii" / "base_radii.npy"
    if radii_path.exists():
        base_radii = np.load(str(radii_path))
        logging.getLogger(__name__).info(
            "Loaded base_radii from %s  (N=%d)", radii_path, len(base_radii)
        )
        return base_radii

    rng = np.random.default_rng(cfg.RANDOM_SEED)
    base_radii = rng.uniform(cfg.R_MIN, cfg.R_MAX, size=cfg.N_CIRCLES).astype(np.float64)
    radii_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(radii_path), base_radii)
    logging.getLogger(__name__).info(
        "Generated base_radii  N=%d  seed=%d  saved to %s",
        cfg.N_CIRCLES, cfg.RANDOM_SEED, radii_path,
    )
    return base_radii


# CLI argument parsing
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 1 — MHD + Tabu Search circle packing optimiser"
    )
    p.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    p.add_argument("--max-iter", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n-circles", type=int, default=None)
    p.add_argument("--box-size", type=float, default=None)
    p.add_argument("--r-min", type=float, default=None)
    p.add_argument("--r-max", type=float, default=None)
    p.add_argument("--output-dir", type=str, default=None,
                   help="Root output directory (overrides DATASET_DIR/CHECKPOINT_DIR/LOG_DIR)")
    p.add_argument("--run-name", type=str, default=None,
                   help="Human-readable run label; auto-creates "
                        "outputs/runs/<timestamp>_<run-name>/ as output dir")
    p.add_argument("--resume", action="store_true",
                   help="Resume from latest checkpoint in output dir")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing output dir without prompting (DANGEROUS)")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Stage1Config:
    """Merge YAML file → CLI overrides → final config."""
    cfg_dict: dict = {}

    if args.config:
        try:
            import yaml  # type: ignore[import]
            with open(args.config, "r", encoding="utf-8") as f:
                cfg_dict = yaml.safe_load(f) or {}
        except ImportError:
            logging.warning("PyYAML not installed; --config ignored.")

    cfg = Stage1Config.from_dict(cfg_dict)

    # CLI overrides
    overrides = {
        "MAX_ITER": args.max_iter,
        "PATIENCE": args.patience,
        "RANDOM_SEED": args.seed,
        "N_CIRCLES": args.n_circles,
        "BOX_SIZE": args.box_size,
        "R_MIN": args.r_min,
        "R_MAX": args.r_max,
    }
    for attr, val in overrides.items():
        if val is not None and hasattr(cfg, attr):
            setattr(cfg, attr, val)

    # --run-name generates a timestamped output dir under outputs/runs/
    if args.run_name and not args.output_dir:
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.output_dir = str(Path("outputs") / "runs" / f"{ts}_{args.run_name}")

    if args.output_dir:
        cfg.DATASET_DIR = str(Path(args.output_dir) / "rawdata")
        cfg.CHECKPOINT_DIR = str(Path(args.output_dir) /"stage1" / "checkpoints")
        cfg.LOG_DIR = str(Path(args.output_dir) /"stage1" / "logs")

    return cfg


# Main
def _check_output_safety(cfg: Stage1Config, args: argparse.Namespace) -> None:
    """
    Guard against accidentally appending a fresh run into an existing dataset directory.

    Rules:
      - If metadata.jsonl exists with data AND not --resume AND not --force → abort.
      - If base_radii.npy exists but has a different length than cfg.N_CIRCLES → warn.
    """
    log = logging.getLogger(__name__)
    dataset_dir = Path(cfg.DATASET_DIR)
    meta_path = dataset_dir / "metadata.jsonl"
    radii_path = dataset_dir / "radii" / "base_radii.npy"

    if meta_path.exists() and meta_path.stat().st_size > 0 and not args.resume and not args.force:
        log.error(
            "\n"
            "  SAFETY ABORT: %s already contains data (%d bytes).\n"
            "  Starting a fresh run here would APPEND new samples into an existing\n"
            "  dataset, mixing iteration counters from two separate runs.\n"
            "\n"
            "  Options:\n"
            "    --resume          Continue from the latest checkpoint (same run).\n"
            "    --output-dir DIR  Write to a different directory.\n"
            "    --run-name NAME   Auto-creates outputs/runs/<timestamp>_NAME/.\n"
            "    --force           Overwrite existing data (DESTRUCTIVE — loses prior results).\n",
            meta_path, meta_path.stat().st_size,
        )
        sys.exit(1)

    if radii_path.exists():
        existing = np.load(str(radii_path))
        if len(existing) != cfg.N_CIRCLES:
            log.warning(
                "base_radii.npy has N=%d circles but config says N_CIRCLES=%d. "
                "The loaded radii will be used and N_CIRCLES overridden. "
                "If this is unintended, use a different --output-dir.",
                len(existing), cfg.N_CIRCLES,
            )


def main() -> None:
    args = parse_args()
    cfg = build_config(args)

    _setup_logging(cfg.LOG_DIR, level=logging.DEBUG if args.debug else logging.INFO)
    log = logging.getLogger(__name__)
    log.info("Output dir  : %s", Path(cfg.DATASET_DIR).parent)
    log.info("Config hash : %s", cfg.config_hash())
    log.info("N_CIRCLES=%d  BOX_SIZE=%.1f  MAX_ITER=%d  neighbors/iter=%d",
             cfg.N_CIRCLES, cfg.BOX_SIZE, cfg.MAX_ITER,
             cfg.N_GROUP_BREAKPOINT + cfg.N_GROUP_LOW_DENSITY +
             cfg.N_GROUP_WINDOW_SHUFFLE + cfg.N_GROUP_RANDOM_SWAP)

    dataset_dir = Path(cfg.DATASET_DIR)

    # Safety check BEFORE opening DatasetWriter (which would create directories)
    _check_output_safety(cfg, args)

    base_radii = get_base_radii(cfg, dataset_dir)

    # Override N_CIRCLES to actual length (in case a shorter base_radii was loaded)
    cfg.N_CIRCLES = len(base_radii)

    with DatasetWriter(dataset_dir, cfg.config_hash(), cfg.RANDOM_SEED) as writer:
        writer.save_base_radii(base_radii)

        ts_rng = np.random.default_rng(cfg.RANDOM_SEED + 1)  # separate from base_radii rng
        ts = TabuSearch(
            base_radii=base_radii,
            cfg=cfg,
            dataset_writer=writer,
            checkpoint_dir=cfg.CHECKPOINT_DIR,
            rng=ts_rng,
        )

        if args.resume:
            loaded = ts.load_checkpoint()
            if not loaded:
                log.warning("No checkpoint found — starting fresh.")

        # Trigger Numba JIT compilation before the TS loop
        FastMHDPlacer(cfg).warm_up()

        log.info("Starting Tabu Search …")
        best_order, best_result = ts.run()

    # Final summary
    log.info("=" * 60)
    log.info("STAGE 1 COMPLETE")
    log.info("  Best porosity   : %.6f  (%.4f %%)", best_result.porosity, best_result.porosity * 100)
    log.info("  Placed circles  : %d / %d", best_result.placed_count, cfg.N_CIRCLES)
    log.info("  Skipped circles : %d", best_result.skipped_count)
    log.info("  n_stop          : %d", best_result.n_stop)
    log.info("  Dataset dir     : %s", dataset_dir)
    log.info("  Samples recorded: %d", writer.next_sample_id())
    log.info("  Best order      : %s", dataset_dir / "results" / "best_order.npy")
    log.info("  Best result     : %s", dataset_dir / "results" / "best_result.json")
    log.info("  Checkpoint      : %s", cfg.CHECKPOINT_DIR)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
