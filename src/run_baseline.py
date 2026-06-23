"""
run_baseline.py

Baseline benchmark: MHD+TS with M=50 neighbors per iteration, no ranker.
Streams per-iteration metrics to logs/baseline_seed42.jsonl.

"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Stage1Config
from src.utils.dataset_writer import DatasetWriter
from src.core.ts_ranker_integration import Stage2TSRunner

STAGE2_DIR = Path(__file__).resolve().parent


def _load_stage1_cfg(yaml_path: Path) -> Stage1Config:
    with open(yaml_path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    return Stage1Config.from_dict(d)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3 — Baseline MHD+TS benchmark")
    p.add_argument("--iterations", type=int, default=None,
                   help="Override n_iterations from config.yaml (for smoke tests)")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing JSONL log without prompting")
    args = p.parse_args()

    with open(ROOT / "configs" / "stage2.yaml", encoding="utf-8") as f:
        cfg3 = yaml.safe_load(f)

    stage1_cfg = _load_stage1_cfg(ROOT / cfg3["paths"]["stage1_config"])
    base_radii = np.load(str(ROOT / cfg3["paths"]["base_radii"]))

    n_iter = args.iterations if args.iterations is not None else cfg3["common"]["n_iterations"]
    seed = cfg3["common"]["seed"]
    # Fallback to outputs/logs if the configured path doesn't exist
    _cfg_log_dir = ROOT / cfg3["paths"]["output_dir"]
    log_dir = _cfg_log_dir if _cfg_log_dir.exists() else ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"baseline_seed{seed}"
    log_path = log_dir / f"{run_id}.jsonl"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger(__name__)

    # Overwrite guard: refuse to clobber an existing log unless --force
    if log_path.exists() and log_path.stat().st_size > 0 and not args.force:
        log.error(
            "Log file already exists and has data: %s\n"
            "  Use --force to overwrite, or rename/move the existing file first.\n"
            "  Current file has %d bytes.",
            log_path, log_path.stat().st_size,
        )
        sys.exit(1)

    sample_dir = ROOT / "outputs" / "MHDTSXGB" / run_id

    log.info("=== Stage 3 Baseline  N=%d  iters=%d  seed=%d ===",
             len(base_radii), n_iter, seed)
    log.info("Output  : %s", log_path)
    log.info("Samples : %s", sample_dir)

    with DatasetWriter(sample_dir, stage1_cfg.config_hash(), seed) as writer:
        runner = Stage2TSRunner(
            base_radii=base_radii,
            stage1_cfg=stage1_cfg,
            K=None,
            run_id=run_id,
            log_path=log_path,
            seed=seed,
            dataset_writer=writer,
        )

        t0 = time.time()
        summary = runner.run(n_iter)
        elapsed = time.time() - t0

    log.info("=== DONE ===")
    log.info("Final best porosity : %.6f", summary["final_best_porosity"])
    log.info("Iterations completed: %d", summary["iterations_completed"])
    log.info("Total wall time     : %.1f s  (%.1f min)", elapsed, elapsed / 60)
    log.info("Samples saved to    : %s", sample_dir)


if __name__ == "__main__":
    main()
