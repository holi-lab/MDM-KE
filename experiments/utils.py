"""Helpers for per-run logging and reproducibility."""

import atexit
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path
from time import time
from typing import Any, Callable, IO, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers


__all__ = [
    "_Tee",
    "_enable_run_logging",
    "set_seed",
    "prepare_run_directory",
    "register_run_summary_hook",
    "log_run_arguments",
    "resolve_hparams_path",
]


class _Tee:
    """Duplicate writes to stdout/stderr to a file and the terminal."""

    def __init__(self, *streams: IO[str]) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        """Write the same data to every wrapped stream and return its length."""
        for stream in self.streams:
            try:
                stream.write(data)
            except Exception:
                # Ignore errors from individual streams so logging continues.
                pass
        return len(data)

    def flush(self) -> None:
        """Flush all wrapped streams."""
        for stream in self.streams:
            try:
                stream.flush()
            except Exception:
                # Swallow flush errors to keep logging alive.
                pass


def _enable_run_logging(run_dir: Path) -> None:
    """Create run_log.txt in the run folder and mirror stdout/stderr to it."""

    if getattr(sys, "_alphalog_enabled", False):
        # Logging is already configured; avoid double wrapping.
        return

    log_path = run_dir / "run_log.txt"

    # Keep references to the original streams so we can restore them on exit.
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_fh = open(log_path, "a", encoding="utf-8", buffering=1)

    def _cleanup() -> None:
        """Restore streams and close the log file on process exit."""

        try:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
        except Exception:
            pass
        try:
            log_fh.flush()
            log_fh.close()
        except Exception:
            pass

    atexit.register(_cleanup)
    sys.stdout = _Tee(original_stdout, log_fh)
    sys.stderr = _Tee(original_stderr, log_fh)
    sys._alphalog_enabled = True  # type: ignore[attr-defined]
    print(f"[{datetime.now().isoformat(timespec='seconds')}] Logging enabled: {log_path}")


def set_seed(seed: int) -> None:
    """Fix random seeds across random/numpy/transformers/torch for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    transformers.set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_run_directory(
    results_dir: Path,
    dir_name: str,
    run_name: Optional[str],
    continue_from_run: Optional[str],
) -> Tuple[Path, Optional[str]]:
    """Create or resolve the directory where this run's artifacts will live."""

    if continue_from_run is not None:
        candidate = results_dir / dir_name / continue_from_run
        if candidate.exists():
            return candidate, continue_from_run
        continue_from_run = None

    if run_name is not None and len(str(run_name).strip()) > 0:
        run_dir = results_dir / dir_name / str(run_name).strip()
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir, None

    alg_dir = results_dir / dir_name
    run_id = 0
    if alg_dir.exists():
        id_list = []
        for path in alg_dir.iterdir():
            suffix = str(path.name).split("_")[-1]
            if suffix.isnumeric():
                id_list.append(int(suffix))
        if id_list:
            run_id = max(id_list) + 1

    run_dir = alg_dir / f"run_{str(run_id).zfill(3)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, None


def register_run_summary_hook(
    run_dir: Path,
    analyze_callback: Callable[[Path], None],
) -> datetime:
    """Register an atexit hook that emits a summary and runs post-analysis."""

    run_start_dt = datetime.now()
    run_start_ts = time()

    def _print_final_run_summary() -> None:
        try:
            end_dt = datetime.now()
            elapsed = max(0.0, time() - run_start_ts)
            hours = int(elapsed // 3600)
            minutes = int((elapsed % 3600) // 60)
            seconds = int(elapsed % 60)
            elapsed_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            print(
                f"[run] summary | start={run_start_dt.isoformat(timespec='seconds')} | "
                f"end={end_dt.isoformat(timespec='seconds')} | elapsed={elapsed_str}"
            )
            try:
                analyze_callback(run_dir)
            except Exception as exc:
                print(f"[log-analysis] final analysis failed: {exc}")
        except Exception:
            pass

    atexit.register(_print_final_run_summary)
    return run_start_dt


def log_run_arguments(arguments: Sequence[Tuple[str, Any]], header: str = "=== Run arguments ===") -> None:
    """Print the main launch arguments for this run in a consistent format."""

    try:
        print(header)
        for key, value in arguments:
            print(f"{key}: {value}")
    except Exception:
        pass


def resolve_hparams_path(
    alg_name: str,
    hparams_fname: str,
    run_dir: Path,
    continue_from_run: Optional[str],
    hparams_dir: Path,
    params_class,
) -> Tuple[Any, Path]:
    """Resolve the hparams JSON path and copy it into the run directory."""

    if continue_from_run is not None:
        params_path = run_dir / "params.json"
    else:
        base_dir = hparams_dir / ("MEMIT" if "MEMIT" in alg_name else alg_name)
        params_path = base_dir / hparams_fname

    hparams = params_class.from_json(params_path)
    target_path = run_dir / "params.json"
    if not target_path.exists():
        try:
            shutil.copyfile(params_path, target_path)
        except Exception:
            pass

    return hparams, params_path
