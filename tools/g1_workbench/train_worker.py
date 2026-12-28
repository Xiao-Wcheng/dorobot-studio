"""Minimal PyTorch training subprocess spawned by the Rust Training Gateway.

Protocol:
  - ``--probe-gpu``: prints a single JSON line with CUDA/module availability and exits 0.
  - ``--job-config <path>``: runs ``studio_training.run_training`` with
    ``preverified_by_rust=True`` and emits ``DOROBOT_TRAIN_EVENT:<json>`` lines on stdout.
  - ``--parent-watchdog-stdin``: daemon thread watches stdin for EOF; on EOF triggers
    a 2.0 s hard-exit fallback timer, signals cancellation, and terminates cleanly.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading

EVENT_PREFIX = "DOROBOT_TRAIN_EVENT:"
_EMIT_LOCK = threading.Lock()
_FORCE_EXIT_LOCK = threading.Lock()
_FORCE_EXIT_ARMED = False


def _force_exit_process_group() -> None:
    if os.name == "posix":
        try:
            if os.getpgrp() == os.getpid():
                os.killpg(os.getpid(), signal.SIGKILL)
        except OSError:
            pass
    os._exit(0)


def _arm_force_exit_once(delay_s: float = 2.0) -> None:
    global _FORCE_EXIT_ARMED
    with _FORCE_EXIT_LOCK:
        if _FORCE_EXIT_ARMED:
            return
        _FORCE_EXIT_ARMED = True
    force_exit = threading.Timer(delay_s, _force_exit_process_group)
    force_exit.daemon = True
    force_exit.start()


def _emit(event: dict) -> None:
    line = EVENT_PREFIX + json.dumps(event, allow_nan=False, separators=(",", ":"))
    with _EMIT_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def _probe_gpu() -> int:
    mods = ("torch", "numpy", "pyarrow", "PIL")
    missing = [m for m in mods if importlib.util.find_spec(m) is None]
    cuda = False
    device = "cpu"
    gpu_name: str | None = None
    if "torch" not in missing:
        try:
            import torch  # type: ignore

            cuda = bool(torch.cuda.is_available())
            if cuda:
                device = "cuda"
                try:
                    gpu_name = str(torch.cuda.get_device_name(0))
                except Exception:
                    gpu_name = None
        except Exception:
            cuda = False
    sys.stdout.write(
        json.dumps(
            {
                "ok": not missing,
                "missing": missing,
                "cuda": cuda,
                "cuda_available": cuda,
                "gpu_name": gpu_name,
                "device": device if not missing else None,
            },
            allow_nan=False,
        )
        + "\n"
    )
    sys.stdout.flush()
    return 0


def _start_parent_watchdog(cancel_event: threading.Event) -> None:
    def _watch_stdin() -> None:
        try:
            fd = sys.stdin.fileno()
            while os.read(fd, 4096):
                pass
        except Exception:
            pass
        cancel_event.set()
        _arm_force_exit_once(2.0)

    threading.Thread(target=_watch_stdin, name="train-parent-watchdog", daemon=True).start()


def _run_job(config_path: Path, parent_watchdog: bool) -> int:
    job_id = ""
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("job config must be a JSON object")

        job_id = str(raw["job_id"])
        release_sha = str(raw["dataset_release_sha256"])
        dataset_path = Path(str(raw["dataset_path"])).resolve(strict=True)
        job_out = Path(str(raw["output_dir"])).resolve()
        params = dict(raw.get("parameters") or {})
        # Respect Rust gateway's flag: only immutable release:// datasets are preverified.
        params["preverified_by_rust"] = bool(params.get("preverified_by_rust", False))

        cancel_event = threading.Event()
        if parent_watchdog:
            _start_parent_watchdog(cancel_event)

        def _on_signal(_signum: int, _frame: object) -> None:
            cancel_event.set()
            _arm_force_exit_once(2.0)

        for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _on_signal)
                except (OSError, ValueError):
                    pass

        _emit({"type": "preparing", "job_id": job_id})

        def _on_progress(message: str) -> None:
            try:
                snap = json.loads(message)
            except Exception:
                return
            if not isinstance(snap, dict):
                return
            if snap.get("phase") == "training":
                raw_step = snap.get("step", 0)
                step = max(0, int(raw_step)) if isinstance(raw_step, (int, float)) and math.isfinite(raw_step) else 0
                raw_total = snap.get("total", params.get("steps", 1))
                total = max(1, int(raw_total)) if isinstance(raw_total, (int, float)) and math.isfinite(raw_total) else 1
                loss = snap.get("loss", 0.0)
                if type(loss) not in (int, float) or not math.isfinite(loss):
                    loss = 0.0
                default_lr = params.get("learning_rate", 1e-5)
                if type(default_lr) not in (int, float) or not math.isfinite(default_lr):
                    default_lr = 1e-5
                lr = snap.get("lr", default_lr)
                if type(lr) not in (int, float) or not math.isfinite(lr):
                    lr = float(default_lr)
                raw_spe = params.get("steps_per_epoch", 1)
                steps_per_epoch = max(1, int(raw_spe)) if isinstance(raw_spe, (int, float)) and math.isfinite(raw_spe) else 1
                epoch = max(1, (step + steps_per_epoch - 1) // steps_per_epoch) if step > 0 else 0
                total_epochs = max(1, (total + steps_per_epoch - 1) // steps_per_epoch)
                _emit(
                    {
                        "type": "progress",
                        "job_id": job_id,
                        "step": step,
                        "total_steps": total,
                        "epoch": epoch,
                        "total_epochs": total_epochs,
                        "loss": float(loss),
                        "lr": float(lr),
                    }
                )

        from studio_training import run_training

        summary = run_training(dataset_path, job_out, params, _on_progress, cancel_event)
        if summary.get("dataset_release_sha256") != release_sha:
            raise RuntimeError("Training summary dataset_release_sha256 mismatch")
        ckpt_str = summary.get("checkpoint")
        if not ckpt_str:
            raise RuntimeError("Training completed without checkpoint directory")
        _emit(
            {
                "type": "completed",
                "job_id": job_id,
                "checkpoint_dir": str(Path(ckpt_str).resolve()),
                "dataset_release_sha256": release_sha,
                "completed_steps": int(summary.get("completed_steps", 0)),
                "final_loss": (
                    float(summary["final_loss"])
                    if type(summary.get("final_loss")) in (int, float)
                    and math.isfinite(summary["final_loss"])
                    else None
                ),
            }
        )
        return 0
    except InterruptedError:
        _emit({"type": "cancelled", "job_id": job_id})
        return 0
    except BaseException as exc:
        _emit({"type": "failed", "job_id": job_id, "reason": str(exc)[:512]})
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="DoRobot minimal PyTorch training worker")
    parser.add_argument("--probe-gpu", action="store_true")
    parser.add_argument("--job-config", type=Path, default=None)
    parser.add_argument("--parent-watchdog-stdin", action="store_true")
    args = parser.parse_args()

    if args.probe_gpu:
        return _probe_gpu()
    if args.job_config is None:
        parser.error("--job-config is required unless --probe-gpu is passed")
    return _run_job(args.job_config, args.parent_watchdog_stdin)


if __name__ == "__main__":
    raise SystemExit(main())
