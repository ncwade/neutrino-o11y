"""Clean Python CLI wrapping mlx_lm.lora and mlx_lm.fuse on Apple Silicon.

Tracks exact wall-clock training time, parsed train/val/test loss curve, peak
MLX memory reported by mlx_lm, and exact disk footprints (MB / GB) for both
LoRA adapters and the fused standalone 4-bit MLX checkpoint.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

TRAIN_LINE_RE = re.compile(
    r"Iter\s+(\d+):\s+Train loss\s+([0-9.]+).*?Peak mem\s+([0-9.]+)\s+GB",
    re.IGNORECASE,
)
# mlx_lm 0.32+ rich table format: "    15    1.234 ▼      420      1.2k"
RICH_TRAIN_LINE_RE = re.compile(
    r"^\s*(\d+)\s+([0-9]+\.[0-9]+)\s*(?:[▲▼─•]\s*)?([0-9,]+(?:\.[0-9]+)?)\s+([0-9.]+k?)\s*$"
)
VAL_LINE_RE = re.compile(r"Iter\s+(\d+):\s+Val loss\s+([0-9.]+)", re.IGNORECASE)
RICH_VAL_LINE_RE = re.compile(r"^\s*(\d+)\s+val\s+([0-9]+\.[0-9]+)\s+([0-9.]+s)", re.IGNORECASE)
TEST_LINE_RE = re.compile(r"Test loss\s+([0-9.]+)", re.IGNORECASE)
PEAK_MEM_RE = re.compile(r"Peak\s+mem(?:ory)?\s+([0-9.]+)\s+GB", re.IGNORECASE)


def directory_size_bytes(path: Path) -> int:
    """Return total byte size of a file or directory recursively."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def format_size(num_bytes: int) -> dict[str, Any]:
    mb = num_bytes / (1024 * 1024)
    gb = num_bytes / (1024 * 1024 * 1024)
    return {"bytes": num_bytes, "mb": round(mb, 2), "gb": round(gb, 3)}


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def parse_mlx_log(log_text: str) -> dict[str, Any]:
    """Extract train loss curve, val loss curve, test loss, and peak memory from mlx_lm.lora output.

    Supports both legacy (`Iter N: Train loss ...`) and mlx_lm 0.32+ rich table output.
    """
    clean_text = ANSI_ESCAPE_RE.sub("", log_text)
    train_curve: list[dict[str, float | int]] = []
    val_curve: list[dict[str, float | int]] = []
    peak_mem_gb = 0.0
    test_loss: float | None = None

    for line in clean_text.splitlines():
        m_val = VAL_LINE_RE.search(line)
        if m_val:
            val_curve.append({"iter": int(m_val.group(1)), "val_loss": float(m_val.group(2))})
        else:
            m_rval = RICH_VAL_LINE_RE.search(line)
            if m_rval:
                val_curve.append({"iter": int(m_rval.group(1)), "val_loss": float(m_rval.group(2))})

        m_tr = TRAIN_LINE_RE.search(line)
        if m_tr:
            mem = float(m_tr.group(3))
            peak_mem_gb = max(peak_mem_gb, mem)
            train_curve.append({"iter": int(m_tr.group(1)), "train_loss": float(m_tr.group(2)), "peak_mem_gb": mem})
        else:
            m_rtr = RICH_TRAIN_LINE_RE.search(line)
            if m_rtr:
                train_curve.append(
                    {
                        "iter": int(m_rtr.group(1)),
                        "train_loss": float(m_rtr.group(2)),
                        "tok_per_sec": float(m_rtr.group(3).replace(",", "")),
                    }
                )

        m_pm = PEAK_MEM_RE.search(line)
        if m_pm:
            peak_mem_gb = max(peak_mem_gb, float(m_pm.group(1)))

        m_te = TEST_LINE_RE.search(line)
        if m_te:
            test_loss = float(m_te.group(1))

    return {
        "train_curve": train_curve,
        "val_curve": val_curve,
        "test_loss": test_loss,
        "peak_mem_gb": round(peak_mem_gb, 3),
        "initial_train_loss": train_curve[0]["train_loss"] if train_curve else None,
        "final_train_loss": train_curve[-1]["train_loss"] if train_curve else None,
        "initial_val_loss": val_curve[0]["val_loss"] if val_curve else None,
        "final_val_loss": val_curve[-1]["val_loss"] if val_curve else None,
    }


def load_config(config_path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {config_path} must be a YAML mapping.")
    return cfg


def build_lora_command(config_file: Path, python_exe: str = sys.executable) -> list[str]:
    return [python_exe, "-m", "mlx_lm", "lora", "--config", str(config_file)]


def build_fuse_command(
    model_id: str,
    adapter_path: Path,
    save_path: Path,
    dequantize: bool = False,
    python_exe: str = sys.executable,
) -> list[str]:
    cmd = [
        python_exe,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        model_id,
        "--adapter-path",
        str(adapter_path),
        "--save-path",
        str(save_path),
    ]
    if dequantize:
        cmd.append("--dequantize")
    return cmd


def _run_streaming(cmd: list[str]) -> tuple[int, str]:
    """Run subprocess streaming output live while capturing full log text."""
    lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    return rc, "".join(lines)


def run_experiment(
    config_path: Path,
    data_dir: Path | None = None,
    adapter_path: Path | None = None,
    fuse_output: Path | None = None,
    iters: int | None = None,
    batch_size: int | None = None,
    summary_json: Path | None = None,
    skip_fuse: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute LoRA fine-tuning and optional fusion, returning structured metrics."""
    cfg = load_config(config_path)
    if data_dir is not None:
        cfg["data"] = str(data_dir)
    if adapter_path is not None:
        cfg["adapter_path"] = str(adapter_path)
    if iters is not None:
        cfg["iters"] = iters
        if isinstance(cfg.get("lr_schedule"), dict) and "arguments" in cfg["lr_schedule"]:
            args = list(cfg["lr_schedule"]["arguments"])
            if len(args) >= 2:
                args[1] = iters
                cfg["lr_schedule"]["arguments"] = args
    if batch_size is not None:
        cfg["batch_size"] = batch_size

    resolved_adapter = Path(cfg["adapter_path"])
    model_id = str(cfg["model"])

    summary: dict[str, Any] = {
        "model": model_id,
        "config_path": str(config_path),
        "data_dir": str(cfg["data"]),
        "adapter_path": str(resolved_adapter),
        "fuse_output": str(fuse_output) if (fuse_output and not skip_fuse) else None,
        "iters": cfg.get("iters"),
        "batch_size": cfg.get("batch_size"),
        "num_layers": cfg.get("num_layers"),
        "lora_rank": (cfg.get("lora_parameters") or {}).get("rank"),
        "learning_rate": cfg.get("learning_rate"),
        "dry_run": dry_run,
    }

    if dry_run:
        summary["lora_cmd"] = build_lora_command(config_path)
        if fuse_output and not skip_fuse:
            summary["fuse_cmd"] = build_fuse_command(model_id, resolved_adapter, fuse_output)
        return summary

    resolved_adapter.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
        yaml.safe_dump(cfg, tmp, sort_keys=False)
        tmp_cfg_path = Path(tmp.name)

    try:
        lora_cmd = build_lora_command(tmp_cfg_path)
        t0 = time.monotonic()
        rc, log_text = _run_streaming(lora_cmd)
        train_elapsed = round(time.monotonic() - t0, 2)
        if rc != 0:
            raise RuntimeError(f"mlx_lm lora failed with exit code {rc}:\n{log_text[-2000:]}")
    finally:
        tmp_cfg_path.unlink(missing_ok=True)

    metrics = parse_mlx_log(log_text)
    summary["train_elapsed_seconds"] = train_elapsed
    summary["metrics"] = metrics
    summary["adapter_size"] = format_size(directory_size_bytes(resolved_adapter))

    if fuse_output and not skip_fuse:
        fuse_output.parent.mkdir(parents=True, exist_ok=True)
        fuse_cmd = build_fuse_command(model_id, resolved_adapter, fuse_output)
        tf = time.monotonic()
        rc_f, fuse_log = _run_streaming(fuse_cmd)
        fuse_elapsed = round(time.monotonic() - tf, 2)
        if rc_f != 0:
            raise RuntimeError(f"mlx_lm fuse failed with exit code {rc_f}:\n{fuse_log[-2000:]}")
        summary["fuse_elapsed_seconds"] = fuse_elapsed
        summary["fused_model_size"] = format_size(directory_size_bytes(fuse_output))

    # Measure peak memory via /usr/bin/time if mlx_lm 0.32 rich mode omitted it
    if summary["metrics"]["peak_mem_gb"] == 0.0:
        m_rss = re.search(r"(\d+)\s+maximum resident set size", log_text, re.IGNORECASE)
        if m_rss:
            summary["metrics"]["peak_mem_gb"] = round(int(m_rss.group(1)) / (1024**3), 3)

    if summary_json:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and fuse Qwen3.5 LoRA adapters with mlx-lm.")
    parser.add_argument("--config", type=Path, required=True, help="LoRA YAML configuration file.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data directory.")
    parser.add_argument("--adapter-path", type=Path, default=None, help="Override adapter output directory.")
    parser.add_argument("--fuse-output", type=Path, default=None, help="Output directory for fused 4-bit model.")
    parser.add_argument("--iters", type=int, default=None, help="Override training iterations.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--summary-json", type=Path, default=None, help="Save run metrics & footprints to JSON.")
    parser.add_argument("--skip-fuse", action="store_true", help="Train adapter only without fusing.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved commands without running.")
    args = parser.parse_args(argv)

    summary = run_experiment(
        config_path=args.config,
        data_dir=args.data_dir,
        adapter_path=args.adapter_path,
        fuse_output=args.fuse_output,
        iters=args.iters,
        batch_size=args.batch_size,
        summary_json=args.summary_json,
        skip_fuse=args.skip_fuse,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
