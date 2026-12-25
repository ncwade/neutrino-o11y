"""Training utilities for clean synthetic Qwen3.5 MLX LoRA fine-tuning.

LICENSE NOTICE (Fermion Community License 1.1 §4.1):
All training data produced or consumed by this package for Qwen3.5 (or any
non-Derivative model) MUST be 100% clean synthetic/procedural observability
trajectories. Never feed Neutrino-2 outputs into Qwen3.5 training.
"""

__all__ = [
    "dataset_prep",
    "mlx_lora",
    "serve_mlx",
    "synth_data",
]
