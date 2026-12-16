"""Array backend: NumPy on the CPU (default) or CuPy on an NVIDIA GPU.

Gravity is one implementation, not two.  Set GRAVITY_BACKEND=cupy before
starting Python and the same forward/backward runs on the GPU, which is what
the Colab notebook does.  Inference on a Raspberry Pi stays on NumPy.

    GRAVITY_BACKEND=cupy python -m gravity.train ...
"""

from __future__ import annotations

import os

GPU_NAMES = {"cupy", "gpu", "cuda"}


def select(name: str | None = None):
    choice = (name or os.environ.get("GRAVITY_BACKEND") or "numpy").strip().lower()

    if choice in GPU_NAMES:
        try:
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() == 0:
                raise RuntimeError("no CUDA device")

            return cp, "cupy"
        except Exception as exc:  # noqa: BLE001 - fall back, never crash a run
            print(f"gravity: GPU backend unavailable ({exc}); using NumPy on the CPU")

    import numpy as np

    return np, "numpy"


xp, NAME = select()


def to_numpy(a):
    """Bring a device array back to the host (no-op for NumPy arrays)."""
    get = getattr(a, "get", None)
    return get() if callable(get) else a


def is_gpu() -> bool:
    return NAME == "cupy"


def describe_backend() -> str:
    return f"backend={NAME}" + (" (NVIDIA GPU)" if is_gpu() else " (CPU)")
