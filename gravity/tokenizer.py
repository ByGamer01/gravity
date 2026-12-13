"""Byte-level "tokenizer": 256 symbols, no vocabulary file, no OOV.

Text <-> bytes goes through UTF-8, so Gravity reads any language and any
emoji, and a Raspberry Pi never has to download a tokenizer.
"""

from __future__ import annotations

import numpy as np

VOCAB = 256


def encode(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-8", errors="replace"), dtype=np.uint8).astype(np.int64)


def decode(ids) -> str:
    arr = np.asarray(ids, dtype=np.int64).reshape(-1)
    arr = arr[(arr >= 0) & (arr < 256)].astype(np.uint8)
    return arr.tobytes().decode("utf-8", errors="replace")
