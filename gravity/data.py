"""Corpus loading: a folder of .txt files becomes one numpy buffer of bytes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

TEXT_SUFFIXES = {".txt", ".md"}


def find_texts(paths) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]

    files: list[Path] = []

    for raw in paths:
        p = Path(raw)

        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in TEXT_SUFFIXES))
        elif p.suffix.lower() in TEXT_SUFFIXES:
            files.append(p)

    return files


def read_bytes(paths) -> bytes:
    """Concatenate every text file found, separated by a blank line."""
    chunks = []

    for f in find_texts(paths):
        chunks.append(Path(f).read_bytes())

    return b"\n\n".join(chunks)


def to_array(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.uint8).astype(np.int64)


class Corpus:
    """Train/validation split over a byte buffer (validation = the tail)."""

    def __init__(self, raw: bytes, val_bytes: int = 65536):
        # uint8, not int64: 1 byte per character instead of 8 (500 MB of text stays
        # 500 MB, not 4 GB); only the batch fed to the model is converted.
        data = np.frombuffer(raw, dtype=np.uint8)

        if len(data) < val_bytes * 2:
            val_bytes = max(len(data) // 10, 1)

        self.val = data[-val_bytes:]
        self.train = data[:-val_bytes]
        self.raw = raw

    def __len__(self):
        return len(self.train)

    def batch(self, rng, batch, ctx):
        hi = len(self.train) - ctx - 1
        starts = rng.integers(0, hi, size=batch)
        x = np.stack([self.train[i : i + ctx] for i in starts]).astype(np.int64)
        y = np.stack([self.train[i + 1 : i + 1 + ctx] for i in starts]).astype(np.int64)
        return x, y

    def val_batch(self, batch, ctx, offset_tokens: int = 4096):
        """A fixed, deterministic slice of the validation tail."""
        ctx = min(ctx, len(self.val) - 1)
        stride = max(ctx, 1)
        need = batch * stride + 1

        if need > len(self.val):
            batch = max(1, (len(self.val) - 1) // stride)
            need = batch * stride + 1

        start = min(offset_tokens, max(len(self.val) - need, 0))
        seg = self.val[start : start + need]
        xs, ys = [], []

        for i in range(batch):
            a = i * stride
            xs.append(seg[a : a + ctx])
            ys.append(seg[a + 1 : a + 1 + ctx])

        return np.stack(xs).astype(np.int64), np.stack(ys).astype(np.int64)
