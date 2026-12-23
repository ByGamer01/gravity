"""Corpus loading: a folder of .txt files becomes one numpy buffer of bytes."""

from __future__ import annotations

import re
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


USER_TURN = re.compile(rb"(?m)^<usuario> ([^\n]*\n(?:(?!<(?:usuario|gravity)> )[^\n]+\n)*"
                       rb"(?:<gravity> )?)")


def reply_mask(raw: bytes) -> np.ndarray:
    """1 where a byte is a training target, 0 on the user's message and the reply marker.

    The user's message runs from "<usuario> " to the next turn marker or blank line, so every
    line of it (pasted code included) is masked. The "<usuario> " marker stays a target:
    predicting it is how the model ends its reply. Text with no chat markers is all ones, so
    prose mixed into the corpus still trains.
    """
    mask = np.ones(len(raw), dtype=np.uint8)

    for m in USER_TURN.finditer(raw):
        mask[m.start(1) : m.end(1)] = 0

    return mask


class Corpus:
    """Train/validation split over a byte buffer (validation = the tail)."""

    def __init__(self, raw: bytes, val_bytes: int = 65536, sft: bool = False):
        # uint8, not int64: 1 byte per character instead of 8 (500 MB of text stays
        # 500 MB, not 4 GB); only the batch fed to the model is converted.
        data = np.frombuffer(raw, dtype=np.uint8)

        if len(data) < val_bytes * 2:
            val_bytes = max(len(data) // 10, 1)

        self.val = data[-val_bytes:]
        self.train = data[:-val_bytes]
        self.raw = raw
        mask = reply_mask(raw) if sft else None
        self.mask = None if mask is None else mask[: len(self.train)]
        self.val_mask = None if mask is None else mask[len(self.train) :]

    def __len__(self):
        return len(self.train)

    def batch(self, rng, batch, ctx):
        hi = len(self.train) - ctx - 1
        starts = rng.integers(0, hi, size=batch)
        x = np.stack([self.train[i : i + ctx] for i in starts]).astype(np.int64)
        y = np.stack([self.train[i + 1 : i + 1 + ctx] for i in starts]).astype(np.int64)

        if self.mask is not None:
            # Target -1 is skipped by the loss and its gradient.
            keep = np.stack([self.mask[i + 1 : i + 1 + ctx] for i in starts])
            y[keep == 0] = -1

        return x, y

    def val_batch(self, batch, ctx, offset_tokens: int = 4096):
        """A fixed, deterministic slice of the validation tail. With sft its targets are masked
        as in training, so the loss that picks checkpoints scores only the replies."""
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

        x, y = np.stack(xs).astype(np.int64), np.stack(ys).astype(np.int64)

        if self.val_mask is not None:
            seg = self.val_mask[start : start + need]
            keep = np.stack([seg[i * stride + 1 : i * stride + 1 + ctx] for i in range(batch)])
            y[keep == 0] = -1

        return x, y
