#!/usr/bin/env python3
"""Rebuild the seed corpus from Project Gutenberg.

    python data/download.py            # writes data/seed/quijote.txt
    python data/download.py --force    # overwrite it

The novel itself is public domain (Cervantes, 1605/1615); this script strips
Project Gutenberg's boilerplate so the file is just the text.  Credit and the
canonical source link are in data/README.md.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URL = "https://www.gutenberg.org/cache/epub/2000/pg2000.txt"
OUT = Path(__file__).parent / "seed" / "quijote.txt"
START = "*** START OF THE PROJECT GUTENBERG EBOOK"
END = "*** END OF THE PROJECT GUTENBERG EBOOK"


def strip_boilerplate(raw: str) -> str:
    start = raw.find(START)
    end = raw.find(END)
    body = raw[raw.find("\n", start) + 1 : end] if start >= 0 and end > start else raw
    return body.replace("\r\n", "\n").strip() + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--url", default=URL)
    args = ap.parse_args(argv)

    if OUT.exists() and not args.force:
        print(f"{OUT} already there ({OUT.stat().st_size} bytes); use --force to rebuild")
        return 0

    with urllib.request.urlopen(args.url, timeout=60) as fh:
        raw = fh.read().decode("utf-8", errors="replace")

    text = strip_boilerplate(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
