#!/usr/bin/env python3
"""Evict one model directory's files from the page cache (for cold-load benchmarks).

`posix_fadvise(POSIX_FADV_DONTNEED)` on every regular file below each given
directory, so the next launch reads the weights from disk again without
dropping the whole system's page cache (other services keep theirs). Linux
drops only clean pages this way, which read-only weight files are. Pass it to
Gufo's model-bench as `--drop-caches "python3 tools/evict_files.py <model dir>"`.
Prints the number of files and bytes advised; exit 1 if a path is missing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def evict(root: Path) -> tuple[int, int]:
    files = size = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            size += os.fstat(fd).st_size
            files += 1
        finally:
            os.close(fd)
    return files, size


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: evict_files.py DIR [DIR...]", file=sys.stderr)
        return 2
    for name in argv:
        root = Path(name)
        if not root.is_dir():
            print(f"evict_files: not a directory: {name}", file=sys.stderr)
            return 1
        files, size = evict(root)
        print(f"evict_files: {files} files, {size} bytes advised DONTNEED under {root.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
