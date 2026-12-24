#!/usr/bin/env python3
"""spvdiff.py BASE_DIR HEAD_DIR: the .spv files of two runs, compared byte for byte by their path below each directory."""
import hashlib
import pathlib
import sys


def modules(d):
    d = pathlib.Path(d)
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob("*.spv")}


b, h = (modules(d) for d in sys.argv[1:3])
both = sorted(set(b) & set(h))
other = [k for k in both if b[k] != h[k]]
print(f"spv: base {len(b)}, head {len(h)}, in both {len(both)}, same bytes {len(both) - len(other)}, different {len(other)}")
print(f"only in base: {sorted(set(b) - set(h))}")
print(f"only in head: {sorted(set(h) - set(b))}")
for k in other:
    print("  DIFF", k)
