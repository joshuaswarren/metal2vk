#!/usr/bin/env python3
"""Compose dependent SPIR-V OpVectorShuffle masks in one basic block.

Fuse a single-use shuffled intermediate only when the composed mask needs
at most two original vectors. Keep the outer result ID and never introduce
an operation, value, type, or capability other than the replacement shuffle.
"""
import struct
import sys
from collections import Counter
from pathlib import Path

from spv_coherent import MAGIC, instructions

TYPE_VECTOR, SHUFFLE, LABEL, FUNCTION_END = 23, 79, 248, 56
DECORATE, GROUP_DECORATE, DECORATE_ID, DECORATE_STRING = 71, 74, 332, 5632
UNDEFINED = 0xFFFFFFFF
# Typed vector producers; each has Result Type and Result ID first. Unknown
# producers simply prevent a combine. Do not infer types from raw operands.
TYPED = {1, 12, 44, 46, 51, 52, 55, 57, 61, 78, 80, 81, 82, 83, 169, 245,
         SHUFFLE, *range(109, 125), *range(126, 153), *range(194, 206), *range(333, 367)}


def _lanes(ins, widths):
    _, result, a, b, *mask = ins
    if a not in widths or b not in widths or len(mask) != widths.get(result):
        return None
    n, m = widths[a], widths[b]
    if any(i != UNDEFINED and i >= n + m for i in mask):
        return None
    return [None if i == UNDEFINED else (a, i) if i < n else (b, i - n) for i in mask]


def _compose(outer, inner, widths):
    """Return replacement operands, or None for an unencodable mask."""
    lanes = _lanes(outer, widths)
    if lanes is None:
        return None
    expanded = []
    for lane in lanes:
        if lane is not None and lane[0] in inner:
            src, i = lane
            lane = inner[src][i]
            if lane is None:
                # Do not split one undefined intermediate lane into several
                # independently undefined result lanes.
                return None
        expanded.append(lane)
    sources = list(dict.fromkeys(lane[0] for lane in expanded if lane is not None))
    if not 1 <= len(sources) <= 2:
        return None
    first, last = sources[0], sources[-1]
    mask = [UNDEFINED if entry is None else entry[1] + (0 if entry[0] == first else widths[first])
            for entry in expanded]
    return [*outer[:2], first, last, *mask]


def fold(data):
    """Return the binary and number of removed shuffle instructions."""
    words = struct.unpack(f'<{len(data) // 4}I', data)
    if len(words) < 5 or words[0] != MAGIC:
        raise ValueError('expected little-endian SPIR-V')
    code = list(instructions(words))
    vectors = {p[0]: p[2] for _, op, p in code if op == TYPE_VECTOR and p[2] in (2, 3, 4)}
    widths = {p[1]: vectors[p[0]] for _, op, p in code if op in TYPED and p[0] in vectors}
    # Counting raw operand words may conservatively block removal when a
    # literal equals an ID, but cannot miss uses, names or debug references.
    refs = Counter(x for _, _, p in code for x in p)
    decorated = {x for _, op, p in code for x in (
        p[:1] if op in (DECORATE, DECORATE_ID, DECORATE_STRING) else p[1:] if op == GROUP_DECORATE else ()
    )}
    block, replacements, removed = {}, {}, set()
    for at, op, original in code:
        if op in (LABEL, FUNCTION_END):
            block.clear()
        if op != SHUFFLE or original[1] not in widths:
            continue
        outer = list(original)
        result = outer[1]
        # Each successful iteration removes at least one earlier instruction.
        # A chain that became composable only after this step is reconsidered.
        for _ in range(len(block)) if result not in decorated else ():
            candidates = {}
            for src in dict.fromkeys(outer[2:4]):
                if src not in block or src in decorated or refs[src] != 1 + outer[2:4].count(src):
                    continue
                prev_at, prev = block[src]
                lanes = _lanes(prev, widths)
                if lanes is not None:
                    candidates[src] = (prev_at, prev, lanes)
            if not candidates:
                break
            # Try folding both operands together first: each alone may need
            # three sources while folding both returns to the original two.
            for ids in (list(candidates), *([src] for src in candidates if len(candidates) > 1)):
                rewritten = _compose(outer, {src: candidates[src][2] for src in ids}, widths)
                if rewritten is not None:
                    break
            else:
                break
            refs.subtract(outer)
            for src in ids:
                prev_at, prev, _ = candidates[src]
                refs.subtract(prev)
                removed.add(prev_at)
                del block[src]
            refs.update(rewritten)
            outer = rewritten
            replacements[at] = outer
        block[result] = (at, outer)
    if not removed:
        return data, 0
    out = list(words[:5])
    for at, op, p in code:
        if at not in removed:
            args = replacements.get(at, p)
            out.extend([((len(args) + 1) << 16) | op, *args])
    return struct.pack(f'<{len(out)}I', *out), len(removed)


if __name__ == '__main__':
    path = Path(sys.argv[1])
    output, count = fold(path.read_bytes())
    if count:
        path.write_bytes(output)
    print(count)
