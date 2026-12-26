#!/usr/bin/env python3
"""Move paired 16-bit unpacking after an identical 32-bit subgroup shuffle.

Shuffle(word & 0xffff, lane) and Shuffle(word >> 16, lane) relay the same
packed word from the same invocation. Relay it once, then unpack the result.
The transformation is integer-only, including when the halves carry fp16
or bf16 payloads; no new device capability or memory operation is needed.
"""

from collections import Counter, defaultdict
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, instructions

FLAG = "-DM2V_PACKED_SUBGROUP_RELAY"
TYPE_INT, CONSTANT, CONSTANT_NULL = 21, 43, 46
LOAD, FUNCTION_PARAMETER, EXTRACT, BITCAST, PHI = 61, 55, 81, 124, 245
SHR, AND, SHUFFLE = 194, 199, 345
# A new block, call, barrier or unrecognized instruction ends the slice.
# None of these instructions changes which invocations can take part.
PURE = {SHR, AND, SHUFFLE, 113, BITCAST, 128, 130, 132, 168, 169, 170,
        171, 196, 197, 198, 200}
TYPED = PURE | {CONSTANT, CONSTANT_NULL, LOAD, FUNCTION_PARAMETER, EXTRACT, PHI}
DECORATIONS = {71, 332, 5632}
GROUP_DECORATE = 74


def _inst(op, *args):
    return [((len(args) + 1) << 16) | op, *args]


def fold(data):
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    records = list(instructions(words))
    if not any(op == SHUFFLE for _, op, _ in records):
        return data, 0
    uint32 = {a[0] for _, op, a in records if op == TYPE_INT and a[1:] == (32, 0)}
    constants = {a[1]: a[2] for _, op, a in records
                 if op == CONSTANT and len(a) == 3 and a[0] in uint32}
    types = {a[1]: a[0] for _, op, a in records if op in TYPED and len(a) >= 2}
    # Treat an ID-like literal or a debug reference as an extra mention.
    # This can miss a fold, but cannot drop a shared or annotated unpack.
    mentions = Counter(v for _, _, a in records for v in a)
    decorated = {v for _, op, a in records
                 for v in (a[:1] if op in DECORATIONS else a[1:] if op == GROUP_DECORATE else ())}
    defs, pending = {}, defaultdict(dict)
    replace = {}
    bound = words[3]
    count = 0
    for at, op, a in records:
        if op not in PURE:
            defs.clear()
            pending.clear()
            continue
        if op in (SHR, AND):
            defs[a[1]] = (at, op, a)
        if op != SHUFFLE or len(a) != 5:
            continue
        ty, result, scope, piece, lane = a
        if ty not in uint32 or result in decorated or constants.get(scope) != 3 or mentions[piece] != 2:
            continue
        unpack = defs.get(piece)
        if not unpack:
            continue
        unpack_at, unpack_op, args = unpack
        if len(args) != 4 or args[0] != ty:
            continue
        word, literal = args[2:]
        if unpack_op == AND and constants.get(word) == 0xFFFF:
            word, literal = literal, word
        if constants.get(literal) != (0xFFFF if unpack_op == AND else 16) or types.get(word) != ty:
            continue
        key = (ty, scope, lane, word)
        parts = pending[key]
        other = parts.pop(SHR if unpack_op == AND else AND, None)
        if other is None:
            parts[unpack_op] = (at, result, unpack_at, unpack_op, literal)
            continue
        first, first_result, first_unpack, first_op, first_literal = other
        replace[first_unpack] = replace[unpack_at] = []
        replace[first] = (_inst(SHUFFLE, ty, bound, scope, word, lane)
                          + _inst(first_op, ty, first_result, bound, first_literal))
        replace[at] = _inst(unpack_op, ty, result, bound, literal)
        bound += 1
        count += 1

    if not count:
        return data, 0
    out = [*words[:3], bound, words[4]]
    for at, _, a in records:
        out.extend(replace.get(at, words[at:at + len(a) + 1]))
    return struct.pack(f"<{len(out)}I", *out), count


def rewrite_file(path):
    data, count = fold(path.read_bytes())
    if count:
        path.write_bytes(data)
    return count


if __name__ == "__main__":
    count = rewrite_file(Path(sys.argv[1]))
    print(f"spv_packed_relay: {count} paired subgroup relay(s)")
