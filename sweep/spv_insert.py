#!/usr/bin/env python3
"""Fold packed-word assembly, not extraction: lo | (hi << k) -> OpBitFieldInsert.

The low operand must be proven zero at and above k. Inserting all 32-k high
bits then reproduces the original word, including truncation of hi. The pass
only removes a single-use shift in the same block and preserves the OR's ID.
This needs core Shader SPIR-V only; memory and control flow are untouched.
"""

import struct
import sys
from collections import Counter
from pathlib import Path

from spv_coherent import MAGIC, instructions

OP_TYPE_INT = 21
OP_CONSTANT, OP_CONSTANT_NULL = 43, 46
OP_FUNCTION, OP_LABEL = 54, 248
OP_UCONVERT = 113
OP_SHR, OP_SHL, OP_OR, OP_AND = 194, 196, 197, 199
OP_INSERT = 201
OP_GROUP_DECORATE = 74
DECORATIONS = {71, 332, 5632}  # OpDecorate, OpDecorateId, OpDecorateString
# Producers whose first two operands are (result type, result ID). Unknown
# producers are treated as having neither a known type nor known zero bits.
TYPED = {
    12, 43, 46, 50, 52, 55, 57, 61, 77, 81, 83, 109, 110, 113, 114, 124,
    128, 130, 132, 134, 137, 169, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 245,
}
FULL = (1 << 32) - 1


def fold(data):
    """Return (SPIR-V bytes, number of eliminated shifts) for a clspv module."""
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    if len(words) < 5 or words[0] != MAGIC:
        raise ValueError("expected little-endian SPIR-V")
    insts = list(instructions(words))
    widths = {p[0]: p[1] for _, op, p in insts if op == OP_TYPE_INT}
    types = {p[1]: p[0] for _, op, p in insts if op in TYPED}
    literals = {p[1]: p[2] for _, op, p in insts if op == OP_CONSTANT and widths.get(p[0]) == 32}
    literals.update({p[1]: 0 for _, op, p in insts if op == OP_CONSTANT_NULL and widths.get(p[0]) == 32})
    decorated = {target for _, op, p in insts
                 for target in (p[:1] if op in DECORATIONS else p[1:] if op == OP_GROUP_DECORATE else ())}

    # Count every occurrence, including names, decorations, nonsemantic uses,
    # and even literals that happen to equal IDs. Overcounting can only stop
    # a rewrite; it cannot make an instruction look single-use.
    mentions = Counter(v for _, _, p in insts for v in p)
    mask = dict(literals)  # conservative sets of bits that can be one
    shifts = {}
    remove, replace = set(), {}
    constants = {(types[ident], literal): ident for ident, literal in literals.items()}
    added = []

    def constant(ty, literal):
        key = ty, literal
        if key not in constants:
            ident = words[3]
            words[3] += 1
            constants[key] = ident
            added.extend(((4 << 16) | OP_CONSTANT, ty, ident, literal))
        return constants[key]

    for at, op, p in insts:
        if op in (OP_FUNCTION, OP_LABEL):
            shifts.clear()
        if op not in (OP_UCONVERT, OP_SHL, OP_SHR, OP_AND, OP_OR) or widths.get(p[0]) != 32:
            continue
        ty, dst, lhs, *rhs = p
        if op == OP_UCONVERT:
            src_width = widths.get(types.get(lhs))
            if src_width is not None and src_width < 32:
                mask[dst] = (1 << src_width) - 1
            continue
        r = rhs[0]
        if op in (OP_SHL, OP_SHR):
            amount = literals.get(r)
            if amount is None or not 0 <= amount < 32:
                continue
            old = mask.get(lhs, FULL)
            if op == OP_SHL:
                mask[dst] = (old << amount) & FULL
                if amount and mentions[dst] == 2:
                    shifts[dst] = at, lhs, r, amount
            else:
                mask[dst] = old >> amount
            continue

        a, b = mask.get(lhs, FULL), mask.get(r, FULL)
        if op == OP_AND:
            mask[dst] = a & b
            continue
        mask[dst] = a | b
        if dst in decorated:
            continue
        for base, shifted in ((lhs, r), (r, lhs)):
            if shifted not in shifts:
                continue
            shift_at, insert, offset_id, offset = shifts[shifted]
            if types.get(base) != ty or types.get(insert) != ty or mask.get(base, FULL) >> offset:
                continue
            replace[at] = ((7 << 16) | OP_INSERT, ty, dst, base, insert, offset_id, constant(ty, 32 - offset))
            remove.add(shift_at)
            break

    if not replace:
        return data, 0
    out = words[:5]
    for at, op, _ in insts:
        if op == OP_FUNCTION and added:
            out.extend(added)
            added.clear()
        if at not in remove:
            out.extend(replace.get(at, words[at:at + (words[at] >> 16)]))
    return struct.pack(f"<{len(out)}I", *out), len(replace)


def rewrite_file(path):
    data, count = fold(path.read_bytes())
    if count:
        path.write_bytes(data)
    return count


if __name__ == "__main__":
    count = rewrite_file(Path(sys.argv[1]))
    print(f"spv_insert: {count} packed field joins")
