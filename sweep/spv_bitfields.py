#!/usr/bin/env python3
"""Combine 32-bit packed-data extraction idioms after clspv, before spirv-val.

Keep the outer result ID and replace a single-use shift/mask pair with one
core SPIR-V bitfield instruction. No loads, flags, or control flow change.
"""
import struct
import sys
from collections import Counter
from pathlib import Path

from spv_coherent import MAGIC, OP_CONSTANT, instructions

OP_TYPE_INT = 21
OP_FUNCTION, OP_FUNCTION_END, OP_LABEL = 54, 56, 248
OP_DECORATE, OP_GROUP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING = 71, 74, 332, 5632
SHR, ASHR, SHL, AND = 194, 195, 196, 199
BFE_S, BFE_U = 202, 203
PATTERN_OPS = {SHR, ASHR, SHL, AND}
# These producers all start with a type and result ID. Unknown producers
# are skipped: shifts and masks allow different signedness for Base, but
# the extract requires the exact same type ID for both Base and Result.
TYPED_PRODUCERS = {
    12, 43, 46, 50, 52,                 # ExtInst, (spec) constants
    55, 57, 61, 77, 81, 83,             # parameters, calls, loads, extract/copy
    109, 110, 113, 114, 124,            # conversions and bitcast
    126, 128, 130, 132, 134, 135, 137, 138, 139,  # integer arithmetic
    169, 245,                            # Select, Phi
    *range(194, 206),                    # shifts and bitwise ops
}


def _low_width(mask):
    return mask.bit_length() if mask and not (mask & (mask + 1)) else 0


def _match(op, lhs, rhs, inner, literal):
    """(instruction start, result type, opcode, base, offset, width), or None."""
    if op == AND:
        # A right shift may be arithmetic: we only keep original bits, never
        # the sign fill. The mask and shift result can be in either order.
        for shifted, mask_id in ((lhs, rhs), (rhs, lhs)):
            if (old := inner(shifted)) and old[1] in (SHR, ASHR) and (mask := literal(mask_id)) is not None:
                at, _, (ty, _, base, offset_id) = old
                offset, width = literal(offset_id), _low_width(mask)
                if offset is not None and 0 < offset < 32 and 0 < width <= 32 - offset:
                    return at, ty, BFE_U, base, offset, width
    elif op in (SHR, ASHR) and (offset := literal(rhs)) is not None and 0 < offset < 32 and (old := inner(lhs)):
        at, prev, (ty, _, a, b) = old
        if op == ASHR and prev == SHL and (left := literal(b)) is not None and 0 < left <= offset:
            return at, ty, BFE_S, a, offset - left, 32 - offset
        if op == SHR and prev == AND:
            for base, mask_id in ((a, b), (b, a)):
                if (mask := literal(mask_id)) is not None and (width := _low_width(mask >> offset)):
                    return at, ty, BFE_U, base, offset, width
    return None


def fold(data):
    """Return the rewritten module and exact number of combined pairs."""
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    if len(words) < 5 or words[0] != MAGIC:
        raise ValueError("expected little-endian SPIR-V")
    code = list(instructions(words))
    ints = {p[0] for _, op, p in code if op == OP_TYPE_INT and p[1] == 32}
    value_types = {p[1]: p[0] for _, op, p in code if op in TYPED_PRODUCERS and p[0] in ints}
    literals = {p[1]: (p[0], p[2]) for _, op, p in code if op == OP_CONSTANT and len(p) == 3 and p[0] in ints}
    constant_ids = {value: ident for ident, value in literals.items()}
    # Count raw operand occurrences rather than guessing unknown instruction
    # grammars. A literal equal to this ID can only prevent a combine; it
    # cannot let a live result (including an annotation reference) be erased.
    mentions = Counter(word for _, _, p in code for word in p)
    decorated = {target for _, op, p in code for target in (
        p[:1] if op in (OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING) else p[1:] if op == OP_GROUP_DECORATE else ()
    )}
    added, erased, replacement = [], set(), {}
    block = {}

    def literal(ident):
        return literals[ident][1] if ident in literals else None

    def inner(ident):
        old = block.get(ident)
        if old is not None and mentions[ident] == 2 and old[0] not in replacement and old[0] not in erased:
            return old
        return None

    def constant(ty, value):
        key = (ty, value)
        if key not in constant_ids:
            constant_ids[key] = words[3]
            words[3] += 1
            added.extend([(4 << 16) | OP_CONSTANT, ty, constant_ids[key], value])
        return constant_ids[key]

    for at, op, p in code:
        if op in (OP_LABEL, OP_FUNCTION_END):
            block.clear()
        if op not in PATTERN_OPS or len(p) != 4 or p[0] not in ints:
            continue
        ty, result, lhs, rhs = p
        spec = _match(op, lhs, rhs, inner, literal) if result not in decorated else None
        if spec and spec[1] == ty and value_types.get(spec[3]) == ty:
            old, _, extract, base, offset, width = spec
            replacement[at] = [(6 << 16) | extract, ty, result, base, constant(ty, offset), constant(ty, width)]
            erased.add(old)
        block[result] = (at, op, p)

    if not replacement:
        return data, 0
    out = words[:5]
    for at, op, p in code:
        if op == OP_FUNCTION and added:
            out.extend(added)
            added.clear()
        if at not in erased:
            out.extend(replacement.get(at, words[at:at + 1 + len(p)]))
    return struct.pack(f"<{len(out)}I", *out), len(replacement)


def main():
    path = Path(sys.argv[1])
    rewritten, count = fold(path.read_bytes())
    if count:
        path.write_bytes(rewritten)
        print(f"spv_bitfields: {count} packed extraction pairs combined", file=sys.stderr)


if __name__ == "__main__":
    main()
