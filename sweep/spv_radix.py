#!/usr/bin/env python3
"""Cancel integer tensor-coordinate decomposition followed by a flatten.

    (n / d) * d + n % d  ->  n
    ((n / (H*T)) * H + (n % (H*T)) / T) * T + (n % (H*T)) % T  ->  n

All divisions/remainders are unsigned. The second identity follows by applying
the first at both radices, with multiplication associative modulo 2**32. It
does not require the stride product to fit in 32 bits: a wrapped stride is
precisely the divisor used by the original shader. Zero divisors are outside
the defined domain of the original instructions.

Keep the root result ID and prune only now-dead arithmetic in the matched DAG;
 another consumer may still need the separate batch/head coordinates.
"""

from collections import Counter
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, instructions

(TYPE_INT, CONSTANT, SPEC_CONSTANT, COPY, COMPOSITE_EXTRACT, COMPOSITE_INSERT,
 VECTOR_SHUFFLE) = (21, 43, 50, 83, 81, 82, 79)
IADD, IMUL, UDIV, UMOD = 128, 132, 134, 137
ARITH = {IADD, IMUL, UDIV, UMOD}
DECORATE, GROUP_DECORATE, DECORATE_ID, DECORATE_STRING = 71, 74, 332, 5632


def mentions(op, args):
    """Include every possible ID, plus definition IDs; ignore known literals."""
    if op in (TYPE_INT, 22):  # OpType{Int,Float}: width and encoding
        return args[:1]
    if op in (CONSTANT, SPEC_CONSTANT, COMPOSITE_EXTRACT):
        return args[:3] if op == COMPOSITE_EXTRACT else args[:2]
    if op in (COMPOSITE_INSERT, VECTOR_SHUFFLE):
        return args[:4]
    if op == 72:  # OpMemberDecorate: member number and decoration are literals
        return args[:1] + args[3:]
    if op in (DECORATE, DECORATE_ID, DECORATE_STRING):
        return args[:1] + args[2:]  # decoration enum is a literal
    return args


def fold(data):
    """Return (optimized module, matched flattens, dead arithmetic removed)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack('<I', MAGIC):
        return data, 0, 0
    words = struct.unpack(f'<{len(data) // 4}I', data)
    rec = list(instructions(words))
    types = {a[0] for _, op, a in rec if op == TYPE_INT and a[1] == 32}
    # Integer arithmetic can accept a differently signed operand type of
    # the same width. OpCopyObject requires identical types. clspv normally
    # emits just one scalar i32 type; only rewrite where that proves equality.
    if len(types) != 1:
        return data, 0, 0
    defs = {a[1]: (op, a) for _, op, a in rec if op in ARITH and a[0] in types}
    if not any(op == UMOD for op, _ in defs.values()):
        return data, 0, 0
    decorated = {target for _, op, a in rec
                 for target in (a[:1] if op in (DECORATE, DECORATE_ID, DECORATE_STRING)
                                else a[1:] if op == GROUP_DECORATE else ())}

    def get(node, op, ty):
        actual, a = defs.get(node, (None, ()))
        return a[2:] if actual == op and a[0] == ty else ()

    def other(node, op, ty, anchor):
        pair = get(node, op, ty)
        if pair and anchor in pair:
            return pair[1] if pair[0] == anchor else pair[0]
        return None

    def match(ty, scaled, digit):
        digit_args = get(digit, UMOD, ty)
        if not digit_args:
            return None
        inner_x, t = digit_args
        row = other(scaled, IMUL, ty, t)
        if get(row, UDIV, ty) == (inner_x, t):
            return inner_x, {scaled, digit, row}

        outer_rem = get(inner_x, UMOD, ty)
        row_args = get(row, IADD, ty)
        if not outer_rem or not row_args:
            return None
        n, stride = outer_rem
        h = other(stride, IMUL, ty, t)
        if h is None:
            return None
        for batch_scaled, head in (row_args, row_args[::-1]):
            if get(head, UDIV, ty) != (inner_x, t):
                continue
            batch = other(batch_scaled, IMUL, ty, h)
            if get(batch, UDIV, ty) == (n, stride):
                return n, {scaled, digit, row, inner_x, stride, batch_scaled, head, batch}
        return None

    replace = {}
    candidates = set()
    for root, (op, a) in defs.items():
        ty, _, lhs, rhs = a
        if op != IADD or root in decorated:
            continue
        found = match(ty, lhs, rhs) or match(ty, rhs, lhs)
        if found:
            index, matched = found
            replace[root] = (ty, root, index)
            candidates.update(matched)
    if not replace:
        return data, 0, 0

    def replacement(op, a):
        return (COPY, replace[a[1]]) if op == IADD and a[1] in replace else (op, a)

    links = Counter(i for _, op, a in rec for i in mentions(*replacement(op, a)))
    ready = [i for i in candidates if links[i] == 1]
    dead = set()
    while ready:
        i = ready.pop()
        op, a = defs[i]
        if i in replace or i in dead or links[i] != 1:
            continue
        dead.add(i)
        for src in a[2:]:
            links[src] -= 1
            if src in candidates and links[src] == 1:
                ready.append(src)

    out = list(words[:5])
    for at, op, a in rec:
        if op in ARITH and a[1] in dead:
            continue
        if op == IADD and a[1] in replace:
            out.extend(((4 << 16) | COPY, *replace[a[1]]))
        else:
            out.extend(words[at:at + 1 + len(a)])
    return struct.pack(f'<{len(out)}I', *out), len(replace), len(dead)


def rewrite_file(path):
    candidate, count, removed = fold(path.read_bytes())
    if count:
        path.write_bytes(candidate)
    return count, removed


if __name__ == '__main__':
    folds, dead = rewrite_file(Path(sys.argv[1]))
    print(f'spv_radix: folded {folds} flattens, removed {dead} dead coordinate instructions')
