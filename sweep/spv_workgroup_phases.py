#!/usr/bin/env python3
"""Fuse independent Workgroup phases by moving already-ready tile stores.

Within one block, hoist ready tile stores to a common full fence.
The preceding phase may not access those stores' allocations, and the next
phase may not write an allocation read by the phase being joined to it.
Keep the two-phase case intact; require at least two eliminated fences.
"""

from collections import Counter
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, instructions

FLAG = "-DM2V_FUSE_WORKGROUP_PHASES"
NAME, ENTRY, CAPABILITY, EXECUTION_MODE = 5, 15, 17, 16
TYPE_INT, TYPE_FLOAT, TYPE_POINTER = 21, 22, 32
CONSTANT, CONSTANT_NULL, VARIABLE = 43, 46, 59
LOAD, STORE, ACCESS, IN_BOUNDS = 61, 62, 65, 66
DECORATE, GROUP_DECORATE, BARRIER = 71, 74, 224
WG, WG_SCOPE, WG_ACQ_REL, WG_EXPLICIT_LAYOUT = 4, 2, 0x108, 4428
PURE = {77, 79, 80, 81, 82, 83, 109, 110, 111, 112, 113, 114, 115, 124,
        126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137,
        164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175,
        176, 177, 178, 179, 194, 195, 196, 197, 198, 199, 200}
TYPED = PURE | {CONSTANT, CONSTANT_NULL, VARIABLE, LOAD, ACCESS, IN_BOUNDS, 55, 245}


def _id_words(op, a):
    if op == CONSTANT:
        return a[:2]
    if op == TYPE_POINTER:
        return a[0], a[2]
    if op == VARIABLE:
        return a[:2] + a[3:]  # storage class is a literal, initializer is an ID
    if op in (TYPE_INT, TYPE_FLOAT, EXECUTION_MODE):
        return a[:1]
    if op == DECORATE:
        return a[:1] if a[1] in (6, 7, 11, 30, 31, 33, 34, 35, 44) else a[:1] + a[2:]
    if op == 72:  # OpMemberDecorate: member number and decoration are not IDs
        return a[:1] if a[2] in (6, 7, 11, 30, 31, 33, 34, 35, 44) else a[:1] + a[3:]
    return a


def fold(data):
    """Return (module bytes, count of fused Workgroup phase pairs)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    records = list(instructions(words))
    if sum(op == BARRIER for _, op, _ in records) < 4:
        return data, 0
    if any((op == CAPABILITY and a == (WG_EXPLICIT_LAYOUT,)) or
           (op == DECORATE and a[1] in (20, 5356)) for _, op, a in records):
        return data, 0

    uint32 = {a[0] for _, op, a in records if op == TYPE_INT and a[1:] == (32, 0)}
    sizes = {a[0]: a[1] // 8 for _, op, a in records if op in (TYPE_INT, TYPE_FLOAT)}
    wg_types = {a[0]: a[2] for _, op, a in records if op == TYPE_POINTER and a[1] == WG}
    roots = {a[1]: a[0] for _, op, a in records if op == VARIABLE and a[2] == WG}
    constants = {a[1]: a[2] for _, op, a in records if op == CONSTANT and len(a) == 3 and a[0] in uint32}
    declared = {a[1]: at for at, op, a in records if op in TYPED and len(a) >= 2}
    decorated = {v for _, op, a in records
                 for v in (a[:1] if op in (DECORATE, 332, 5632) else a[1:] if op == GROUP_DECORATE else ())}
    paths = {root: (root, ty) for root, ty in roots.items()}
    allowed = Counter({v: 1 for v in roots})
    for _, op, a in records:
        if (op in (ACCESS, IN_BOUNDS) and a[2] in roots and
                wg_types.get(a[0]) in sizes and a[1] not in decorated):
            paths[a[1]] = (a[2], a[0])
            allowed[a[1]] += 1
            allowed[a[2]] += 1
    mentions = Counter(v for _, op, a in records for v in _id_words(op, a))
    for _, op, a in records:
        if op in (NAME, ENTRY):
            allowed.update(v for v in a if v in paths)
        elif op == LOAD and a[2] in paths:
            allowed[a[2]] += 1
        elif op == STORE and a[0] in paths:
            allowed[a[0]] += 1
    escaped = {root for ptr, (root, _) in paths.items() if allowed[ptr] != mentions[ptr]}
    escaped.update(roots.keys() & decorated)

    fences, phases = [], []
    reads, writes, stores = set(), set(), []
    move, delete = {}, set()
    fused = 0

    def finish_run():
        nonlocal fused
        start = 0
        while start + 3 < len(fences):
            enter = fences[start + 1]
            before_reads, before_writes, _ = phases[start]
            middle_reads, middle_writes, middle_stores = phases[start + 1]
            lift, drop = [], []
            following = start + 2
            while following < len(phases):
                after_reads, after_writes, after_stores = phases[following]
                if (not middle_reads or not middle_stores or not middle_writes & after_reads
                        or middle_writes & (before_reads | before_writes | middle_reads)
                        or middle_reads & after_writes
                        or any(not (0 < declared.get(ptr, 0) < enter and 0 < declared.get(value, 0) < enter)
                               for _, ptr, value in middle_stores)):
                    break
                lift.extend(i for i, _, _ in middle_stores)
                drop.append(fences[following])
                before_writes = before_writes | middle_writes
                middle_reads = middle_reads | after_reads
                middle_writes, middle_stores = after_writes, after_stores
                following += 1
            if len(drop) >= 2:
                move[enter] = lift
                delete.update(lift)
                delete.update(drop)
                fused += len(drop)
                # Windows can share the last retained fence, never an
                # interior phase. Rejected speculative folds change nothing.
                start = following
            else:
                start += 1
        fences.clear()
        phases.clear()
        reads.clear()
        writes.clear()
        stores.clear()

    for at, op, a in records:
        if op == BARRIER:
            if tuple(constants.get(i) for i in a) != (WG_SCOPE, WG_SCOPE, WG_ACQ_REL):
                finish_run()
                continue
            if fences:
                phases.append((set(reads), set(writes), list(stores)))
            fences.append(at)
            reads.clear()
            writes.clear()
            stores.clear()
        elif not fences:
            continue
        elif op in (LOAD, STORE):
            ptr = a[2] if op == LOAD else a[0]
            args = a[3:] if op == LOAD else a[2:]
            target = paths.get(ptr)
            if (not target or target[0] in escaped or wg_types.get(target[1]) not in sizes or
                    (args and not (len(args) == 2 and args[0] == 2 and args[1] <= sizes[wg_types[target[1]]]))):
                finish_run()
                continue
            root = target[0]
            if op == LOAD:
                reads.add(root)
            else:
                writes.add(root)
                stores.append((at, ptr, a[1]))
        elif op not in PURE and op not in (ACCESS, IN_BOUNDS):
            finish_run()
    finish_run()

    if not move:
        return data, 0
    out = list(words[:5])
    for at, _, a in records:
        if at in delete:
            continue
        for moved in move.get(at, ()):
            out.extend(words[moved:moved + (words[moved] >> 16)])
        out.extend(words[at:at + 1 + len(a)])
    return struct.pack(f"<{len(out)}I", *out), fused


def rewrite_file(path):
    data, folded = fold(path.read_bytes())
    if folded:
        path.write_bytes(data)
    return folded


if __name__ == "__main__":
    n = rewrite_file(Path(sys.argv[1]))
    print(f"spv_workgroup_phases: fused {n} independent phase pairs")
