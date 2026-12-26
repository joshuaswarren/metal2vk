#!/usr/bin/env python3
"""Batch unused relaxed uint adds to an unaliased Workgroup scalar.

The adds run in one straight-line phase between two uniform Workgroup
AcquireRelease barriers. With no reads or incompatible accesses in that
phase, only their modular sum is observable. Never edit the barriers.
"""

from collections import Counter, defaultdict
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, instructions

FLAG = "-DM2V_BATCH_WORKGROUP_ATOMICS"
NAME, ENTRY_POINT, TYPE_INT, TYPE_POINTER = 5, 15, 21, 32
CONSTANT, CONSTANT_NULL, FUNCTION, VARIABLE = 43, 46, 54, 59
LOAD, STORE, IADD, BARRIER = 61, 62, 128, 224
ATOMIC_LOAD, ATOMIC_STORE, ATOMIC_ADD = 227, 228, 234
WORKGROUP_STORAGE, WORKGROUP_SCOPE = 4, 2
WORKGROUP_ACQ_REL = 0x108
# Unknown instructions, function calls, terminators and labels end a phase.
# Known unrelated accesses cannot alias a non-escaping Workgroup scalar.
STRAIGHT = {LOAD, STORE, ATOMIC_LOAD, ATOMIC_STORE, ATOMIC_ADD,
            65, 66, 77, 81, 83, 113, 114, 124, 128, 130, 132, 134, 137,
            164, 165, 166, 167, 168, 169, 170, 171, 172, 174, 176, 178,
            194, 195, 196, 197, 198, 199, 200}
ACCESS_POINTER = {LOAD: 2, STORE: 0, ATOMIC_LOAD: 2, ATOMIC_STORE: 0, ATOMIC_ADD: 2}
MASK32 = 0xFFFFFFFF


def _inst(op, *args):
    return [((len(args) + 1) << 16) | op, *args]


def fold(data):
    """Return (SPIR-V bytes, number of removed atomic adds)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    records = list(instructions(words))
    if not any(op == ATOMIC_ADD for _, op, _ in records):
        return data, 0
    uint32 = {a[0] for _, op, a in records if op == TYPE_INT and a[1:] == (32, 0)}
    pointers = {a[0]: a[2] for _, op, a in records
                if op == TYPE_POINTER and a[1] == WORKGROUP_STORAGE and a[2] in uint32}
    targets = {a[1]: pointers[a[0]] for _, op, a in records
               if op == VARIABLE and a[2] == WORKGROUP_STORAGE and a[0] in pointers}
    if not targets:
        return data, 0
    literals = {a[1]: (a[0], a[2] if op == CONSTANT else 0) for _, op, a in records
                if op in (CONSTANT, CONSTANT_NULL) and len(a) == (3 if op == CONSTANT else 2)
                and a[0] in uint32}
    values = {i: v for i, (_, v) in literals.items()}
    ids = {pair: i for i, pair in literals.items()}
    mentions = Counter(v for _, op, a in records for v in (a[:2] if op == CONSTANT else a))
    allowed = Counter({var: 1 for var in targets})  # its own OpVariable definition
    for _, op, a in records:
        if op in (NAME, ENTRY_POINT):
            allowed.update(v for v in a if v in targets)  # metadata, not an address use
        elif op in ACCESS_POINTER and a[ACCESS_POINTER[op]] in targets:
            allowed[a[ACCESS_POINTER[op]]] += 1
    # Any other use (copy, passed argument, decoration, or alias) conservatively
    # excludes the whole variable. Literal-ID collisions can only miss a fold.
    targets = {var: ty for var, ty in targets.items() if mentions[var] == allowed[var]}
    replace, added = {}, []
    bound = words[3]
    removed = 0
    active = False
    groups, observed = defaultdict(list), set()
    for at, op, a in records:
        if op == BARRIER:
            valid = tuple(values.get(i) for i in a) == (WORKGROUP_SCOPE, WORKGROUP_SCOPE, WORKGROUP_ACQ_REL)
            if active and valid:
                for ptr, site in groups.items():
                    if ptr in observed or len(site) < 2:
                        continue
                    pos, (ty, result, _, scope, semantics, _) = site[-1]
                    parts = [args[5] for _, args in site]
                    dynamic = [i for i in parts if i not in values]
                    fixed = sum(values[i] for i in parts if i in values) & MASK32
                    if fixed or not dynamic:
                        key = (ty, fixed)
                        if key not in ids:
                            ids[key] = bound
                            added.extend(_inst(CONSTANT, ty, bound, fixed))
                            bound += 1
                        dynamic.append(ids[key])
                    total, *rest = dynamic
                    tail = []
                    for value in rest:
                        tail.extend(_inst(IADD, ty, bound, total, value))
                        total = bound
                        bound += 1
                    tail.extend(_inst(ATOMIC_ADD, ty, result, ptr, scope, semantics, total))
                    for old, _ in site[:-1]:
                        replace[old] = []
                    replace[pos] = tail
                    removed += len(site) - 1
            groups.clear()
            observed.clear()
            active = valid
        elif op not in STRAIGHT:
            active = False
            groups.clear()
            observed.clear()
        elif active and op in ACCESS_POINTER:
            ptr = a[ACCESS_POINTER[op]]
            if ptr not in targets:
                continue
            if (op == ATOMIC_ADD and a[0] == targets[ptr] and mentions[a[1]] == 1
                    and values.get(a[3]) == WORKGROUP_SCOPE and values.get(a[4]) == 0):
                groups[ptr].append((at, a))
            else:
                observed.add(ptr)

    if not removed:
        return data, 0
    out = [*words[:3], bound, words[4]]
    for at, op, a in records:
        if op == FUNCTION and added:
            out.extend(added)
            added.clear()
        out.extend(replace.get(at, words[at:at + len(a) + 1]))
    return struct.pack(f"<{len(out)}I", *out), removed


def rewrite_file(path):
    data, removed = fold(path.read_bytes())
    if removed:
        path.write_bytes(data)
    return removed


if __name__ == "__main__":
    removed = rewrite_file(Path(sys.argv[1]))
    print(f"spv_workgroup_atomics: {removed} redundant atomic adds removed")
