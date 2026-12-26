#!/usr/bin/env python3
"""Forward repeated Workgroup scalar loads across read-only fence phases.

Only analyze whole straight-line intervals between full Workgroup barriers.
Every invocation has finished the preceding phase before the next one can
read, and none can reach a later writer until the closing barrier. A store
in a phase invalidates the entire allocation, including other indices.
"""

import struct
import sys
from collections import Counter
from itertools import chain
from pathlib import Path

from spv_coherent import MAGIC, instructions

FLAG = "-DM2V_FORWARD_WORKGROUP_READS"
NAME, ENTRY, CAPABILITY, EXECUTION_MODE = 5, 15, 17, 16
TYPE_INT, TYPE_FLOAT, TYPE_POINTER = 21, 22, 32
CONSTANT, FUNCTION = 43, 54
VARIABLE, LOAD, STORE, ACCESS, IN_BOUNDS = 59, 61, 62, 65, 66
DECORATE, GROUP_DECORATE, BARRIER = 71, 74, 224
WG, WG_SCOPE, WG_ACQ_REL = 4, 2, 0x108
# An allocation created with explicit-layout aliasing is outside this proof.
WG_EXPLICIT_LAYOUT = 4428
SCALAR_OPS = {83, 109, 110, 111, 112, 113, 114, 115, 124, 126, 127,
              128, 129, 130, 131, 132, 133, 134, 135, 136, 137,
              164, 165, 166, 167, 168, 169, 170, 171, 172, 173,
              174, 175, 176, 177, 178, 179, 194, 195, 196, 197,
              198, 199, 200}
STRAIGHT = SCALAR_OPS | {LOAD, STORE, ACCESS, IN_BOUNDS, 8, 317}  # OpLine/OpNoLine


def _id_words(op, args):
    # Don't let a common literal like 16/32 look like a pointer reference.
    if op == CONSTANT:
        return args[:2]
    if op in (TYPE_INT, TYPE_FLOAT, EXECUTION_MODE):
        return args[:1]
    if op == DECORATE:
        # The decoration is a literal; only known trailing layout operands
        # are stripped. Leave unfamiliar trailing operands conservative.
        return args[:1] if args[1] in (6, 7, 11, 30, 31, 33, 34, 35, 44) else args[:1] + args[2:]
    if op == 72:  # OpMemberDecorate: member index and decoration are literals
        return args[:1] if args[2] in (6, 7, 11, 30, 31, 33, 34, 35, 44) else args[:1] + args[3:]
    return args


def fold(data):
    """Return (bytes, forwarded Workgroup loads, removed address chains)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0, 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    records = list(instructions(words))
    if not any(op == BARRIER for _, op, _ in records):
        return data, 0, 0
    uint32, decorated = set(), set()
    sizes, pointer_types, roots, constants = {}, {}, {}, {}
    for _, op, a in records:
        if op == FUNCTION:
            break
        if (op == CAPABILITY and a == (WG_EXPLICIT_LAYOUT,)) or (op == DECORATE and a[1] in (20, 5356)):
            return data, 0, 0
        if op in (TYPE_INT, TYPE_FLOAT):
            sizes[a[0]] = a[1] // 8
            if op == TYPE_INT and a[1:] == (32, 0):
                uint32.add(a[0])
        elif op == TYPE_POINTER and a[1] == WG:
            pointer_types[a[0]] = a[2]
        elif op == VARIABLE and a[2] == WG:
            roots[a[1]] = a[0]
        elif op == CONSTANT and len(a) == 3 and a[0] in uint32:
            constants[a[1]] = a[2]
        elif op in (DECORATE, 332, 5632):
            decorated.add(a[0])
        elif op == GROUP_DECORATE:
            decorated.update(a[1:])
    if not roots:
        return data, 0, 0

    addresses = {root: (root, ty, ()) for root, ty in roots.items()}
    chains = {}
    for at, op, a in records:
        if (op in (ACCESS, IN_BOUNDS) and a[2] in roots and
                pointer_types.get(a[0]) in sizes and a[1] not in decorated):
            ty, ptr, root, *idx = a
            addresses[ptr] = (root, ty, tuple(idx))
            chains[ptr] = at

    cache = {}
    phase_loads, writes = [], set()
    forwards = {}
    active = False
    for at, op, a in records:
        if op == BARRIER:
            full = tuple(constants.get(i) for i in a) == (WG_SCOPE, WG_SCOPE, WG_ACQ_REL)
            if active and full:
                cache = {key: val for key, val in cache.items() if key[0] not in writes}
                seeds = {}
                for load_at, dst, ptr, key in phase_loads:
                    if key[0] in writes:
                        continue
                    if key in cache:
                        forwards[dst] = (load_at, ptr, cache[key])
                    else:
                        seeds.setdefault(key, dst)
                cache.update(seeds)
            else:
                cache.clear()
            phase_loads.clear()
            writes.clear()
            active = full
        elif op not in STRAIGHT:
            cache.clear()
            phase_loads.clear()
            writes.clear()
            active = False
        elif active and op == STORE and a[0] in addresses:
            writes.add(addresses[a[0]][0])
        elif active and op == LOAD and a[2] in addresses:
            ty, dst, ptr, *memory = a
            key = addresses[ptr]
            if (dst not in decorated and ty in sizes and
                    (not memory or (len(memory) == 2 and memory[0] == 2 and memory[1] <= sizes[ty]))):
                phase_loads.append((at, dst, ptr, (*key, ty)))

    if not forwards:
        return data, 0, 0

    # Prove only the proposed forwards. An unknown use of any pointer
    # disqualifies its whole allocation, not just the pointer that escaped.
    mentions = Counter(chain.from_iterable(_id_words(op, a) for _, op, a in records))
    allowed = Counter(roots.keys())
    for ptr in chains:
        allowed[ptr] += 1
        allowed[addresses[ptr][0]] += 1
    uses = {dst: [] for dst in forwards}
    for at, op, a in records:
        if op in (NAME, ENTRY):
            allowed.update(v for v in a if v in addresses)
        elif op == LOAD:
            if a[2] in addresses:
                allowed[a[2]] += 1
        elif op == STORE:
            if a[0] in addresses:
                allowed[a[0]] += 1
            if a[1] in uses:
                uses[a[1]].append((at, 1))
        elif op in SCALAR_OPS:
            for i, v in enumerate(a[2:], 2):
                if v in uses:
                    uses[v].append((at, i))
    bad = {root for ptr, (root, _, _) in addresses.items() if allowed[ptr] != mentions[ptr]}
    bad.update(roots.keys() & decorated)

    replacements, remove = {}, []
    removed_ptr_uses = Counter()
    for dst, (load_at, ptr, value) in forwards.items():
        sites = uses[dst]
        if addresses[ptr][0] in bad or not sites or mentions[dst] != 1 + len(sites):
            continue
        remove.append(load_at)
        removed_ptr_uses[ptr] += 1
        for use_at, index in sites:
            replacements[use_at + 1 + index] = value
    if not remove:
        return data, 0, 0
    loads = len(remove)
    for ptr, uses_removed in removed_ptr_uses.items():
        if ptr in chains and mentions[ptr] == 1 + uses_removed:
            remove.append(chains[ptr])
    patched = bytearray(data)
    for word, value in replacements.items():
        struct.pack_into("<I", patched, word * 4, value)
    view = memoryview(patched)
    start = 0
    chunks = []
    for at in sorted(remove):
        chunks.append(view[start:at * 4])
        start = (at + (words[at] >> 16)) * 4
    chunks.append(view[start:])
    return b"".join(chunks), loads, len(remove) - loads


def rewrite_file(path):
    data, loads, chains = fold(path.read_bytes())
    if loads:
        path.write_bytes(data)
    return loads, chains


if __name__ == "__main__":
    loads, chains = rewrite_file(Path(sys.argv[1]))
    print(f"spv_workgroup_reads: forwarded {loads} loads; removed {chains} address chains")
