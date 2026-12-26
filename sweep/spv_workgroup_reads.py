#!/usr/bin/env python3
"""Forward repeated Workgroup scalar loads across read-only fence phases.

Only analyze whole straight-line intervals between full Workgroup barriers.
Every invocation has finished the preceding phase before the next one can
read, and none can reach a later writer until the closing barrier. A store
in a phase invalidates the entire allocation, including other indices.
"""

from collections import Counter, defaultdict
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, instructions

FLAG = "-DM2V_FORWARD_WORKGROUP_READS"
NAME, ENTRY, CAPABILITY, EXECUTION_MODE = 5, 15, 17, 16
TYPE_INT, TYPE_FLOAT, TYPE_POINTER = 21, 22, 32
CONSTANT, CONSTANT_NULL = 43, 46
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


def _scalar_use_indices(op, args):
    if op in SCALAR_OPS:
        return range(2, len(args))
    if op == STORE:
        return (1,)
    return ()


def fold(data):
    """Return (bytes, forwarded Workgroup loads, removed address chains)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0, 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    records = list(instructions(words))
    if not any(op == BARRIER for _, op, _ in records):
        return data, 0, 0
    if any((op == CAPABILITY and a == (WG_EXPLICIT_LAYOUT,)) or
           (op == DECORATE and a[1] in (20, 5356)) for _, op, a in records):
        return data, 0, 0
    uint32 = {a[0] for _, op, a in records if op == TYPE_INT and a[1:] == (32, 0)}
    sizes = {a[0]: a[1] // 8 for _, op, a in records if op in (TYPE_INT, TYPE_FLOAT)}
    pointer_types = {a[0]: a[2] for _, op, a in records if op == TYPE_POINTER and a[1] == WG}
    roots = {a[1]: a[0] for _, op, a in records if op == VARIABLE and a[2] == WG}
    if not roots:
        return data, 0, 0
    constants = {a[1]: a[2] for _, op, a in records if op == CONSTANT and len(a) == 3 and a[0] in uint32}
    decorated = {v for _, op, a in records
                 for v in (a[:1] if op in (DECORATE, 332, 5632) else a[1:] if op == GROUP_DECORATE else ())}

    # Only direct scalar pointers to each allocation qualify. A use of either
    # the root or a derived pointer outside the known accesses disqualifies
    # the entire allocation, not merely the pointer that escaped.
    addresses = {root: (root, ty, ()) for root, ty in roots.items()}
    chain_offsets = {}
    allowed = Counter({v: 1 for v in roots})
    for at, op, a in records:
        if (op in (ACCESS, IN_BOUNDS) and a[2] in roots and
                pointer_types.get(a[0]) in sizes and a[1] not in decorated):
            ty, ptr, root, *idx = a
            addresses[ptr] = (root, ty, tuple(idx))
            chain_offsets[ptr] = at
            allowed[root] += 1
            allowed[ptr] += 1
    mentions = Counter(v for _, op, a in records for v in _id_words(op, a))
    uses = defaultdict(list)
    for at, op, a in records:
        if op in (NAME, ENTRY):
            allowed.update(v for v in a if v in addresses)
        elif op == LOAD and a[2] in addresses:
            allowed[a[2]] += 1
        elif op == STORE and a[0] in addresses:
            allowed[a[0]] += 1
        for i in _scalar_use_indices(op, a):
            uses[a[i]].append((at, i))
    bad = {root for ptr, (root, _, _) in addresses.items() if allowed[ptr] != mentions[ptr]}
    bad.update(roots.keys() & decorated)
    if len(bad) == len(roots):
        return data, 0, 0

    cache = {}
    phase_loads, writes = [], set()
    replacements, remove = {}, set()
    removed_ptr_uses = Counter()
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
                    if key in cache and uses[dst] and mentions[dst] == 1 + len(uses[dst]):
                        remove.add(load_at)
                        removed_ptr_uses[ptr] += 1
                        for use_at, index in uses[dst]:
                            replacements.setdefault(use_at, {})[index] = cache[key]
                    else:
                        # Only recycle loads across a fence, not within this
                        # phase. A saved ID always names an actual load.
                        seeds.setdefault(key, dst)
                cache.update({key: val for key, val in seeds.items() if key not in cache})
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
            if (key[0] not in bad and dst not in decorated and ty in sizes and
                    (not memory or (len(memory) == 2 and memory[0] == 2 and memory[1] <= sizes[ty]))):
                phase_loads.append((at, dst, ptr, (*key, ty)))

    if not remove:
        return data, 0, 0
    loads = len(remove)
    for ptr, uses_removed in removed_ptr_uses.items():
        if ptr in chain_offsets and mentions[ptr] == 1 + uses_removed:
            remove.add(chain_offsets[ptr])
    out = list(words[:5])
    for at, op, a in records:
        if at in remove:
            continue
        if at in replacements:
            args = [replacements[at].get(i, v) for i, v in enumerate(a)]
            out.extend([words[at], *args])
        else:
            out.extend(words[at:at + 1 + len(a)])
    return struct.pack(f"<{len(out)}I", *out), loads, len(remove) - loads


def rewrite_file(path):
    data, loads, chains = fold(path.read_bytes())
    if loads:
        path.write_bytes(data)
    return loads, chains


if __name__ == "__main__":
    loads, chains = rewrite_file(Path(sys.argv[1]))
    print(f"spv_workgroup_reads: forwarded {loads} loads; removed {chains} address chains")
