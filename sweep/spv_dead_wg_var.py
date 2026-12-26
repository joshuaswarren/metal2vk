#!/usr/bin/env python3
"""Remove Workgroup variables that are written and never read.

A store to a shared variable is real memory traffic every invocation;
a backend cannot always prove no other lane reads it, so dead
accumulators emitted by templates survive into the pipeline. When every
access derived from a module-scope Workgroup variable is a write — and
nothing else names it — the variable, its stores and its now-unused
types and constants are removed together. Reads, atomics, calls,
escaping pointers and unknown uses keep the variable alive.
"""

from collections import Counter
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, instructions

FLAG = "-DM2V_DEAD_WG_VAR"
NAME, MEMBER_NAME, ENTRY_POINT = 5, 6, 15
DECORATE, MEMBER_DECORATE = 71, 72
DECORATION_GROUP, GROUP_DECORATE, GROUP_MEMBER_DECORATE = 73, 74, 75
DECORATE_STRING, MEMBER_DECORATE_STRING = 5632, 5633
VARIABLE, LOAD, STORE = 59, 61, 62
COPY_MEMORY, COPY_MEMORY_SIZED = 63, 64
LIFETIME_START, LIFETIME_STOP = 256, 257
# result ids of these feed pointers the variable gives them
DERIVE = {65, 66, 67, 70, 79, 121, 122, 124}  # *AccessChain, CopyObject,
# PtrCastToGeneric, GenericCastToPtr, Bitcast
WORKGROUP_STORAGE = 4
# a definition is dead once its own record is its only mention. The
# result id is operand 0 for types, operand 1 for constants and spec
# constants
TYPE_RESULT = set(range(19, 34))
CONST_RESULT = set(range(41, 47)) | set(range(48, 53))
DEF_RESULT = TYPE_RESULT | CONST_RESULT
# annotations keyed by their target operand; dropped with it
ANNOTATION = {NAME, MEMBER_NAME, DECORATE, MEMBER_DECORATE,
              DECORATE_STRING, MEMBER_DECORATE_STRING}
# every operand of one of these is an id; literals (decoration enums,
# storage classes, mode/branch parameters, string words, type fields)
# live in this set instead, where an operand is never mistaken for a use
NO_ID_OPS = ({1, 2, 3, 4, 7, 8, 10, 11, 14, 15, 16, 17,
              54, 55, 59, 246, 247, 248, 249, 250, 251, 252, 253, 255,
              330, 331} | DEF_RESULT | ANNOTATION)


def _entry_interface(args):
    """Interface ids of an OpEntryPoint: operands after the packed name."""
    i = 2
    while i < len(args):
        word = args[i]
        i += 1
        if word >> 24 == 0:  # the name's last word ends in a NUL byte
            break
    return args[i:]


def prune(data):
    """Return (module bytes, removed variables, removed stores)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0, 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    records = list(instructions(words))
    candidates = {a[1] for _, op, a in records
                  if op == VARIABLE and len(a) >= 3
                  and a[2] == WORKGROUP_STORAGE}
    if not candidates:
        return data, 0, 0

    root = {var: var for var in candidates}
    live = set()       # candidate ids with a use that is not a write
    writes = {}        # instruction offset -> variable being written
    derived_def = {}   # result id -> instruction offset (derivation record)

    for offset, op, a in records:
        if op in NO_ID_OPS:
            continue
        if op in DERIVE and len(a) >= 3 and a[2] in root:
            var = root[a[2]]
            derived_def[a[1]] = offset
            root[a[1]] = var
            continue
        if op == STORE and len(a) >= 2 and (a[0] in root or a[1] in root):
            if a[0] in root:
                writes[offset] = root[a[0]]
            if a[1] in root:
                live.add(root[a[1]])          # a stored pointer escapes
            continue
        if op in (COPY_MEMORY, COPY_MEMORY_SIZED) and len(a) >= 2:
            if a[0] in root:
                writes[offset] = root[a[0]]
            if a[1] in root:
                live.add(root[a[1]])
            continue
        if op in (LIFETIME_START, LIFETIME_STOP) and a[0] in root:
            writes[offset] = root[a[0]]       # a dead scope marker
            continue
        live.update(root[v] for v in a if v in root)

    dead = candidates - live
    if not dead:
        return data, 0, 0
    dead_ids = {i for i, var in root.items() if var in dead}
    drop = set()
    for offset, op, a in records:
        if op == VARIABLE and a[1] in dead:
            drop.add(offset)
        elif offset in derived_def.values() and a[1] in dead_ids:
            drop.add(offset)
        elif offset in writes and writes[offset] in dead:
            drop.add(offset)
        elif op in ANNOTATION and a[0] in dead_ids:
            drop.add(offset)

    # prune type/constant definitions the removal orphaned
    kept = [(at, op, a) for at, op, a in records if at not in drop]
    removed_defs = set(dead_ids)
    for _ in range(16):
        # annotations mention only their target; the rest are literals
        mentions = Counter(v for _, op, a in kept
                           for v in (a[:1] if op in ANNOTATION else a))
        more = set()
        for at, op, a in kept:
            if op not in DEF_RESULT or len(a) < 2:
                continue
            rid = a[0] if op in TYPE_RESULT else a[1]
            if mentions[rid] == 1 and rid not in removed_defs:
                more.add(rid)
                drop.add(at)
        if not more:
            break
        removed_defs |= more
        for at, op, a in kept:
            if op in ANNOTATION and a[0] in more:
                drop.add(at)
        kept = [(at, op, a) for at, op, a in kept
                if at not in drop]

    ops_at = {o: op for o, op, _ in records}
    n_stores = sum(ops_at[at] in (STORE, COPY_MEMORY, COPY_MEMORY_SIZED)
                   for at in drop)
    out = [*words[:3], words[3], words[4]]
    for offset, op, a in records:
        if offset in drop:
            continue
        if op == ENTRY_POINT and any(v in removed_defs for v in
                                     _entry_interface(a)):
            keep = _entry_interface(a)
            trimmed = list(a[:len(a) - len(keep)]) + [v for v in keep
                                                     if v not in removed_defs]
            out.extend([((len(trimmed) + 1) << 16) | op, *trimmed])
            continue
        if op in ANNOTATION and a[0] in removed_defs:
            continue
        out.extend(words[offset:offset + len(a) + 1])
    return struct.pack(f"<{len(out)}I", *out), len(dead), n_stores


def rewrite_file(path):
    data, variables, stores = prune(path.read_bytes())
    if variables:
        path.write_bytes(data)
    return {"variables": variables, "stores": stores}


if __name__ == "__main__":
    found = rewrite_file(Path(sys.argv[1]))
    print(f"spv_dead_wg_var: {found['variables']} dead variables, "
          f"{found['stores']} stores removed")
