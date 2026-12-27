#!/usr/bin/env python3
"""Pad fully indexed, flat 32x32 Workgroup tiles to a 33-word row pitch."""

from collections import Counter, defaultdict
from pathlib import Path
import struct
import sys

from spv_coherent import instructions, literal_string

NAME, EXTENSION, ENTRY_POINT = 5, 10, 15
TYPE_INT, TYPE_FLOAT, TYPE_ARRAY, TYPE_POINTER, CONSTANT = 21, 22, 28, 32, 43
VARIABLE, LOAD, STORE, ACCESS_CHAIN, IN_BOUNDS_CHAIN = 59, 61, 62, 65, 66
IADD, IMUL, SHIFT_LEFT, AND = 128, 132, 196, 199
WORKGROUP = 4


def flat_index(index, defs, constants):
    """Match row*32 + col, including the equivalent shift; both coordinates must fit."""
    op, args = defs.get(index, (None, ()))
    if op != IADD or defs.get(args[0], (None, ()))[1][1:] not in ((32, 0), (32, 1)):
        return None
    for scaled, col in (args[2:], args[2:][::-1]):
        row = row_index(scaled, defs, constants)
        if row is not None and bounded(row, defs, constants) and bounded(col, defs, constants):
            return row, col, index, scaled
    return None


def row_index(index, defs, constants):
    op, args = defs.get(index, (None, ()))
    if op == SHIFT_LEFT and constants.get(args[3]) == 5:
        return args[2]
    if op == IMUL:
        for constant, row in (args[2:], args[2:][::-1]):
            if constants.get(constant) == 32:
                return row
    return None


def bounded(i, defs, constants):
    op, args = defs.get(i, (None, ()))
    return constants.get(i, 32) < 32 or (op == AND and 31 in (constants.get(x) for x in args[2:]))


def tile_shape(ptr, defs, constants):
    op, args = defs.get(ptr, (None, ()))
    if op != TYPE_POINTER or args[1] != WORKGROUP:
        return None
    op, array = defs.get(args[2], (None, ()))
    if op != TYPE_ARRAY or constants.get(array[2]) != 1024:
        return None
    op, scalar = defs.get(array[1], (None, ()))
    if op in (TYPE_INT, TYPE_FLOAT) and scalar[1] == 32:
        return array[1], defs[array[2]][1][0]
    return None


def is_scalar_access(ptr, op, args):
    return (op == LOAD and len(args) == 3 and args[2] == ptr
            or op == STORE and len(args) == 2 and args[0] == ptr)


def tile_edits(var, uses, defs, constants, insts):
    edits = {}
    for offset in uses[var]:
        op, args = insts[offset]
        if op in (ENTRY_POINT, NAME) or (op == VARIABLE and args[1] == var):
            continue
        if op not in (ACCESS_CHAIN, IN_BOUNDS_CHAIN) or len(args) != 4 or args[2] != var:
            return {}
        coords = flat_index(args[3], defs, constants)
        # No pointer arithmetic through an element address or stronger alignment promises.
        ptr = args[1]
        allowed = (is_scalar_access(ptr, *insts[use]) for use in uses[ptr] - {offset})
        if coords is None or not all(allowed):
            return {}
        edits[offset] = coords
    return edits


def emit(op, *args):
    return ((len(args) + 1) << 16 | op, *args)


def new_tile(shape, bound):
    element, size_type = shape
    rows, pitch, row, tile, ptr = range(bound, bound + 5)
    return ptr, (*emit(CONSTANT, size_type, rows, 32), *emit(CONSTANT, size_type, pitch, 33),
                 *emit(TYPE_ARRAY, row, element, pitch), *emit(TYPE_ARRAY, tile, row, rows),
                 *emit(TYPE_POINTER, ptr, WORKGROUP, tile))


def definitions(insts):
    types = {TYPE_INT, TYPE_FLOAT, TYPE_ARRAY, TYPE_POINTER}
    values = {IADD, IMUL, SHIFT_LEFT, AND, CONSTANT}
    defs = {a[0] if op in types else a[1]: (op, a) for op, a in insts.values()
            if op in types | values}
    constants = {i: a[2] for i, (op, a) in defs.items() if op == CONSTANT and len(a) == 3
                 and defs.get(a[0], (None,))[0] == TYPE_INT}
    return defs, constants


def pad(data):
    words = struct.unpack(f"<{len(data) // 4}I", data)
    insts = {off: (op, args) for off, op, args in instructions(words)}
    if any(op == EXTENSION and literal_string(args) == "SPV_KHR_workgroup_memory_explicit_layout"
           for op, args in insts.values()):
        return data, 0
    defs, constants = definitions(insts)
    variables = {a[1]: (off, tile_shape(a[0], defs, constants)) for off, (op, a) in insts.items()
                 if op == VARIABLE and len(a) == 3 and a[2] == WORKGROUP}
    return rewrite(data, words, insts, defs, constants, variables)


def references(insts):
    uses = defaultdict(set)
    counts = Counter()
    for off, (_, args) in insts.items():
        counts.update(args)
        for operand in args:
            uses[operand].add(off)
    return uses, counts


def rewrite(data, words, insts, defs, constants, variables):
    uses, counts = references(insts)
    changes, dead, layouts = {}, set(), {}
    padded, bound = 0, words[3]
    for var, (off, shape) in variables.items():
        if shape is None or not (edits := tile_edits(var, uses, defs, constants, insts)):
            continue
        prefix = ()
        if shape not in layouts:
            layouts[shape], prefix = new_tile(shape, bound)
            bound += 5
        changes[off] = (*prefix, *emit(VARIABLE, layouts[shape], var, WORKGROUP))
        padded += 1
        for chain, (row, col, index, scaled) in edits.items():
            op, args = insts[chain]
            changes[chain] = emit(op, *args[:3], row, col)
            counts[index] -= 1
            dead.update((index, scaled))
    if not padded:
        return data, 0
    remove_dead(insts, counts, dead, changes)
    out = [*words[:3], bound, words[4]]
    for off, (op, args) in insts.items():
        out.extend(changes[off] if off in changes else emit(op, *args))
    return struct.pack(f"<{len(out)}I", *out), padded


def remove_dead(insts, counts, dead, changes):
    for off, (op, args) in reversed(insts.items()):
        if op in (IADD, IMUL, SHIFT_LEFT) and args[1] in dead and counts[args[1]] == 1:
            counts.subtract(args[2:])
            changes[off] = ()


def rewrite_file(path):
    after, count = pad(path.read_bytes())
    if count:
        path.write_bytes(after)
    return count


if __name__ == "__main__":
    rewrite_file(Path(sys.argv[1]))
