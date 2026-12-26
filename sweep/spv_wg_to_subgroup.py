#!/usr/bin/env python3
"""Promote intra-subgroup Workgroup memory exchanges to SPIR-V subgroup shuffles.

When a non-escaping Workgroup array is written by each invocation at its own
subgroup-disjoint slot (SubgroupId * SubgroupSize + SubgroupLocalInvocationId,
or 2D tile[SubgroupId][SubgroupLocalInvocationId]), synchronized by a Workgroup
or Subgroup memory barrier, and read only at proven intra-subgroup peer lanes
within the same basic block, replace every load with OpGroupNonUniformShuffleXor
or OpGroupNonUniformShuffle directly from the stored SSA value.

When all accesses of the Workgroup variable are promoted, drop its dead stores,
access chains, dead index math, variable declaration, and any Workgroup-only
OpControlBarrier that no other memory write, atomic, call, or surviving
Workgroup variable can reach.

Requires existing GroupNonUniform and GroupNonUniformShuffle capabilities;
never adds capabilities. Opt in with M2V_DEFS=-DM2V_WG_TO_SUBGROUP.
"""

from collections import Counter, defaultdict
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, NotCoherent, instructions

FLAG = "-DM2V_WG_TO_SUBGROUP"

# Capabilities and decorations.
CAP_GROUP_NON_UNIFORM = 61
CAP_GROUP_NON_UNIFORM_SHUFFLE = 65
CAP_WG_EXPLICIT_LAYOUT = 4428

DEC_BUILTIN = 11
DEC_ALIASED = 20
DEC_ALIASED_POINTER = 5356
BUILTIN_SUBGROUP_SIZE = 36
BUILTIN_SUBGROUP_ID = 40
BUILTIN_SUBGROUP_LOCAL_ID = 41

# Storage classes, scopes, and memory semantics bits.
SC_INPUT = 1
SC_WORKGROUP = 4
SC_STORAGE_BUFFER = 12
SCOPE_WORKGROUP = 2
SCOPE_SUBGROUP = 3
SEM_ACQ_REL_MASK = 0x1E  # Acquire | Release | AcquireRelease | SequentiallyConsistent
SEM_WORKGROUP_MEMORY = 0x100
SEM_OTHER_MEMORY_MASK = 0x40 | 0x200 | 0x800 | 0x1000 | 0x2000 | 0x4000

# Opcodes that do NOT produce (result_type, result_id) at operands (0, 1).
NO_RESULT_OPS = {
    2, 3, 4, 5, 6, 7, 8, 10, 11, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 56, 62, 63, 64, 71, 72, 73, 74, 75,
    224, 225, 228, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
    317, 318, 330, 332, 4416, 5632, 5633,
}

# SPIR-V opcodes.
OP_NAME = 5
OP_ENTRY_POINT = 15
OP_CAPABILITY = 17
OP_TYPE_BOOL = 20
OP_TYPE_INT = 21
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_TYPE_ARRAY = 28
OP_TYPE_POINTER = 32
OP_CONSTANT = 43
OP_CONSTANT_NULL = 46
OP_FUNCTION = 54
OP_FUNCTION_PARAMETER = 55
OP_FUNCTION_END = 56
OP_FUNCTION_CALL = 57
OP_VARIABLE = 59
OP_LOAD = 61
OP_STORE = 62
OP_COPY_MEMORY = 63
OP_COPY_MEMORY_SIZED = 64
OP_ACCESS_CHAIN = 65
OP_IN_BOUNDS_ACCESS_CHAIN = 66
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_GROUP_DECORATE = 74
OP_GROUP_MEMBER_DECORATE = 75
OP_COPY_OBJECT = 83
OP_IADD = 128
OP_ISUB = 130
OP_IMUL = 132
OP_UMOD = 137
OP_SHR = 194
OP_BXOR = 198
OP_BAND = 199
OP_CONTROL_BARRIER = 224
OP_MEMORY_BARRIER = 225
OP_PHI = 245
OP_LABEL = 248
OP_BRANCH = 249
OP_BRANCH_CONDITIONAL = 250
OP_SWITCH = 251
OP_KILL = 252
OP_RETURN = 253
OP_RETURN_VALUE = 254
OP_UNREACHABLE = 255
OP_DECORATE_ID = 332
OP_SHUFFLE = 345
OP_SHUFFLE_XOR = 346
OP_TERMINATE_INVOCATION = 4416
OP_DECORATE_STRING = 5632
OP_MEMBER_DECORATE_STRING = 5633

TERMINATORS = {
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_SWITCH,
    OP_KILL, OP_RETURN, OP_RETURN_VALUE, OP_UNREACHABLE, OP_TERMINATE_INVOCATION,
}

# Pure arithmetic opcodes safe to prune when they become unused after removing
# promoted Workgroup access chains.
PRUNABLE_PURE = {
    OP_COPY_OBJECT, OP_IADD, OP_ISUB, OP_IMUL, OP_UMOD, OP_SHR, OP_BXOR, OP_BAND,
}

# Atomics and memory writes that inhibit barrier deletion when reachable.
ATOMIC_OPS = set(range(227, 243)) | {243, 244, 6086, 6087, 6088}
SIDE_EFFECT_OPS = {OP_STORE, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_FUNCTION_CALL, OP_MEMORY_BARRIER} | ATOMIC_OPS


def _pack(op, *operands):
    return (((1 + len(operands)) << 16) | op, *operands)


def _entry_point_interface_start(operands):
    """Return index in OpEntryPoint operands where interface variable IDs begin."""
    # Layout: [ExecutionModel, EntryPointId, NameStringWords..., InterfaceIds...]
    # Name is a NUL-terminated UTF-8 string packed into 32-bit little-endian words.
    i = 2
    while i < len(operands):
        w = operands[i]
        i += 1
        if (w & 0xFF) == 0 or (w & 0xFF00) == 0 or (w & 0xFF0000) == 0 or (w & 0xFF000000) == 0:
            return i
    return len(operands)


def _id_operands(op, a):
    """Conservative ID-carrying operand slice (avoids treating literals as IDs)."""
    if op == OP_NAME:
        return a[:1]
    if op == OP_ENTRY_POINT:
        start = _entry_point_interface_start(a)
        return (a[1],) + a[start:]
    if op in (OP_CAPABILITY, 14, 16, 20, 21, 22):
        return a[:1] if op in (16, 20, 21, 22) else ()
    if op == OP_TYPE_POINTER:
        return (a[0], a[2])
    if op == OP_CONSTANT:
        return a[:2]
    if op == OP_VARIABLE:
        return a[:2] + a[3:]
    if op == OP_DECORATE:
        return a[:1] if len(a) >= 2 and a[1] in (6, 7, 11, 20, 23, 24, 30, 31, 33, 34, 35, 44, 5356) else a[:1] + a[2:]
    if op == OP_MEMBER_DECORATE:
        return a[:1] if len(a) >= 3 and a[2] in (6, 7, 11, 20, 23, 24, 30, 31, 33, 34, 35, 44, 5356) else a[:1] + a[3:]
    if op == OP_LOAD:
        return a[:3]
    if op == OP_STORE:
        return a[:2]
    return a


def _cfg_preds(blocks, int_widths, val_types):
    """Build predecessor map for a function's basic blocks, or None if unsupported."""
    labels = {b["label"] for b in blocks}
    preds = {b["label"]: [] for b in blocks}
    for b in blocks:
        if not b["insts"]:
            return None
        op, a = b["insts"][-1]
        if op not in TERMINATORS:
            return None
        targets = []
        if op == OP_BRANCH:
            if len(a) != 1:
                return None
            targets = [a[0]]
        elif op == OP_BRANCH_CONDITIONAL:
            if len(a) < 3:
                return None
            targets = [a[1], a[2]]
        elif op == OP_SWITCH:
            if len(a) < 2 or (len(a) - 2) % 2 != 0:
                return None
            w = int_widths.get(val_types.get(a[0]))
            if w is None or w > 32:
                return None
            targets = [a[1]] + [a[k] for k in range(3, len(a), 2)]
        for t in targets:
            if t not in labels:
                return None
            if b["label"] not in preds[t]:
                preds[t].append(b["label"])
    return preds


def fold(data):
    """Return (SPIR-V bytes, count of promoted Workgroup loads, count of removed barriers)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0, 0
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    try:
        insts = [(op, tuple(a)) for _, op, a in instructions(words)]
    except NotCoherent:
        return data, 0, 0

    caps = {a[0] for op, a in insts if op == OP_CAPABILITY and a}
    if CAP_GROUP_NON_UNIFORM not in caps or CAP_GROUP_NON_UNIFORM_SHUFFLE not in caps:
        return data, 0, 0
    if CAP_WG_EXPLICIT_LAYOUT in caps:
        return data, 0, 0

    first_fn_idx = next((i for i, (op, _) in enumerate(insts) if op == OP_FUNCTION), None)
    if first_fn_idx is None:
        return data, 0, 0

    # Parse decorations and BuiltIns.
    decorated = set()
    builtins = {}  # var_id -> builtin_id
    for op, a in insts[:first_fn_idx]:
        if op == OP_DECORATE and len(a) >= 2:
            if a[1] in (DEC_ALIASED, DEC_ALIASED_POINTER):
                return data, 0, 0
            if a[1] == DEC_BUILTIN and len(a) == 3:
                builtins[a[0]] = a[2]
            else:
                decorated.add(a[0])
        elif op in (OP_MEMBER_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_MEMBER_DECORATE_STRING):
            if a:
                decorated.add(a[0])
        elif op in (OP_GROUP_DECORATE, OP_GROUP_MEMBER_DECORATE):
            decorated.update(a[1:])

    # Parse types, constants, and global variables.
    int_widths = {}
    uint32_types = set()
    scalar_types = set()
    vector_types = {}
    array_types = {}  # arr_ty -> (elem_ty, len_id)
    ptr_types = {}    # ptr_ty -> (storage_class, pointee_ty)
    u32_consts = {}   # id -> literal
    u32_const_by_val = {}  # (u32_ty, val) -> id
    input_vars = {}   # var_id -> pointee_ty
    wg_vars = {}      # var_id -> pointee_ty (only undecorated, uninitialized)
    all_wg_vars = set()
    storage_vars = set()
    prefix_val_types = {}

    for op, a in insts[:first_fn_idx]:
        if op == OP_TYPE_BOOL and len(a) == 1:
            scalar_types.add(a[0])
        elif op == OP_TYPE_INT and len(a) == 3:
            int_widths[a[0]] = a[1]
            scalar_types.add(a[0])
            if a[1] == 32 and a[2] == 0:
                uint32_types.add(a[0])
        elif op == OP_TYPE_FLOAT and len(a) == 2:
            scalar_types.add(a[0])
        elif op == OP_TYPE_VECTOR and len(a) == 3:
            if a[1] in scalar_types:
                vector_types[a[0]] = (a[1], a[2])
        elif op == OP_TYPE_ARRAY and len(a) == 3:
            array_types[a[0]] = (a[1], a[2])
        elif op == OP_TYPE_POINTER and len(a) == 3:
            ptr_types[a[0]] = (a[1], a[2])
        elif op == OP_CONSTANT and len(a) >= 2:
            prefix_val_types[a[1]] = a[0]
            if len(a) == 3 and a[0] in uint32_types:
                u32_consts[a[1]] = a[2]
                if a[1] not in decorated:
                    u32_const_by_val.setdefault((a[0], a[2]), a[1])
        elif op == OP_CONSTANT_NULL and len(a) == 2:
            prefix_val_types[a[1]] = a[0]
            if a[0] in uint32_types:
                u32_consts[a[1]] = 0
                if a[1] not in decorated:
                    u32_const_by_val.setdefault((a[0], 0), a[1])
        elif op in (44, 50, 51, 52) and len(a) >= 2:
            prefix_val_types[a[1]] = a[0]
        elif op == OP_VARIABLE and len(a) >= 3:
            sc = a[2]
            if sc == SC_WORKGROUP:
                all_wg_vars.add(a[1])
                if len(a) == 3 and a[1] not in decorated and a[0] in ptr_types:
                    _, pointee = ptr_types[a[0]]
                    wg_vars[a[1]] = pointee
            elif sc == SC_INPUT and a[0] in ptr_types:
                _, pointee = ptr_types[a[0]]
                input_vars[a[1]] = pointee
            elif sc == SC_STORAGE_BUFFER:
                storage_vars.add(a[1])

    if not uint32_types or not wg_vars:
        return data, 0, 0

    shuffle_types = scalar_types | set(vector_types.keys())
    sg_id_vars = {v for v in input_vars if builtins.get(v) == BUILTIN_SUBGROUP_ID}
    lane_vars = {v for v in input_vars if builtins.get(v) == BUILTIN_SUBGROUP_LOCAL_ID}
    sg_size_vars = {v for v in input_vars if builtins.get(v) == BUILTIN_SUBGROUP_SIZE}
    if not sg_id_vars or not lane_vars:
        return data, 0, 0

    # Determine eligible Workgroup array shapes: 1D array of shuffle_types or 2D array of shuffle_types.
    cand_shapes = {}  # var_id -> (dims, elem_ty)
    for var_id, pointee in wg_vars.items():
        if pointee not in array_types:
            continue
        inner, _ = array_types[pointee]
        if inner in shuffle_types:
            cand_shapes[var_id] = (1, inner)
        elif inner in array_types:
            elem, _ = array_types[inner]
            if elem in shuffle_types:
                cand_shapes[var_id] = (2, elem)

    if not cand_shapes:
        return data, 0, 0

    # Parse functions.
    prefix = insts[:first_fn_idx]
    functions = []
    idx = first_fn_idx
    while idx < len(insts):
        if insts[idx][0] != OP_FUNCTION:
            return data, 0, 0
        start = idx
        idx += 1
        while idx < len(insts) and insts[idx][0] != OP_FUNCTION_END:
            idx += 1
        if idx >= len(insts):
            return data, 0, 0
        functions.append((start, idx))
        idx += 1

    # Count module-wide references to candidate Workgroup variables (must appear
    # in at most one function body, and never escape through unsupported ops).
    cand_funcs = defaultdict(set)
    for fi, (start, end) in enumerate(functions):
        for op, a in insts[start:end + 1]:
            for w in _id_operands(op, a):
                if w in cand_shapes:
                    cand_funcs[w].add(fi)
    for v, fset in list(cand_funcs.items()):
        if len(fset) != 1:
            cand_shapes.pop(v, None)
    if not cand_shapes:
        return data, 0, 0

    # Also ensure candidate variables have no non-Name/EntryPoint/Variable uses in prefix.
    for op, a in prefix:
        if op in (OP_NAME, OP_ENTRY_POINT, OP_VARIABLE):
            continue
        for w in _id_operands(op, a):
            cand_shapes.pop(w, None)
    if not cand_shapes:
        return data, 0, 0

    next_id = words[3]
    u32_ty_default = next(iter(uint32_types))
    added_globals = []

    def get_scope_subgroup():
        nonlocal next_id
        key = (u32_ty_default, SCOPE_SUBGROUP)
        if key not in u32_const_by_val:
            cid = next_id
            next_id += 1
            u32_const_by_val[key] = cid
            added_globals.append((OP_CONSTANT, (u32_ty_default, cid, SCOPE_SUBGROUP)))
        return u32_const_by_val[key]

    promoted_vars_global = set()
    removed_ids_global = set()
    total_loads_promoted = 0
    total_barriers_removed = 0
    new_fn_segments = []

    for fi, (start, end) in enumerate(functions):
        fn_insts = insts[start:end + 1]
        fn_cands = {v for v in cand_shapes if cand_funcs.get(v) == {fi}}
        if not fn_cands:
            new_fn_segments.append(fn_insts)
            continue

        # Parse function header + basic blocks.
        header_end = 1
        val_types = dict(prefix_val_types)
        while header_end < len(fn_insts) - 1 and fn_insts[header_end][0] == OP_FUNCTION_PARAMETER:
            _, pa = fn_insts[header_end]
            val_types[pa[1]] = pa[0]
            header_end += 1
        if header_end >= len(fn_insts) - 1 or fn_insts[header_end][0] != OP_LABEL:
            new_fn_segments.append(fn_insts)
            continue

        blocks = []
        cur = None
        for i in range(header_end, len(fn_insts) - 1):
            op, a = fn_insts[i]
            if op == OP_LABEL:
                cur = {"label": a[0], "insts": []}
                blocks.append(cur)
            else:
                if cur is None:
                    blocks = []
                    break
                cur["insts"].append((op, a))
        if not blocks:
            new_fn_segments.append(fn_insts)
            continue

        # Collect SSA definitions and value types within the function.
        defs = {}  # id -> (op, a)
        for b in blocks:
            for op, a in b["insts"]:
                if op in (OP_LOAD, OP_COPY_OBJECT, OP_IADD, OP_ISUB, OP_IMUL, OP_UMOD,
                          OP_SHR, OP_BXOR, OP_BAND, OP_PHI, OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN):
                    if len(a) >= 2:
                        val_types[a[1]] = a[0]
                        defs[a[1]] = (op, a)
                elif op not in NO_RESULT_OPS and len(a) >= 2 and a[0] in shuffle_types:
                    val_types[a[1]] = a[0]

        # Classify subgroup built-in SSA values.
        sg_id_vals = set()
        lane_vals = set()
        sg_size_vals = set()
        for b in blocks:
            for op, a in b["insts"]:
                if op == OP_LOAD and len(a) == 3 and a[0] in uint32_types:
                    if a[2] in sg_id_vars:
                        sg_id_vals.add(a[1])
                    elif a[2] in lane_vars:
                        lane_vals.add(a[1])
                    elif a[2] in sg_size_vars:
                        sg_size_vals.add(a[1])
                elif op == OP_COPY_OBJECT and len(a) == 3:
                    if a[2] in sg_id_vals:
                        sg_id_vals.add(a[1])
                    if a[2] in lane_vals:
                        lane_vals.add(a[1])
                    if a[2] in sg_size_vals:
                        sg_size_vals.add(a[1])

        lane_mask_vals = set()  # SubgroupSize - 1
        sg_base_vals = set()    # SubgroupId * SubgroupSize
        for b in blocks:
            for op, a in b["insts"]:
                if op == OP_ISUB and len(a) == 4 and a[2] in sg_size_vals and u32_consts.get(a[3]) == 1:
                    lane_mask_vals.add(a[1])
                elif op == OP_IMUL and len(a) == 4:
                    if (a[2] in sg_id_vals and a[3] in sg_size_vals) or (a[3] in sg_id_vals and a[2] in sg_size_vals):
                        sg_base_vals.add(a[1])

        # Fixed-point computation of values provably in [0, SubgroupSize - 1].
        # This includes 0, SubgroupSize >> k (k >= 1), x & (SubgroupSize - 1),
        # x % SubgroupSize, and loop-halving Phis initialized from such values.
        in_subgroup_range = {cid for cid, val in u32_consts.items() if val == 0}
        changed = True
        while changed:
            changed = False
            for b in blocks:
                for op, a in b["insts"]:
                    if len(a) < 2 or a[1] in in_subgroup_range:
                        continue
                    if op == OP_COPY_OBJECT and len(a) == 3 and a[2] in in_subgroup_range:
                        in_subgroup_range.add(a[1])
                        changed = True
                    elif op == OP_SHR and len(a) == 4:
                        shift = u32_consts.get(a[3])
                        if shift is not None and 1 <= shift < 32:
                            if a[2] in sg_size_vals or a[2] in in_subgroup_range:
                                in_subgroup_range.add(a[1])
                                changed = True
                    elif op == OP_BAND and len(a) == 4:
                        if a[2] in lane_mask_vals or a[3] in lane_mask_vals or a[2] in in_subgroup_range or a[3] in in_subgroup_range:
                            in_subgroup_range.add(a[1])
                            changed = True
                    elif op == OP_UMOD and len(a) == 4 and a[3] in sg_size_vals:
                        in_subgroup_range.add(a[1])
                        changed = True
                    elif op == OP_PHI and len(a) >= 4 and len(a) % 2 == 0:
                        # A 2-entry halving loop Phi: one entry is already proven < SubgroupSize,
                        # and the back-edge is OpShiftRightLogical(phi, k >= 1).
                        inc = [a[k] for k in range(2, len(a), 2)]
                        if all(
                            v in in_subgroup_range or (
                                v in defs and defs[v][0] == OP_SHR and len(defs[v][1]) == 4
                                and defs[v][1][2] == a[1]
                                and u32_consts.get(defs[v][1][3], 0) >= 1
                            )
                            for v in inc
                        ) and any(v in in_subgroup_range for v in inc):
                            in_subgroup_range.add(a[1])
                            changed = True

        bounded_lanes = lane_vals | in_subgroup_range

        def classify_lane_expr(expr_id):
            """Classify a lane expression relative to SubgroupLocalInvocationId."""
            if expr_id in lane_vals:
                return ("self", None)
            if expr_id in defs:
                dop, da = defs[expr_id]
                if dop == OP_BXOR and len(da) == 4:
                    if da[2] in lane_vals and da[3] in in_subgroup_range:
                        return ("xor", da[3])
                    if da[3] in lane_vals and da[2] in in_subgroup_range:
                        return ("xor", da[2])
            if expr_id in bounded_lanes:
                return ("shuffle", expr_id)
            return None

        def classify_1d_index(idx_id):
            if idx_id not in defs:
                return None
            dop, da = defs[idx_id]
            if dop != OP_IADD or len(da) != 4:
                return None
            for base, off in ((da[2], da[3]), (da[3], da[2])):
                if base in sg_base_vals:
                    lane_cls = classify_lane_expr(off)
                    if lane_cls is not None:
                        return (("1d", base), lane_cls[0], lane_cls[1])
            return None

        # Step 1: Identify and validate every access chain and every use of fn_cands.
        # ptr_info[ptr_id] = (var_id, base_key, kind, arg)
        ptr_info = {}
        disqualified = set()
        for b in blocks:
            for op, a in b["insts"]:
                if op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and len(a) >= 4 and a[2] in fn_cands:
                    var_id = a[2]
                    dims, elem_ty = cand_shapes[var_id]
                    ptr_ty = a[0]
                    ptr_id = a[1]
                    if ptr_id in decorated or ptr_types.get(ptr_ty) != (SC_WORKGROUP, elem_ty):
                        disqualified.add(var_id)
                        continue
                    indices = a[3:]
                    if dims == 1 and len(indices) == 1:
                        cls = classify_1d_index(indices[0])
                        if cls is None:
                            disqualified.add(var_id)
                            continue
                        ptr_info[ptr_id] = (var_id, cls[0], cls[1], cls[2])
                    elif dims == 2 and len(indices) == 2 and indices[0] in sg_id_vals:
                        lane_cls = classify_lane_expr(indices[1])
                        if lane_cls is None:
                            disqualified.add(var_id)
                            continue
                        ptr_info[ptr_id] = (var_id, ("2d", indices[0]), lane_cls[0], lane_cls[1])
                    else:
                        disqualified.add(var_id)

        # Verify every single mention of a candidate var or its derived pointers is an allowed op.
        for b in blocks:
            for op, a in b["insts"]:
                if op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and len(a) >= 4 and a[1] in ptr_info:
                    continue
                if op == OP_STORE and len(a) >= 2 and a[0] in ptr_info:
                    var_id = ptr_info[a[0]][0]
                    # Reject Volatile or any non-zero memory operand mask, or storing pointer as value.
                    if (len(a) > 2 and a[2] != 0) or a[1] in ptr_info or a[1] in fn_cands:
                        disqualified.add(var_id)
                    continue
                if op == OP_LOAD and len(a) >= 3 and a[2] in ptr_info:
                    var_id = ptr_info[a[2]][0]
                    if (len(a) > 3 and a[3] != 0) or a[1] in decorated:
                        disqualified.add(var_id)
                    continue
                for w in _id_operands(op, a):
                    if w in fn_cands:
                        disqualified.add(w)
                    elif w in ptr_info:
                        disqualified.add(ptr_info[w][0])

        active_cands = fn_cands - disqualified
        if not active_cands:
            new_fn_segments.append(fn_insts)
            continue

        # Step 2: Simulate per-block exchange phases for each candidate variable.
        # plan_loads[(bi, ii)] = (var_id, kind, val_id, arg)
        # plan_stores[var_id] = [(bi, ii)]
        # var_barriers[var_id] = {(bi, ii), ...}
        plan_loads = {}
        plan_stores = defaultdict(list)
        var_barriers = defaultdict(set)
        var_cross_lane = defaultdict(int)
        var_load_count = defaultdict(int)

        for bi, b in enumerate(blocks):
            written = {}    # var_id -> (base_key, val_id)
            published = {}  # var_id -> (base_key, val_id)
            for ii, (op, a) in enumerate(b["insts"]):
                if op == OP_STORE and a[0] in ptr_info:
                    var_id, base_key, kind, _ = ptr_info[a[0]]
                    if var_id not in active_cands:
                        continue
                    val_id = a[1]
                    _, elem_ty = cand_shapes[var_id]
                    if (kind != "self" or var_id in written or var_id in published
                            or val_types.get(val_id) != elem_ty):
                        active_cands.discard(var_id)
                        written.pop(var_id, None)
                        published.pop(var_id, None)
                        continue
                    written[var_id] = (base_key, val_id)
                    plan_stores[var_id].append((bi, ii))
                elif op == OP_CONTROL_BARRIER and len(a) == 3:
                    ex = u32_consts.get(a[0])
                    mm = u32_consts.get(a[1])
                    sm = u32_consts.get(a[2])
                    valid_wg_bar = (
                        ex in (SCOPE_WORKGROUP, SCOPE_SUBGROUP)
                        and mm in (SCOPE_WORKGROUP, SCOPE_SUBGROUP)
                        and sm is not None
                        and (sm & SEM_WORKGROUP_MEMORY) != 0
                        and (sm & SEM_ACQ_REL_MASK) != 0
                    )
                    if valid_wg_bar:
                        for v in list(active_cands):
                            if v in written:
                                published[v] = written.pop(v)
                                var_barriers[v].add((bi, ii))
                            elif v in published:
                                published.pop(v)
                                var_barriers[v].add((bi, ii))
                    else:
                        written.clear()
                        published.clear()
                elif op == OP_LOAD and a[2] in ptr_info:
                    var_id, base_key, kind, arg = ptr_info[a[2]]
                    if var_id not in active_cands:
                        continue
                    pub = published.get(var_id)
                    if pub is None or pub[0] != base_key or a[0] != cand_shapes[var_id][1]:
                        active_cands.discard(var_id)
                        written.pop(var_id, None)
                        published.pop(var_id, None)
                        continue
                    plan_loads[(bi, ii)] = (var_id, kind, pub[1], arg)
                    var_load_count[var_id] += 1
                    if kind in ("xor", "shuffle"):
                        var_cross_lane[var_id] += 1

        # Require every promoted variable to have >= 1 store, >= 1 cross-lane shuffle load.
        promoted = {
            v for v in active_cands
            if plan_stores[v] and var_load_count[v] > 0 and var_cross_lane[v] > 0
        }
        if not promoted:
            new_fn_segments.append(fn_insts)
            continue

        # Step 3: Determine which OpControlBarriers are provably safe to delete.
        # Safe iff:
        #   1. Function accesses zero non-promoted Workgroup variables.
        #   2. Barrier is a publish/closing barrier for a promoted variable and
        #      has WorkgroupMemory only (no Uniform/CrossWorkgroup/Image/Output bits).
        #   3. No non-promoted memory write/atomic/call/memory-barrier can reach
        #      the barrier in the CFG.
        surviving_wg = all_wg_vars - promoted
        uses_surviving_wg = any(
            w in surviving_wg
            for b in blocks
            for op, a in b["insts"]
            for w in _id_operands(op, a)
        )

        # Also guard against in-place StorageBuffer WAR execution-barrier hazards:
        # if any StorageBuffer variable is BOTH read and written in this function,
        # keep execution barriers intact (still promoting Workgroup memory itself).
        sb_roots = {v: v for v in storage_vars}
        sb_loaded, sb_stored = set(), set()
        sb_changed = True
        while sb_changed:
            sb_changed = False
            for b in blocks:
                for op, a in b["insts"]:
                    if op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and len(a) >= 3 and a[2] in sb_roots and a[1] not in sb_roots:
                        sb_roots[a[1]] = sb_roots[a[2]]
                        sb_changed = True
                    elif op in (OP_COPY_OBJECT, 124) and len(a) == 3 and a[2] in sb_roots and a[1] not in sb_roots:
                        sb_roots[a[1]] = sb_roots[a[2]]
                        sb_changed = True
        for b in blocks:
            for op, a in b["insts"]:
                if op == OP_LOAD and len(a) >= 3 and a[2] in sb_roots:
                    sb_loaded.add(sb_roots[a[2]])
                elif op == OP_STORE and len(a) >= 2 and a[0] in sb_roots:
                    sb_stored.add(sb_roots[a[0]])
        has_rw_storage_buffer = bool(sb_loaded & sb_stored)

        promoted_ptrs = {p for p, info in ptr_info.items() if info[0] in promoted}
        candidate_barriers = set()
        for v in promoted:
            candidate_barriers.update(var_barriers[v])

        removable_barriers = set()
        if not uses_surviving_wg and not has_rw_storage_buffer and candidate_barriers:
            preds = _cfg_preds(blocks, int_widths, val_types)
            if preds is not None:
                lbl_to_bi = {b["label"]: bi for bi, b in enumerate(blocks)}

                def is_other_side_effect(op, a):
                    if op == OP_STORE and len(a) >= 2 and a[0] in promoted_ptrs:
                        return False
                    return op in SIDE_EFFECT_OPS

                block_has_effect = [
                    any(is_other_side_effect(op, a) for op, a in b["insts"])
                    for b in blocks
                ]

                for bi, ii in candidate_barriers:
                    op, a = blocks[bi]["insts"][ii]
                    sm = u32_consts.get(a[2], 0)
                    if (sm & SEM_OTHER_MEMORY_MASK) != 0:
                        continue
                    # Check earlier instructions in the same block.
                    if any(is_other_side_effect(o2, a2) for o2, a2 in blocks[bi]["insts"][:ii]):
                        continue
                    # Reverse-DFS over CFG predecessors: if any reachable predecessor
                    # block contains a non-promoted side effect, keep the barrier.
                    seen_p = set()
                    stack = list(preds[blocks[bi]["label"]])
                    clean = True
                    while stack:
                        plbl = stack.pop()
                        if plbl in seen_p:
                            continue
                        seen_p.add(plbl)
                        pbi = lbl_to_bi[plbl]
                        if block_has_effect[pbi]:
                            clean = False
                            break
                        stack.extend(preds[plbl])
                    if clean:
                        removable_barriers.add((bi, ii))

        # Step 4: Rewrite blocks (replace loads with shuffles, drop promoted stores/chains/barriers).
        scope_sg = get_scope_subgroup()
        new_blocks_insts = []
        removed_operands = set()

        for bi, b in enumerate(blocks):
            out_b = []
            for ii, (op, a) in enumerate(b["insts"]):
                if (bi, ii) in plan_loads and plan_loads[(bi, ii)][0] in promoted:
                    _, kind, val_id, arg = plan_loads[(bi, ii)]
                    res_ty, res_id = a[0], a[1]
                    removed_operands.add(a[2])
                    if kind == "xor":
                        out_b.append((OP_SHUFFLE_XOR, (res_ty, res_id, scope_sg, val_id, arg)))
                    elif kind == "shuffle":
                        out_b.append((OP_SHUFFLE, (res_ty, res_id, scope_sg, val_id, arg)))
                    else:
                        out_b.append((OP_COPY_OBJECT, (res_ty, res_id, val_id)))
                    total_loads_promoted += 1
                elif op == OP_STORE and len(a) >= 2 and a[0] in promoted_ptrs:
                    removed_operands.add(a[0])
                elif op in (OP_ACCESS_CHAIN, OP_IN_BOUNDS_ACCESS_CHAIN) and len(a) >= 4 and a[1] in promoted_ptrs:
                    removed_operands.update(a[3:])
                    removed_ids_global.add(a[1])
                elif (bi, ii) in removable_barriers:
                    total_barriers_removed += 1
                else:
                    out_b.append((op, a))
            new_blocks_insts.append(out_b)

        # Step 5: Fixed-point dead pure address-math cleanup (only values orphaned
        # by removed Workgroup access chains; never touches live or unrelated ops).
        if removed_operands:
            pruned = True
            while pruned:
                pruned = False
                uses = Counter(
                    w
                    for b_insts in new_blocks_insts
                    for op, a in b_insts
                    for w in _id_operands(op, a)
                )
                for b_insts in new_blocks_insts:
                    keep = []
                    for op, a in b_insts:
                        if (op in PRUNABLE_PURE and len(a) >= 3 and a[1] in removed_operands
                                and a[1] not in decorated and uses[a[1]] == 1):
                            removed_operands.update(a[2:])
                            removed_ids_global.add(a[1])
                            pruned = True
                        else:
                            keep.append((op, a))
                    b_insts[:] = keep

        rebuilt = list(fn_insts[:header_end])
        for b, b_insts in zip(blocks, new_blocks_insts):
            rebuilt.append((OP_LABEL, (b["label"],)))
            rebuilt.extend(b_insts)
        rebuilt.append(fn_insts[-1])
        new_fn_segments.append(rebuilt)
        promoted_vars_global.update(promoted)
        removed_ids_global.update(promoted)

    if not promoted_vars_global:
        return data, 0, 0

    # Rebuild prefix: remove promoted Workgroup OpVariables, OpNames of any
    # removed IDs, and promoted OpEntryPoint interface operands.
    cleaned_prefix = []
    for op, a in prefix:
        if op == OP_VARIABLE and len(a) >= 3 and a[1] in promoted_vars_global:
            continue
        if op == OP_NAME and a and a[0] in removed_ids_global:
            continue
        if op == OP_ENTRY_POINT:
            iface_start = _entry_point_interface_start(a)
            head = a[:iface_start]
            iface = tuple(w for w in a[iface_start:] if w not in promoted_vars_global)
            cleaned_prefix.append((op, head + iface))
        else:
            cleaned_prefix.append((op, a))

    global_insert = len(cleaned_prefix)
    for idx_g, (op, _) in enumerate(cleaned_prefix):
        if op in (OP_TYPE_BOOL, OP_TYPE_INT, OP_TYPE_FLOAT, OP_TYPE_VECTOR,
                  OP_TYPE_ARRAY, OP_TYPE_POINTER, OP_CONSTANT, OP_CONSTANT_NULL, OP_VARIABLE) or 19 <= op <= 39:
            global_insert = idx_g + 1

    out_words = list(words[:5])
    out_words[3] = next_id
    for op, a in cleaned_prefix[:global_insert]:
        out_words.extend(_pack(op, *a))
    for op, a in added_globals:
        out_words.extend(_pack(op, *a))
    for op, a in cleaned_prefix[global_insert:]:
        out_words.extend(_pack(op, *a))
    for seg in new_fn_segments:
        for op, a in seg:
            out_words.extend(_pack(op, *a))
    return struct.pack(f"<{len(out_words)}I", *out_words), total_loads_promoted, total_barriers_removed


def rewrite_file(path):
    """Rewrite a SPIR-V file in place; return (loads_promoted, barriers_removed)."""
    p = Path(path)
    data = p.read_bytes()
    optimized, loads, barriers = fold(data)
    if loads:
        p.write_bytes(optimized)
    return loads, barriers


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: spv_wg_to_subgroup.py MODULE.spv", file=sys.stderr)
        return 2
    rewrite_file(argv[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
