#!/usr/bin/env python3
"""Coalesce relaxed unused-result integer atomics to subgroup-uniform pointers.

When every active invocation in a subgroup applies an associative, commutative
relaxed integer atomic (Add, Min, Max, And, Or, Xor) to the same proven
subgroup-uniform Workgroup or StorageBuffer address and discards the returned
old value, reduce the lane values across active invocations with the matching
OpGroupNonUniform* Reduce and issue one atomic from the single elected lane:

    %sg  = OpGroupNonUniform<Op> %ty %subgroup Reduce %val
    %el  = OpGroupNonUniformElect %bool %subgroup
    OpSelectionMerge %after None
    OpBranchConditional %el %do_atomic %after
    %do_atomic = OpLabel
    %res = OpAtomic<Op> %ty %ptr %scope %relaxed %sg
    OpBranch %after
    %after = OpLabel

Only runs when the module already declares GroupNonUniform and
GroupNonUniformArithmetic; never adds capabilities. Preserves exact modular
integer semantics under both uniform and divergent control flow.
"""

from collections import Counter
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, instructions

FLAG = "-DM2V_SUBGROUP_ATOMIC_COALESCE"

CAPABILITY = 17
TYPE_BOOL = 20
TYPE_INT = 21
CONSTANT = 43
CONSTANT_COMPOSITE = 44
CONSTANT_NULL = 46
SPEC_CONSTANT = 50
SPEC_CONSTANT_COMPOSITE = 51
SPEC_CONSTANT_OP = 52
FUNCTION = 54
FUNCTION_END = 56
VARIABLE = 59
LOAD = 61
ACCESS_CHAIN = 65
IN_BOUNDS_ACCESS_CHAIN = 66
DECORATE = 71
MEMBER_DECORATE = 72
COMPOSITE_EXTRACT = 81
COPY_OBJECT = 83
SCONVERT = 114
UCONVERT = 115
BITCAST = 124
IADD = 128
ISUB = 130
IMUL = 132
UDIV = 134
SDIV = 135
UMOD = 137
SREM = 138
SHR_LOGICAL = 194
SHR_ARITH = 195
SHL = 196
BITWISE_OR = 197
BITWISE_XOR = 198
BITWISE_AND = 199
ATOMIC_IADD = 234
ATOMIC_SMIN = 236
ATOMIC_UMIN = 237
ATOMIC_SMAX = 238
ATOMIC_UMAX = 239
ATOMIC_AND = 240
ATOMIC_OR = 241
ATOMIC_XOR = 242
PHI = 245
LOOP_MERGE = 246
SELECTION_MERGE = 247
LABEL = 248
BRANCH = 249
BRANCH_CONDITIONAL = 250
DECORATE_ID = 332
GROUP_ELECT = 333
GROUP_IADD = 349
GROUP_SMIN = 353
GROUP_UMIN = 354
GROUP_SMAX = 356
GROUP_UMAX = 357
GROUP_AND = 359
GROUP_OR = 360
GROUP_XOR = 361
DECORATE_STRING = 5632

CAP_GROUP_NON_UNIFORM = 61
CAP_GROUP_NON_UNIFORM_ARITHMETIC = 63

SUBGROUP_SCOPE = 3
REDUCE_OP = 0

STORAGE_INPUT = 1
STORAGE_UNIFORM = 2
STORAGE_WORKGROUP = 4
STORAGE_PUSH_CONSTANT = 9
STORAGE_STORAGE_BUFFER = 12

DECORATION_BUILTIN = 11
# BuiltIns guaranteed identical for every active invocation in a subgroup.
UNIFORM_BUILTINS = {
    24,  # NumWorkgroups
    25,  # WorkgroupSize
    26,  # WorkgroupId
    36,  # SubgroupSize
    38,  # NumSubgroups
    40,  # SubgroupId
}

UNIFORM_STORAGE_BASES = {STORAGE_WORKGROUP, STORAGE_STORAGE_BUFFER, STORAGE_UNIFORM, STORAGE_PUSH_CONSTANT}
UNIFORM_LOAD_STORAGE = {STORAGE_UNIFORM, STORAGE_PUSH_CONSTANT}

ATOMIC_TO_GROUP = {
    ATOMIC_IADD: GROUP_IADD,
    ATOMIC_SMIN: GROUP_SMIN,
    ATOMIC_UMIN: GROUP_UMIN,
    ATOMIC_SMAX: GROUP_SMAX,
    ATOMIC_UMAX: GROUP_UMAX,
    ATOMIC_AND: GROUP_AND,
    ATOMIC_OR: GROUP_OR,
    ATOMIC_XOR: GROUP_XOR,
}

_PURE_VALUE_OPS = {
    COPY_OBJECT, BITCAST, SCONVERT, UCONVERT,
    IADD, ISUB, IMUL, UDIV, SDIV, UMOD, SREM,
    SHR_LOGICAL, SHR_ARITH, SHL, BITWISE_OR, BITWISE_XOR, BITWISE_AND,
}
_CONST_OPS = {CONSTANT, CONSTANT_COMPOSITE, CONSTANT_NULL, SPEC_CONSTANT, SPEC_CONSTANT_COMPOSITE, SPEC_CONSTANT_OP}
_DECORATE_OPS = {DECORATE, MEMBER_DECORATE, DECORATE_ID, DECORATE_STRING}


def _inst(op, *args):
    return [((len(args) + 1) << 16) | op, *args]


def fold(data: bytes) -> tuple[bytes, int]:
    """Return (rewritten SPIR-V bytes, count of atomic sites coalesced)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    records = list(instructions(words))

    caps = {a[0] for _, op, a in records if op == CAPABILITY and a}
    if CAP_GROUP_NON_UNIFORM not in caps or CAP_GROUP_NON_UNIFORM_ARITHMETIC not in caps:
        return data, 0
    if not any(op in ATOMIC_TO_GROUP for _, op, _ in records):
        return data, 0

    uint32_types = [a[0] for _, op, a in records if op == TYPE_INT and a[1:] == (32, 0)]
    int32_types = {a[0] for _, op, a in records if op == TYPE_INT and a[1:] == (32, 1)}
    valid_atomic_types = set(uint32_types) | int32_types
    if not valid_atomic_types or not uint32_types:
        return data, 0
    uint32_ty = uint32_types[0]
    bool_types = [a[0] for _, op, a in records if op == TYPE_BOOL and len(a) == 1]

    # Map constants and decorations.
    decorated = {a[0] for _, op, a in records if op in _DECORATE_OPS and a}
    builtin_of = {}
    for _, op, a in records:
        if op == DECORATE and len(a) == 3 and a[1] == DECORATION_BUILTIN:
            builtin_of[a[0]] = a[2]

    const_u32 = {}
    const_id_for = {}
    for _, op, a in records:
        if op == CONSTANT and len(a) == 3 and a[0] in valid_atomic_types:
            const_u32[a[1]] = a[2]
            if a[0] == uint32_ty:
                const_id_for.setdefault(a[2], a[1])
        elif op == CONSTANT_NULL and len(a) == 2 and a[0] in valid_atomic_types:
            const_u32[a[1]] = 0
            if a[0] == uint32_ty:
                const_id_for.setdefault(0, a[1])

    # Track already-reduced values so the pass is strictly idempotent.
    group_reduce_producers = {}
    for _, op, a in records:
        if op in ATOMIC_TO_GROUP.values() and len(a) == 5:
            if const_u32.get(a[2]) == SUBGROUP_SCOPE and a[3] == REDUCE_OP:
                group_reduce_producers[a[1]] = op

    # Count all ID mentions (skip literal constant payloads).
    mentions = Counter()
    for _, op, a in records:
        ids_part = a[:2] if op == CONSTANT else a
        mentions.update(ids_part)

    # Fixed-point subgroup-uniform value and pointer analysis.
    uniform_ptrs = set()
    uniform_input_vars = set()
    uniform_readonly_ptrs = set()
    uniform_vals = set()

    for _, op, a in records:
        if op == VARIABLE and len(a) >= 3:
            var_id, sc = a[1], a[2]
            if sc in UNIFORM_STORAGE_BASES:
                uniform_ptrs.add(var_id)
            if sc in UNIFORM_LOAD_STORAGE:
                uniform_readonly_ptrs.add(var_id)
            if sc == STORAGE_INPUT and builtin_of.get(var_id) in UNIFORM_BUILTINS:
                uniform_input_vars.add(var_id)
        elif op in _CONST_OPS and len(a) >= 2:
            uniform_vals.add(a[1])

    changed = True
    while changed:
        changed = False
        for _, op, a in records:
            if op in (ACCESS_CHAIN, IN_BOUNDS_ACCESS_CHAIN) and len(a) >= 3:
                res, base, indices = a[1], a[2], a[3:]
                if base in uniform_ptrs and all(i in uniform_vals for i in indices):
                    if res not in uniform_ptrs:
                        uniform_ptrs.add(res)
                        changed = True
                if base in uniform_readonly_ptrs and all(i in uniform_vals for i in indices):
                    if res not in uniform_readonly_ptrs:
                        uniform_readonly_ptrs.add(res)
                        changed = True
            elif op == LOAD and len(a) >= 3:
                res, ptr = a[1], a[2]
                if (ptr in uniform_input_vars or ptr in uniform_readonly_ptrs) and res not in uniform_vals:
                    uniform_vals.add(res)
                    changed = True
            elif op == COMPOSITE_EXTRACT and len(a) >= 4:
                res, comp = a[1], a[2]
                if comp in uniform_vals and res not in uniform_vals:
                    uniform_vals.add(res)
                    changed = True
            elif op == COPY_OBJECT and len(a) == 3:
                res, src = a[1], a[2]
                if src in uniform_vals and res not in uniform_vals:
                    uniform_vals.add(res)
                    changed = True
                if src in uniform_ptrs and res not in uniform_ptrs:
                    uniform_ptrs.add(res)
                    changed = True
            elif op in _PURE_VALUE_OPS and len(a) >= 3:
                res, ops = a[1], a[2:]
                if all(o in uniform_vals for o in ops) and res not in uniform_vals:
                    uniform_vals.add(res)
                    changed = True

    bound = words[3]
    added_decls = []

    def fresh_id() -> int:
        nonlocal bound
        new_id = bound
        bound += 1
        return new_id

    bool_ty = bool_types[0] if bool_types else None

    def get_bool_ty() -> int:
        nonlocal bool_ty
        if bool_ty is None:
            bool_ty = fresh_id()
            added_decls.extend(_inst(TYPE_BOOL, bool_ty))
        return bool_ty

    def get_subgroup_scope_id() -> int:
        cid = const_id_for.get(SUBGROUP_SCOPE)
        if cid is None:
            cid = fresh_id()
            const_id_for[SUBGROUP_SCOPE] = cid
            added_decls.extend(_inst(CONSTANT, uint32_ty, cid, SUBGROUP_SCOPE))
        return cid

    # Walk each function, splitting blocks at eligible relaxed uniform atomics.
    functions = []
    cur_fn = None
    for idx, rec in enumerate(records):
        _, op, _ = rec
        if op == FUNCTION:
            cur_fn = [rec]
            functions.append(cur_fn)
        elif cur_fn is not None:
            cur_fn.append(rec)
            if op == FUNCTION_END:
                cur_fn = None

    replace = {}
    coalesced = 0

    for fn_recs in functions:
        # Group instructions by basic block inside this function.
        blocks = []
        cur_lbl = None
        cur_ins = []
        for rec in fn_recs:
            _, op, a = rec
            if op == LABEL:
                if cur_lbl is not None:
                    blocks.append((cur_lbl, cur_ins))
                cur_lbl = a[0]
                cur_ins = [rec]
            elif op == FUNCTION_END:
                if cur_lbl is not None:
                    blocks.append((cur_lbl, cur_ins))
                    cur_lbl = None
                    cur_ins = []
            elif cur_lbl is not None:
                cur_ins.append(rec)

        phi_remap = {}  # orig_block_label -> new_tail_block_label

        for lbl, ins in blocks:
            # Never split a loop header block (preserves OpLoopMerge back-edge target).
            if any(op == LOOP_MERGE for _, op, _ in ins):
                continue

            tail_lbl = lbl
            for at, op, a in ins:
                if op not in ATOMIC_TO_GROUP or len(a) != 6:
                    continue
                ty, res_id, ptr, mem_scope, mem_sem, val = a
                if ty not in valid_atomic_types:
                    continue
                if mentions[res_id] != 1 or res_id in decorated:
                    continue
                if const_u32.get(mem_sem) != 0:
                    continue
                if ptr not in uniform_ptrs:
                    continue
                group_op = ATOMIC_TO_GROUP[op]
                if group_reduce_producers.get(val) == group_op:
                    continue

                sg_scope = get_subgroup_scope_id()
                bty = get_bool_ty()
                sg_val = fresh_id()
                elect = fresh_id()
                do_lbl = fresh_id()
                after_lbl = fresh_id()

                seq = []
                seq.extend(_inst(group_op, ty, sg_val, sg_scope, REDUCE_OP, val))
                seq.extend(_inst(GROUP_ELECT, bty, elect, sg_scope))
                seq.extend(_inst(SELECTION_MERGE, after_lbl, 0))
                seq.extend(_inst(BRANCH_CONDITIONAL, elect, do_lbl, after_lbl))
                seq.extend(_inst(LABEL, do_lbl))
                seq.extend(_inst(op, ty, res_id, ptr, mem_scope, mem_sem, sg_val))
                seq.extend(_inst(BRANCH, after_lbl))
                seq.extend(_inst(LABEL, after_lbl))
                replace[at] = seq
                tail_lbl = after_lbl
                coalesced += 1

            if tail_lbl != lbl:
                phi_remap[lbl] = tail_lbl

        if phi_remap:
            for at, op, a in fn_recs:
                if op != PHI or len(a) < 4:
                    continue
                new_a = list(a)
                updated = False
                for i in range(3, len(new_a), 2):
                    if new_a[i] in phi_remap:
                        new_a[i] = phi_remap[new_a[i]]
                        updated = True
                if updated:
                    replace[at] = _inst(PHI, *new_a)

    if not coalesced:
        return data, 0

    out = [*words[:3], bound, words[4]]
    for at, op, a in records:
        if op == FUNCTION and added_decls:
            out.extend(added_decls)
            added_decls.clear()
        out.extend(replace.get(at, words[at:at + len(a) + 1]))
    return struct.pack(f"<{len(out)}I", *out), coalesced


def rewrite_file(path: Path) -> int:
    data, count = fold(path.read_bytes())
    if count:
        path.write_bytes(data)
    return count


if __name__ == "__main__":
    count = rewrite_file(Path(sys.argv[1]))
    print(f"spv_subgroup_atomic_coalesce: {count} atomic sites coalesced")
