#!/usr/bin/env python3
"""Strength-reduce loop-invariant runtime 32-bit unsigned OpUDiv/OpUMod in SPIR-V.

For any unsigned 32-bit integer x and divisor d in [1, 2^32 - 1], let
m = floor((2^32 - 1) / d).  Then:

  2^32 - d <= m * d <= 2^32 - 1
  => floor(x / d) - 1 <= floor(x * m / 2^32) <= floor(x / d)

Writing q0 = umul_hi(x, m) and r0 = x - q0 * d:
  - 0 <= q0 * d <= x < 2^32 (no overflow or underflow in u32)
  - r0 < d  iff q0 == floor(x / d)  and r0 == x % d
  - r0 >= d iff q0 == floor(x / d) - 1 and r0 - d == x % d

Thus (r0 >= d ? q0 + 1 : q0) and (r0 >= d ? r0 - d : r0) are bit-exact across
all 2^64 - 2^32 valid (x, d) pairs, including d = 1, d >= 2^31, and x = 2^32 - 1.
Hoisting m = OpUDiv(0xFFFFFFFF, d == 0 ? 1 : d) to a structured loop's unique
preheader (or once before a straight-line run of >= 3 distinct dividends with
the same runtime divisor) is speculatively safe even on 0-trip loops with d = 0
and uses only core SPIR-V 1.0 Shader instructions (OpUMulExtended).

Opt in with M2V_DEFS=-DM2V_FAST_RUNTIME_DIV. Default compilation is unchanged.
"""

from collections import defaultdict
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, NotCoherent, instructions

FLAG = "-DM2V_FAST_RUNTIME_DIV"
STRAIGHT_LINE_MIN_DIVIDENDS = 3

# SPIR-V core opcodes.
OP_TYPE_BOOL = 20
OP_TYPE_INT = 21
OP_TYPE_STRUCT = 30
OP_CONSTANT = 43
OP_CONSTANT_NULL = 46
OP_SPEC_CONSTANT = 50
OP_SPEC_CONSTANT_OP = 52
OP_FUNCTION = 54
OP_FUNCTION_PARAMETER = 55
OP_FUNCTION_END = 56
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_GROUP_DECORATE = 74
OP_GROUP_MEMBER_DECORATE = 75
OP_DECORATE_ID = 332
OP_DECORATE_STRING = 5632
OP_MEMBER_DECORATE_STRING = 5633

OP_COMPOSITE_EXTRACT = 81
OP_IADD = 128
OP_ISUB = 130
OP_IMUL = 132
OP_UDIV = 134
OP_UMOD = 137
OP_UMUL_EXTENDED = 151
OP_SELECT = 169
OP_IEQUAL = 170
OP_UGREATER_THAN_EQUAL = 174
OP_LOOP_MERGE = 246
OP_SELECTION_MERGE = 247
OP_LABEL = 248
OP_BRANCH = 249
OP_BRANCH_CONDITIONAL = 250
OP_SWITCH = 251
OP_KILL = 252
OP_RETURN = 253
OP_RETURN_VALUE = 254
OP_UNREACHABLE = 255
OP_TERMINATE_INVOCATION = 4416

TERMINATORS = {
    OP_BRANCH,
    OP_BRANCH_CONDITIONAL,
    OP_SWITCH,
    OP_KILL,
    OP_RETURN,
    OP_RETURN_VALUE,
    OP_UNREACHABLE,
    OP_TERMINATE_INVOCATION,
}

# Verified (result_type, result_id, ...) scalar/composite producers whose
# result ID is guaranteed to be operand 1 and result type is operand 0.
VALUE_PRODUCERS = {
    12,   # OpExtInst
    43,   # OpConstant
    46,   # OpConstantNull
    50,   # OpSpecConstant
    52,   # OpSpecConstantOp
    55,   # OpFunctionParameter
    57,   # OpFunctionCall
    61,   # OpLoad
    77,   # OpVectorExtractDynamic
    81,   # OpCompositeExtract
    83,   # OpCopyObject
    109,  # OpConvertFToU
    110,  # OpConvertFToS
    113,  # OpUConvert
    114,  # OpSConvert
    124,  # OpBitcast
    126,  # OpSNegate
    128,  # OpIAdd
    130,  # OpISub
    132,  # OpIMul
    134,  # OpUDiv
    135,  # OpSDiv
    137,  # OpUMod
    138,  # OpSRem
    139,  # OpSMod
    169,  # OpSelect
    194,  # OpShiftRightLogical
    195,  # OpShiftRightArithmetic
    196,  # OpShiftLeftLogical
    197,  # OpBitwiseOr
    198,  # OpBitwiseXor
    199,  # OpBitwiseAnd
    200,  # OpNot
    201,  # OpBitFieldInsert
    202,  # OpBitFieldSExtract
    203,  # OpBitFieldUExtract
    204,  # OpBitReverse
    205,  # OpBitCount
    227,  # OpAtomicLoad
    229,  # OpAtomicExchange
    230,  # OpAtomicCompareExchange
    232,  # OpAtomicIIncrement
    233,  # OpAtomicIDecrement
    234,  # OpAtomicIAdd
    235,  # OpAtomicISub
    236,  # OpAtomicSMin
    237,  # OpAtomicUMin
    238,  # OpAtomicSMax
    239,  # OpAtomicUMax
    240,  # OpAtomicAnd
    241,  # OpAtomicOr
    242,  # OpAtomicXor
    245,  # OpPhi
    268,  # OpArrayLength
    337,  # OpGroupNonUniformBroadcast
    338,  # OpGroupNonUniformBroadcastFirst
    345,  # OpGroupNonUniformShuffle
    346,  # OpGroupNonUniformShuffleXor
    347,  # OpGroupNonUniformShuffleUp
    348,  # OpGroupNonUniformShuffleDown
    349,  # OpGroupNonUniformIAdd
    351,  # OpGroupNonUniformIMul
    353,  # OpGroupNonUniformSMin
    354,  # OpGroupNonUniformUMin
    356,  # OpGroupNonUniformSMax
    357,  # OpGroupNonUniformUMax
    359,  # OpGroupNonUniformBitwiseAnd
    360,  # OpGroupNonUniformBitwiseOr
    361,  # OpGroupNonUniformBitwiseXor
}


def _pack(op, *operands):
    return (((1 + len(operands)) << 16) | op, *operands)


def _cfg_analysis(blocks, int_widths, val_types):
    """Build CFG, reachable blocks, dominators, and dominator tree for a function.

    Returns None if the function has malformed blocks or an unsupported OpSwitch.
    """
    if not blocks:
        return None
    label_to_idx = {b["label"]: i for i, b in enumerate(blocks)}
    succs = {b["label"]: [] for b in blocks}
    preds = {b["label"]: [] for b in blocks}

    for b in blocks:
        if not b["insts"]:
            return None
        term_op, term_a = b["insts"][-1]
        if term_op not in TERMINATORS:
            return None
        targets = []
        if term_op == OP_BRANCH:
            if len(term_a) != 1:
                return None
            targets = [term_a[0]]
        elif term_op == OP_BRANCH_CONDITIONAL:
            if len(term_a) < 3:
                return None
            targets = [term_a[1], term_a[2]]
        elif term_op == OP_SWITCH:
            if len(term_a) < 2:
                return None
            sel_ty = val_types.get(term_a[0])
            width = int_widths.get(sel_ty)
            if width is None or width > 32:
                return None
            targets = [term_a[1]]
            if (len(term_a) - 2) % 2 != 0:
                return None
            for k in range(3, len(term_a), 2):
                targets.append(term_a[k])
        seen_t = []
        for t in targets:
            if t not in label_to_idx:
                return None
            if t not in seen_t:
                seen_t.append(t)
        succs[b["label"]] = seen_t
        for t in seen_t:
            preds[t].append(b["label"])

    entry = blocks[0]["label"]
    # Reverse postorder for fast dominator convergence.
    visited = set()
    postorder = []

    def dfs(u):
        visited.add(u)
        for v in succs[u]:
            if v not in visited:
                dfs(v)
        postorder.append(u)

    dfs(entry)
    rpo = list(reversed(postorder))
    reachable = set(rpo)

    dom = {b: set(reachable) for b in reachable}
    dom[entry] = {entry}
    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            r_preds = [p for p in preds[b] if p in reachable]
            if not r_preds:
                continue
            new_dom = set.intersection(*(dom[p] for p in r_preds))
            new_dom.add(b)
            if new_dom != dom[b]:
                dom[b] = new_dom
                changed = True

    # Immediate dominator and dominator tree children for scoped CSE.
    idom = {entry: None}
    dom_children = {b: [] for b in rpo}
    for b in rpo[1:]:
        strict = dom[b] - {b}
        # The immediate dominator is the unique strict dominator whose dom set
        # has maximal size (it is dominated by all other strict dominators).
        best = max(strict, key=lambda d: len(dom[d]))
        idom[b] = best
        dom_children[best].append(b)

    return {
        "entry": entry,
        "rpo": rpo,
        "reachable": reachable,
        "succs": succs,
        "preds": preds,
        "dom": dom,
        "idom": idom,
        "dom_children": dom_children,
        "label_to_idx": label_to_idx,
    }


def _find_structured_loops(blocks, cfg):
    """Find structured OpLoopMerge loops with a unique unconditional preheader."""
    loops = []
    by_label = {b["label"]: b for b in blocks}
    reachable = cfg["reachable"]
    dom = cfg["dom"]
    preds = cfg["preds"]

    for h in cfg["rpo"]:
        hb = by_label[h]
        insts = hb["insts"]
        if len(insts) < 2 or insts[-2][0] != OP_LOOP_MERGE:
            continue
        merge_lbl = insts[-2][1][0]
        back_preds = [p for p in preds[h] if p in reachable and h in dom[p]]
        if not back_preds:
            continue
        # Collect natural loop body blocks: dominated by h, reaching back_preds
        # without crossing merge_lbl or going past h.
        body = {h}
        work = [p for p in back_preds if p != h and p != merge_lbl]
        while work:
            u = work.pop()
            if u in body or u == merge_lbl or h not in dom.get(u, ()):
                continue
            body.add(u)
            for p in preds[u]:
                if p in reachable and p not in body and p != merge_lbl:
                    work.append(p)
        ext_preds = [p for p in preds[h] if p in reachable and p not in body]
        if len(ext_preds) != 1:
            continue
        pre = ext_preds[0]
        if pre not in dom[h]:
            continue
        pre_insts = by_label[pre]["insts"]
        # Preheader must end with a plain unconditional branch to h and carry
        # no merge instruction (so appending before the branch is always valid).
        if pre_insts[-1][0] != OP_BRANCH or pre_insts[-1][1][0] != h:
            continue
        if len(pre_insts) >= 2 and pre_insts[-2][0] in (OP_LOOP_MERGE, OP_SELECTION_MERGE):
            continue
        loops.append({"header": h, "preheader": pre, "body": body})
    return loops


def fold(data):
    """Return (SPIR-V bytes, count of rewritten OpUDiv/OpUMod instructions)."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    try:
        insts = [(op, tuple(a)) for _, op, a in instructions(words)]
    except NotCoherent:
        return data, 0

    first_fn_idx = next((i for i, (op, _) in enumerate(insts) if op == OP_FUNCTION), None)
    if first_fn_idx is None:
        return data, 0

    # Global type/constant/decoration scan.
    int_widths = {}
    uint32_types = set()
    bool_type = None
    decorated = set()
    const_ids = set()
    constants = {}  # (ty, val) -> id
    struct_pairs = {}  # u32_ty -> undecorated OpTypeStruct(u32_ty, u32_ty)

    for op, a in insts:
        if op in (OP_DECORATE, OP_MEMBER_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_MEMBER_DECORATE_STRING):
            if a:
                decorated.add(a[0])
        elif op in (OP_GROUP_DECORATE, OP_GROUP_MEMBER_DECORATE):
            decorated.update(a[1:])

    for op, a in insts[:first_fn_idx]:
        if op == OP_TYPE_BOOL and len(a) == 1:
            bool_type = a[0]
        elif op == OP_TYPE_INT and len(a) == 3:
            int_widths[a[0]] = a[1]
            if a[1] == 32 and a[2] == 0:
                uint32_types.add(a[0])
        elif op == OP_CONSTANT and len(a) >= 2:
            const_ids.add(a[1])
            if len(a) == 3 and a[0] in uint32_types and a[1] not in decorated:
                constants.setdefault((a[0], a[2]), a[1])
        elif op == OP_CONSTANT_NULL and len(a) == 2:
            const_ids.add(a[1])
            if a[0] in uint32_types and a[1] not in decorated:
                constants.setdefault((a[0], 0), a[1])
        elif op in (OP_SPEC_CONSTANT, OP_SPEC_CONSTANT_OP) and len(a) >= 2:
            const_ids.add(a[1])

    if not uint32_types:
        return data, 0

    for op, a in insts[:first_fn_idx]:
        if op == OP_TYPE_STRUCT and len(a) == 3 and a[1] == a[2] and a[1] in uint32_types:
            if a[0] not in decorated:
                struct_pairs.setdefault(a[1], a[0])

    # Split instruction list into prefix (global) + per-function segments.
    prefix = insts[:first_fn_idx]
    next_id = words[3]
    added_globals = []

    def alloc_id():
        nonlocal next_id
        ident = next_id
        next_id += 1
        return ident

    def get_bool_type():
        nonlocal bool_type
        if bool_type is None:
            bool_type = alloc_id()
            added_globals.append((OP_TYPE_BOOL, (bool_type,)))
        return bool_type

    def get_pair_struct(u32_ty):
        if u32_ty not in struct_pairs:
            sid = alloc_id()
            struct_pairs[u32_ty] = sid
            added_globals.append((OP_TYPE_STRUCT, (sid, u32_ty, u32_ty)))
        return struct_pairs[u32_ty]

    def get_const(u32_ty, val):
        key = (u32_ty, val)
        if key not in constants:
            cid = alloc_id()
            constants[key] = cid
            added_globals.append((OP_CONSTANT, (u32_ty, cid, val)))
        return constants[key]

    def emit_reciprocal(u32_ty, d):
        bty = get_bool_type()
        c0 = get_const(u32_ty, 0)
        c1 = get_const(u32_ty, 1)
        cffff = get_const(u32_ty, 0xFFFFFFFF)
        dz = alloc_id()
        dsafe = alloc_id()
        m = alloc_id()
        return m, [
            (OP_IEQUAL, (bty, dz, d, c0)),
            (OP_SELECT, (u32_ty, dsafe, dz, c1, d)),
            (OP_UDIV, (u32_ty, m, cffff, dsafe)),
        ]

    # Parse functions cleanly.
    functions = []
    idx = first_fn_idx
    while idx < len(insts):
        op, a = insts[idx]
        if op != OP_FUNCTION:
            return data, 0
        start = idx
        idx += 1
        while idx < len(insts) and insts[idx][0] != OP_FUNCTION_END:
            idx += 1
        if idx >= len(insts):
            return data, 0
        end = idx  # index of OP_FUNCTION_END
        idx += 1
        functions.append((start, end))

    rewritten_total = 0
    new_fn_segments = []

    for start, end in functions:
        fn_insts = insts[start:end + 1]
        # Separate header (OpFunction + OpFunctionParameter*) from basic blocks.
        header_end = 1
        params = {}
        while header_end < len(fn_insts) - 1 and fn_insts[header_end][0] == OP_FUNCTION_PARAMETER:
            _, pa = fn_insts[header_end]
            params[pa[1]] = pa[0]
            header_end += 1

        if header_end >= len(fn_insts) - 1 or fn_insts[header_end][0] != OP_LABEL:
            # Function declaration (no body).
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

        # Collect value types and defining blocks for verified value producers.
        val_types = dict(params)
        def_block = {pid: "PARAM" for pid, ty in params.items() if ty in uint32_types}
        for op, a in prefix:
            if op in VALUE_PRODUCERS and len(a) >= 2:
                val_types[a[1]] = a[0]
        for b in blocks:
            blbl = b["label"]
            for op, a in b["insts"]:
                if op in VALUE_PRODUCERS and len(a) >= 2:
                    val_types[a[1]] = a[0]
                    if a[0] in uint32_types:
                        def_block[a[1]] = blbl

        cfg = _cfg_analysis(blocks, int_widths, val_types)
        if cfg is None:
            new_fn_segments.append(fn_insts)
            continue

        loops = _find_structured_loops(blocks, cfg)
        dom = cfg["dom"]
        reachable = cfg["reachable"]

        # Map each (block_label, inst_idx) eligible OpUDiv/OpUMod to either:
        #   ("loop", preheader_label, u32_ty, d)
        #   ("block", block_label, u32_ty, d)
        loop_plan = {}  # (blbl, i) -> (preheader, u32_ty, d)
        preheader_recs = defaultdict(list)  # preheader_label -> ordered unique [(u32_ty, d)]
        preheader_rec_set = set()

        # Pass 1: find loop-invariant divisions/modulos inside structured loops.
        for b in blocks:
            blbl = b["label"]
            if blbl not in reachable:
                continue
            enclosing = [lp for lp in loops if blbl in lp["body"]]
            if not enclosing:
                continue
            for i, (op, a) in enumerate(b["insts"]):
                if op not in (OP_UDIV, OP_UMOD) or len(a) != 4:
                    continue
                u32_ty, res, _, d = a
                if u32_ty not in uint32_types or res in decorated or d in const_ids:
                    continue
                db = def_block.get(d)
                if db is None:
                    continue
                # Pick the outermost enclosing structured loop whose preheader
                # is dominated by d's definition.
                eligible = [
                    lp for lp in enclosing
                    if db == "PARAM" or db in dom[lp["preheader"]]
                ]
                if not eligible:
                    continue
                outer = max(eligible, key=lambda lp: len(lp["body"]))
                pre = outer["preheader"]
                loop_plan[(blbl, i)] = (pre, u32_ty, d)
                if (pre, u32_ty, d) not in preheader_rec_set:
                    preheader_rec_set.add((pre, u32_ty, d))
                    preheader_recs[pre].append((u32_ty, d))

        # Pass 2: straight-line blocks with >= STRAIGHT_LINE_MIN_DIVIDENDS distinct
        # dividends sharing the same runtime divisor (not already loop-hoisted).
        block_plan = {}  # (blbl, i) -> (u32_ty, d)
        block_first_idx = {}  # (blbl, u32_ty, d) -> first inst index in blbl
        for b in blocks:
            blbl = b["label"]
            if blbl not in reachable:
                continue
            by_div = defaultdict(list)  # (u32_ty, d) -> [(i, x)]
            for i, (op, a) in enumerate(b["insts"]):
                if (blbl, i) in loop_plan:
                    continue
                if op not in (OP_UDIV, OP_UMOD) or len(a) != 4:
                    continue
                u32_ty, res, x, d = a
                if u32_ty not in uint32_types or res in decorated or d in const_ids:
                    continue
                if d not in def_block:
                    continue
                by_div[(u32_ty, d)].append((i, x))
            for (u32_ty, d), sites in by_div.items():
                distinct_x = {x for _, x in sites}
                if len(distinct_x) >= STRAIGHT_LINE_MIN_DIVIDENDS:
                    block_first_idx[(blbl, u32_ty, d)] = sites[0][0]
                    for i, _ in sites:
                        block_plan[(blbl, i)] = (u32_ty, d)

        if not loop_plan and not block_plan:
            new_fn_segments.append(fn_insts)
            continue

        # Allocate hoisted reciprocals in preheaders.
        rec_id_loop = {}  # (preheader, u32_ty, d) -> m_id
        preheader_insert = defaultdict(list)  # preheader -> [insts before terminator]
        for pre, items in preheader_recs.items():
            for u32_ty, d in items:
                m_id, rec_insts = emit_reciprocal(u32_ty, d)
                rec_id_loop[(pre, u32_ty, d)] = m_id
                preheader_insert[pre].extend(rec_insts)

        # Rewrite blocks in dominator-tree DFS order so OpUDiv(x, d) and
        # OpUMod(x, d) share OpUMulExtended/q0/r0/ge across dominated blocks.
        by_label = {b["label"]: b for b in blocks}
        rewritten_blocks = {}

        def rewrite_dom_tree(blbl, scoped_qr):
            nonlocal rewritten_total
            b = by_label[blbl]
            local_qr = dict(scoped_qr)
            rec_id_block = {}  # (u32_ty, d) -> m_id
            out_insts = []
            insts_b = b["insts"]
            term_idx = len(insts_b) - 1

            for i, (op, a) in enumerate(insts_b):
                if i == term_idx and blbl in preheader_insert:
                    out_insts.extend(preheader_insert[blbl])

                if (blbl, i) in loop_plan:
                    pre, u32_ty, d = loop_plan[(blbl, i)]
                    m_id = rec_id_loop[(pre, u32_ty, d)]
                elif (blbl, i) in block_plan:
                    u32_ty, d = block_plan[(blbl, i)]
                    if (u32_ty, d) not in rec_id_block:
                        m_id, rec_insts = emit_reciprocal(u32_ty, d)
                        rec_id_block[(u32_ty, d)] = m_id
                        out_insts.extend(rec_insts)
                    else:
                        m_id = rec_id_block[(u32_ty, d)]
                else:
                    out_insts.append((op, a))
                    continue

                _, res, x, _ = a
                qr_key = (u32_ty, x, d, m_id)
                if qr_key in local_qr:
                    q0, r0, ge = local_qr[qr_key]
                else:
                    pair_ty = get_pair_struct(u32_ty)
                    bty = get_bool_type()
                    prod = alloc_id()
                    q0 = alloc_id()
                    q0d = alloc_id()
                    r0 = alloc_id()
                    ge = alloc_id()
                    out_insts.extend([
                        (OP_UMUL_EXTENDED, (pair_ty, prod, x, m_id)),
                        (OP_COMPOSITE_EXTRACT, (u32_ty, q0, prod, 1)),
                        (OP_IMUL, (u32_ty, q0d, q0, d)),
                        (OP_ISUB, (u32_ty, r0, x, q0d)),
                        (OP_UGREATER_THAN_EQUAL, (bty, ge, r0, d)),
                    ])
                    local_qr[qr_key] = (q0, r0, ge)

                if op == OP_UDIV:
                    c1 = get_const(u32_ty, 1)
                    q1 = alloc_id()
                    out_insts.extend([
                        (OP_IADD, (u32_ty, q1, q0, c1)),
                        (OP_SELECT, (u32_ty, res, ge, q1, q0)),
                    ])
                else:
                    r1 = alloc_id()
                    out_insts.extend([
                        (OP_ISUB, (u32_ty, r1, r0, d)),
                        (OP_SELECT, (u32_ty, res, ge, r1, r0)),
                    ])
                rewritten_total += 1

            rewritten_blocks[blbl] = out_insts
            for child in cfg["dom_children"][blbl]:
                rewrite_dom_tree(child, local_qr)

        rewrite_dom_tree(cfg["entry"], {})

        # Reassemble function preserving original block order.
        rebuilt = list(fn_insts[:header_end])
        for b in blocks:
            blbl = b["label"]
            rebuilt.append((OP_LABEL, (blbl,)))
            rebuilt.extend(rewritten_blocks.get(blbl, b["insts"]))
        rebuilt.append(fn_insts[-1])  # OpFunctionEnd
        new_fn_segments.append(rebuilt)

    if rewritten_total == 0:
        return data, 0

    # Insert newly created types/constants right after the last global type,
    # constant, or variable in the module prefix (before any trailing
    # NonSemantic reflection OpExtInsts or the first OpFunction).
    global_insert = first_fn_idx
    for idx_g, (op, _) in enumerate(prefix):
        if op in (OP_TYPE_BOOL, OP_TYPE_INT, OP_TYPE_STRUCT, OP_CONSTANT, OP_CONSTANT_NULL,
                  OP_SPEC_CONSTANT, OP_SPEC_CONSTANT_OP, 59) or 19 <= op <= 39:
            global_insert = idx_g + 1

    out_words = list(words[:5])
    out_words[3] = next_id
    for op, a in prefix[:global_insert]:
        out_words.extend(_pack(op, *a))
    for op, a in added_globals:
        out_words.extend(_pack(op, *a))
    for op, a in prefix[global_insert:]:
        out_words.extend(_pack(op, *a))
    for seg in new_fn_segments:
        for op, a in seg:
            out_words.extend(_pack(op, *a))
    return struct.pack(f"<{len(out_words)}I", *out_words), rewritten_total


def rewrite_file(path):
    """Rewrite a SPIR-V file in place if any OpUDiv/OpUMod was strength-reduced."""
    p = Path(path)
    data = p.read_bytes()
    optimized, count = fold(data)
    if count:
        p.write_bytes(optimized)
    return count


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: spv_fast_div.py MODULE.spv", file=sys.stderr)
        return 2
    rewrite_file(argv[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
