#!/usr/bin/env python3
"""Fold Boolean subgroup-count queries into votes in valid Vulkan SPIR-V.

A Reduce count, either BallotBitCount(Ballot(p)) or IAdd(select(p,1,0)),
compared with zero only needs Any(p). Keep the vote at the original
collective, with the same predicate and scope. Combine Any tests of different
bits of one word with a single subgroup bitwise OR. Never add a capability.
"""

from collections import Counter, defaultdict
from pathlib import Path
import struct
import sys

from spv_coherent import MAGIC, NotCoherent, instructions

FLAG = "-DM2V_SUBGROUP_VOTE_FOLD"
CAPABILITY, TYPE_INT, CONSTANT, CONSTANT_NULL = 17, 21, 43, 46
FUNCTION_END, LABEL = 56, 248
LOGICAL_NOT, SELECT, I_EQUAL, I_NOT_EQUAL, U_GREATER, U_LESS = 168, 169, 170, 171, 172, 176
SHIFT_RIGHT, BITWISE_OR, BITWISE_AND = 194, 197, 199
ANY, BALLOT, BALLOT_COUNT, IADD, GROUP_BITWISE_OR = 335, 339, 342, 349, 360
GROUP_NON_UNIFORM_VOTE, GROUP_NON_UNIFORM_ARITHMETIC = 62, 63
SUBGROUP, REDUCE = 3, 0


def _inst(op, *args):
    return [((len(args) + 1) << 16) | op, *args]


def _fold_counts(data, targets=None, tracking=None):
    """Return (module bytes, number of folded queries); unknown shapes stay intact."""
    if len(data) < 20 or len(data) % 4 or data[:4] != struct.pack("<I", MAGIC):
        return data, 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    try:
        records = list(instructions(words))
    except NotCoherent:
        return data, 0
    if not any(op == CAPABILITY and a == (GROUP_NON_UNIFORM_VOTE,)
               for _, op, a in records):
        return data, 0

    uint32 = {a[0] for _, op, a in records if op == TYPE_INT and a[1:] == (32, 0)}
    constants = {}
    for _, op, a in records:
        if op == CONSTANT and len(a) == 3 and a[0] in uint32:
            constants[a[1]] = a[2]
        elif op == CONSTANT_NULL and len(a) == 2 and a[0] in uint32:
            constants[a[1]] = 0
    # Count operands rather than guessing which unknown instructions reference
    # an ID. A matching literal or a debug/decoration reference conservatively
    # prevents deletion; a shared or decorated producer is never discarded.
    mentions = Counter(v for _, _, a in records for v in a)
    by_id = {}
    block = None
    replacements = {}
    bound = words[3]
    folded = 0
    result_ops = {SELECT, BALLOT, BALLOT_COUNT, IADD}
    for offset, op, a in records:
        if op == LABEL:
            block = offset
            by_id.clear()
        elif op == FUNCTION_END:
            block = None
        if block is None:
            continue
        if op in result_ops and len(a) >= 2:
            by_id[a[1]] = (offset, op, a)
        if op not in (I_EQUAL, I_NOT_EQUAL, U_GREATER, U_LESS) or len(a) != 4:
            continue
        bool_type, result, lhs, rhs = a
        if targets is not None and result not in targets:
            continue
        if op == U_LESS or (op in (I_EQUAL, I_NOT_EQUAL) and constants.get(lhs) == 0):
            lhs, rhs = rhs, lhs
        count_record = by_id.get(lhs)
        if constants.get(rhs) != 0 or mentions[lhs] != 2 or not count_record:
            continue
        count_offset, count_op, c = count_record
        if (count_op not in (BALLOT_COUNT, IADD) or len(c) != 5 or c[0] not in uint32
                or constants.get(c[2]) != SUBGROUP or c[3] != REDUCE):
            continue
        producer = by_id.get(c[4])
        if not producer or mentions[c[4]] != 2:
            continue
        producer_offset, producer_op, p = producer
        if count_op == BALLOT_COUNT:
            if producer_op != BALLOT or len(p) != 4 or constants.get(p[2]) != SUBGROUP:
                continue
            pred, scope, vote_offset = p[3], p[2], producer_offset
        else:
            if (producer_op != SELECT or len(p) != 5 or p[0] != c[0]
                    or constants.get(p[3]) != 1 or constants.get(p[4]) != 0):
                continue
            pred, scope, vote_offset = p[2], c[2], count_offset

        inverse = op == I_EQUAL
        vote_id = bound if inverse else result
        bound += inverse
        if tracking is not None:
            tracking[vote_id] = result
        replacements[producer_offset] = []
        replacements[count_offset] = []
        replacements[vote_offset] = _inst(ANY, bool_type, vote_id, scope, pred)
        replacements[offset] = _inst(LOGICAL_NOT, bool_type, result, vote_id) if inverse else []
        folded += 1

    if not folded:
        return data, 0
    return _rewrite(words, records, bound, replacements), folded


def _rewrite(words, records, bound, replacements):
    output = [*words[:3], bound, words[4]]
    for offset, _, a in records:
        output.extend(replacements.get(offset, words[offset:offset + len(a) + 1]))
    return struct.pack(f"<{len(output)}I", *output)


def _coalesce_any(data, consumed):
    words = struct.unpack(f"<{len(data) // 4}I", data)
    records = list(instructions(words))
    caps = {a[0] for _, op, a in records if op == CAPABILITY}
    if not {GROUP_NON_UNIFORM_VOTE, GROUP_NON_UNIFORM_ARITHMETIC} <= caps:
        return data, 0
    uint32 = {a[0] for _, op, a in records if op == TYPE_INT and a[1:] == (32, 0)}
    constants = {a[1]: a[2] for _, op, a in records
                 if op == CONSTANT and len(a) == 3 and a[0] in uint32}
    # A new label, call, store, barrier, or unrecognized operation ends the
    # straight-line slice. These arithmetic and non-mutating subgroup ops
    # cannot change which invocations participate.
    pure = {SHIFT_RIGHT, BITWISE_AND, BITWISE_OR, I_EQUAL, I_NOT_EQUAL,
            U_GREATER, U_LESS, ANY, SELECT, LOGICAL_NOT, BALLOT, BALLOT_COUNT, IADD}
    # Bit operations can admit mixed signedness. The group reduction needs
    # an exact Result Type match, so only take known typed word producers.
    typed = pure | {CONSTANT, CONSTANT_NULL, 55, 61, 81, 113, 124, 128, 130, 132, 245}
    word_types = {a[1]: a[0] for _, op, a in records if op in typed and len(a) >= 2}
    defs, groups = {}, defaultdict(list)
    mentions = Counter(v for _, _, a in records for v in a)
    segment = 0
    for offset, op, a in records:
        if op not in pure:
            defs.clear()
            segment += 1
            continue
        defs[a[1]] = (offset, op, a)
        if op != ANY or constants.get(a[2]) != SUBGROUP or mentions[a[3]] != 2:
            continue
        compared = defs.get(a[3])
        if not compared or compared[1] != I_NOT_EQUAL:
            continue
        cmp_offset, _, cmp = compared
        term, zero = cmp[2:]
        if constants.get(term) == 0:
            term, zero = zero, term
        test = defs.get(term)
        if constants.get(zero) != 0 or mentions[term] != 2 or not test or test[1] != BITWISE_AND:
            continue
        bit_offset, _, bits = test
        word, mask = bits[2:]
        if mask not in constants:
            word, mask = mask, word
        if mask not in constants or bits[0] not in uint32:
            continue
        root_offset, root_op, root = bit_offset, BITWISE_AND, bits
        word_operand = 2 if bits[2] == word else 3
        shifted = defs.get(word)
        if shifted and shifted[1] == SHIFT_RIGHT and mentions[word] == 2:
            _, _, sh = shifted
            if sh[0] == bits[0] and sh[3] in constants and constants[sh[3]] < 32:
                root_offset, root_op, root = shifted
                word, word_operand = sh[2], 2
        if word_types.get(word) != bits[0]:
            continue
        groups[(segment, bits[0], word)].append((root_offset, root_op, root, word_operand,
                                                cmp_offset, cmp, offset, a))
    replacements, bound, removed = {}, words[3], 0
    for (_, word_type, word), votes in groups.items():
        if len(votes) < 2:
            continue
        first = min(vote[0] for vote in votes)
        # All sites use subgroup scope; put the shared operation immediately
        # before the earliest pure test, after the original word is defined.
        scope = votes[0][-1][2]
        for root_offset, root_op, root, word_operand, cmp_offset, cmp, vote_offset, vote in votes:
            args = list(root)
            args[word_operand] = bound
            prefix = _inst(GROUP_BITWISE_OR, word_type, bound, scope, REDUCE, word) if root_offset == first else []
            replacements[root_offset] = prefix + _inst(root_op, *args)
            replacements[cmp_offset] = _inst(I_NOT_EQUAL, cmp[0], vote[1], *cmp[2:])
            replacements[vote_offset] = []
            consumed.add(vote[1])
        bound += 1
        removed += len(votes) - 1
    if not removed:
        return data, 0
    return _rewrite(words, records, bound, replacements), removed


def optimize(data):
    """Return (module, count folds, extra vote collectives removed)."""
    tracking = {}
    stage, folded = _fold_counts(data, tracking=tracking)
    consumed = set()
    try:
        output, coalesced = _coalesce_any(stage, consumed)
        if not coalesced:
            return data, 0, 0
        if tracking.keys() <= consumed:
            return output, folded, coalesced
        # Isolated count-to-Any was not a timing win. Keep original counts
        # unless their vote actually participates in a shared-word fold.
        targets = {result for vote, result in tracking.items() if vote in consumed}
        tracking.clear()
        consumed.clear()
        stage, folded = _fold_counts(data, targets=targets, tracking=tracking)
        output, coalesced = _coalesce_any(stage, consumed)
        if coalesced and tracking.keys() <= consumed:
            return output, folded, coalesced
    except (NotCoherent, struct.error):
        pass
    return data, 0, 0


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: spv_subgroup_vote.py MODULE.spv")
    path = Path(sys.argv[1])
    data, folded, coalesced = optimize(path.read_bytes())
    if folded or coalesced:
        path.write_bytes(data)
        print(f"subgroup-vote: {folded} count fold(s), {coalesced} extra vote(s) removed")


if __name__ == "__main__":
    main()
