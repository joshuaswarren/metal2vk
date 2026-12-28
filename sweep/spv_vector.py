#!/usr/bin/env python3
"""Fold clspv's cooperative matrix spills, scalar lane rebuilds and bitcast round trips before validation."""
import json
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from spv_coherent import MAGIC, NotCoherent, instructions

# SPIR-V core instruction numbers. Only listed producers are used to infer value types.
TYPE_INT, TYPE_FLOAT, TYPE_VECTOR = 21, 22, 23
UNDEF, EXT_INST, CONSTANT, CONSTANT_COMPOSITE, CONSTANT_NULL, SPEC_CONSTANT_COMPOSITE = 1, 12, 43, 44, 46, 51
PARAMETER, FUNCTION_CALL, LOAD, PHI, SELECT = 55, 57, 61, 245, 169
VARIABLE, STORE, ACCESS_CHAIN, IN_BOUNDS_ACCESS_CHAIN = 59, 62, 65, 66
MATRIX_LOAD, MMA = 4457, 4459
SHUFFLE, CONSTRUCT, EXTRACT, INSERT, COPY, BITCAST = 79, 80, 81, 82, 83, 124
# OpGroupNonUniform{Broadcast, BroadcastFirst, Shuffle, ShuffleXor}.
TRANSFERS = {337, 338, 345, 346}
REMOVABLE = TRANSFERS | {EXTRACT, INSERT, BITCAST}
TYPED = TRANSFERS | {UNDEF, EXT_INST, CONSTANT, CONSTANT_COMPOSITE, CONSTANT_NULL, SPEC_CONSTANT_COMPOSITE,
         PARAMETER, FUNCTION_CALL, LOAD, PHI, SELECT, SHUFFLE, CONSTRUCT, EXTRACT, INSERT, COPY, BITCAST,
         # Numeric conversions and arithmetic; other producers are not inferred.
         109, 110, 111, 112, 113, 114, 115, 116, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136}


@dataclass
class Counts:
    rebuilds: int = 0
    bitcast_round_trips: int = 0
    instructions_removed: int = 0


class Module:
    def __init__(self, header, code):
        self.header = header
        self.code = code
        self.defs = {args[1]: i for i, (op, args) in enumerate(self.code) if op in TYPED}
        self.scalars = {a[0]: a[1] for op, a in self.code if op in (TYPE_INT, TYPE_FLOAT)}
        self.vectors = {a[0]: (a[1], a[2]) for op, a in self.code
                        if op == TYPE_VECTOR and a[1] in self.scalars and 2 <= a[2] <= 4}
        # Preserve result decorations such as RelaxedPrecision: changing which
        # opcode performs the operation could change where precision is reduced.
        self.decorated = {a[0] for op, a in self.code if op in (71, 332, 5632)}
        self.decorated.update(w for op, a in self.code if op == 74 for w in a[1:])
        self.refs = None
        self.counts = Counts()

    def _index_references(self):
        # Build the operand census lazily, after any matrix forwarding.
        self.removable = {a[1] for op, a in filter(None, self.code) if op in REMOVABLE}
        # Count literal collisions too: unknown operands, annotations, and
        # non-local uses all prevent deletion without needing an opcode grammar.
        self.refs = Counter(w for _, args in filter(None, self.code) for w in args if w in self.removable)

    def definition(self, value):
        i = self.defs.get(value)
        inst = self.code[i] if i is not None else None
        return (i, inst[0], inst[1]) if inst is not None else (None, None, ())

    def value_type(self, value):
        _, _, args = self.definition(value)
        return args[0] if args else None

    def shape(self, typ):
        if typ in self.scalars:
            return 1, self.scalars[typ]
        if typ in self.vectors:
            elem, lanes = self.vectors[typ]
            return lanes, self.scalars[elem]
        return None  # no pointer or differently packed vector casts

    def extract(self, value, elem):
        index, op, args = self.definition(value)
        if op != EXTRACT or len(args) != 4 or args[0] != elem:
            return None
        vector, lane = args[2:]
        source = self.vectors.get(self.value_type(vector))
        if source and source[0] == elem and lane < source[1]:
            return index, vector, lane
        return None

    def shuffle(self, typ, result, lanes):
        sources = list(dict.fromkeys(v for v, _ in lanes))
        if len(sources) > 2:
            return None
        a, b = sources[0], sources[-1]
        if a == b and self.value_type(a) == typ and [lane for _, lane in lanes] == list(range(len(lanes))):
            return COPY, [typ, result, a]
        width = self.vectors[self.value_type(a)][1]
        return SHUFFLE, [typ, result, a, b, *(i if v == a else width + i for v, i in lanes)]

    def subgroup_rebuild(self, at, args, elem):
        typ, result = args[:2]
        dead = set()
        transfers = set()
        for lane, value in enumerate(args[2:]):
            i, op, a = self.definition(value)
            if op not in TRANSFERS or len(a) < 4 or a[0] != elem:
                return None
            part = self.extract(a[3], elem)
            if not part or (part[2], self.value_type(part[1])) != (lane, typ):
                return None
            ix, vector, _ = part
            transfers.add((op, (typ, result, a[2], vector, *a[4:])))
            dead.update((i, ix))
        # Never move a collective across a branch, call or change in active lanes.
        if len(transfers) == 1 and dead == set(range(at - len(dead), at)):
            return transfers.pop(), dead

    def rebuild(self, at, op, args):
        typ, result = args[:2]
        if typ not in self.vectors:
            return None
        elem, width = self.vectors[typ]
        if op == CONSTRUCT:
            if len(args) != 2 + width:
                return None
            if self.definition(args[2])[1] in TRANSFERS:
                return self.subgroup_rebuild(at, args, elem)
            extracts = [self.extract(value, elem) for value in args[2:]]
            if any(x is None for x in extracts):
                return None
            return self.shuffle(typ, result, [(v, lane) for _, v, lane in extracts]), {i for i, _, _ in extracts}

        # Follow at most one vector's worth of inserts. Unmodified lanes come from the base.
        chosen, removed = {}, set()
        current = at
        for _ in range(width):
            _, _, obj, base, lane = self.code[current][1]
            extract = self.extract(obj, elem)
            if extract is None or lane >= width:
                if current == at:
                    return None
                base = self.code[current][1][1]  # keep this older insert as the base
                break
            ix, vector, component = extract
            removed.add(ix)
            if current != at:
                removed.add(current)
            chosen.setdefault(lane, (vector, component))  # walking backwards: latest write wins
            parent, parent_op, parent_args = self.definition(base)
            if parent_op != INSERT or len(parent_args) != 5 or parent_args[0] != typ:
                break
            current = parent
        if self.value_type(base) != typ:
            return None
        lanes = [chosen.get(i, (base, i)) for i in range(width)]
        return self.shuffle(typ, result, lanes), removed

    def bitcast(self, args):
        typ, result, source = args
        i, op, inner = self.definition(source)
        if op == BITCAST and len(inner) == 3 and self.value_type(inner[2]) == typ:
            shape = self.shape(typ)
            if shape is not None and shape == self.shape(inner[0]):
                return (COPY, [typ, result, inner[2]]), {i}
        return None

    def replace(self, at, root, proposal):
        if proposal is None:
            return
        # The new operands already dominate the root transitively through the
        # old (non-Phi) operand chain, even if the chain spans multiple blocks.
        replacement, dead = proposal
        if replacement is None or not dead or at in dead:
            return
        deleted_ids = {self.code[i][1][1] for i in dead}
        if deleted_ids & self.decorated:
            return
        if deleted_ids.intersection(replacement[1]):
            return  # a shuffle mask collision is harmless, but needn't be optimized
        if self.refs is None:
            self._index_references()
        removed_words = Counter(w for i in dead | {at} for w in self.code[i][1] if w in self.removable)
        if any(self.refs[i] != removed_words[i] for i in deleted_ids):
            return
        self.refs.subtract(removed_words)
        self.refs.update(w for w in replacement[1] if w in self.removable)
        for i in dead:
            self.code[i] = None
        self.code[at] = replacement
        self.counts.instructions_removed += len(dead)
        if root == BITCAST:
            self.counts.bitcast_round_trips += 1
        else:
            self.counts.rebuilds += 1

    def tile_spill(self, i, mma, tiles):
        # KHR matrix loads can only read Workgroup or buffer memory, never the Function tile.
        for j in range(i - 2, -1, -1):
            op, args = self.code[j]
            if op in (ACCESS_CHAIN, IN_BOUNDS_ACCESS_CHAIN, MATRIX_LOAD):
                continue
            if op != STORE or len(args) != 2 or args[0] not in tiles:
                return None
            tile, value = args
            # m2v_cm16_mma reloads the tile just before overwriting it.
            if (self.code[i - 1] == (LOAD, (mma[0], mma[4], tile))
                    and self.code[i + 1] == (STORE, (tile, mma[1]))):
                return j, value
            return None

    def forward_accumulators(self):
        tiles = {a[1] for op, a in self.code if op == VARIABLE and a[2] == 7} - self.decorated
        refs = Counter(w for _, args in self.code for w in args)
        for i in range(2, len(self.code) - 1):
            op, mma = self.code[i]
            if op != MMA or len(mma) < 5 or refs[mma[4]] != 2:
                continue
            spill = self.tile_spill(i, mma, tiles)
            if spill:
                j, value = spill
                self.code[i] = MMA, (*mma[:4], value, *mma[5:])
                self.code[j] = self.code[i - 1] = None
                self.counts.instructions_removed += 2

    def optimize(self):
        if any(op == MMA for op, _ in self.code):
            self.forward_accumulators()
        for i in range(len(self.code) - 1, -1, -1):
            item = self.code[i]
            if item is None:
                continue
            op, args = item
            if op not in (CONSTRUCT, INSERT, BITCAST) or args[1] in self.decorated:
                continue
            if op == CONSTRUCT or (op == INSERT and len(args) == 5):
                self.replace(i, op, self.rebuild(i, op, args))
            elif op == BITCAST and len(args) == 3:
                self.replace(i, op, self.bitcast(args))

    def encode(self):
        words = list(self.header)  # unchanged IDs and bound; gaps are legal
        for op, args in (inst for inst in self.code if inst is not None):
            words.append(((1 + len(args)) << 16) | op)
            words.extend(args)
        return struct.pack(f"<{len(words)}I", *words)


def _has_candidates(words):
    """Scan headers until a candidate is found, or every span is validated."""
    end = len(words)
    at = 5
    extract = rebuild = bitcast = False
    while at < end:
        header = words[at]
        count = header >> 16
        next_at = at + count
        if not count or next_at > end:
            raise NotCoherent(f"malformed instruction at word {at}")
        op = header & 0xFFFF
        if op == MMA:
            return True
        if op == EXTRACT:
            if rebuild:
                return True
            extract = True
        elif op in (CONSTRUCT, INSERT):
            if extract:
                return True
            rebuild = True
        elif op == BITCAST:
            if bitcast:
                return True
            bitcast = True
        at = next_at
    return False


def rewrite(data):
    if len(data) < 20 or len(data) % 4 or int.from_bytes(data[:4], "little") != MAGIC:
        raise NotCoherent("not a little-endian SPIR-V module")
    words = struct.unpack(f"<{len(data) // 4}I", data)
    if not _has_candidates(words):
        return data, Counts()
    code = [(op, operands) for _, op, operands in instructions(words)]
    module = Module(words[:5], code)
    module.optimize()
    return (module.encode() if module.counts.instructions_removed else data), module.counts


if __name__ == "__main__":
    path = Path(sys.argv[1])
    try:
        data, counts = rewrite(path.read_bytes())
    except NotCoherent as e:
        # the peephole is an optimiser, not the validator: a module it cannot
        # parse passes through unchanged for spirv-val to judge and record
        print(json.dumps({**vars(Counts()), "skipped": str(e)}, sort_keys=True))
        sys.exit(0)
    if counts.instructions_removed:
        path.write_bytes(data)
    print(json.dumps(vars(counts), sort_keys=True))
