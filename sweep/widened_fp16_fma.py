#!/usr/bin/env python3
"""Contract FP32 accumulation over products of widened, finite FP16 inputs.

The binary16 product is exact and normal in binary32 (or signed zero).
A recurrence rooted at +0 or widened halves stays on the 2^-48 lattice;
each step adds at most 2^32 in magnitude, so FP32 rounding cannot walk it
past 2^57. Fused or separate implementations of fmuladd agree on this
finite domain without relying on FP32 denormals or changing the fold order.
"""

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ID = r"%[-a-zA-Z0-9_.$]+"
F32 = r"(?:float|<[234] x float>)"
F16 = r"(?:half|<[234] x half>)"
ZERO = r"(?:0\.0+e\+00|zeroinitializer)"
VALUE = rf"(?:{ID}|{ZERO})"
DEF = rf"\s*({ID}) = "
FUNCTION = re.compile(r"^define\b[^\n]*\{\n.*?^}", re.M | re.S)
EXTEND = re.compile(DEF + rf"fpext ({F16}) {ID} to ({F32})")
EXTRACT = re.compile(DEF + rf"extractelement (<[234] x float>) ({ID}), i(?:32|64) [0-3]")
BINARY = re.compile(DEF + rf"(fmul|fadd) ({F32}) ({VALUE}), ({VALUE})")
PHI_IN = rf"\[\s*{VALUE},\s*{ID}\s*\]"
PHI = re.compile(DEF + rf"phi ({F32}) ({PHI_IN}(?:, {PHI_IN})*)")
INCOMING = re.compile(rf"\[\s*({VALUE}),\s*{ID}\s*\]")


def _zero(value):
    return re.fullmatch(ZERO, value) is not None


def _transform(body):
    lines = body.splitlines(keepends=True)
    widening, extracts, binary, phis = {}, {}, {}, {}
    for i, line in enumerate(lines):
        line = line.rstrip("\r\n")
        if m := EXTEND.fullmatch(line):
            dst, narrow, wide = m.groups()
            if narrow.replace("half", "float") == wide:
                widening[dst] = wide
        elif m := EXTRACT.fullmatch(line):
            dst, wide, vec = m.groups()
            extracts[dst] = wide, vec
        elif m := BINARY.fullmatch(line):
            dst, op, ty, a, b = m.groups()
            binary[dst] = (i, op, ty, a, b)
        elif m := PHI.fullmatch(line):
            dst, _, incoming = m.groups()
            phis[dst] = tuple(INCOMING.findall(incoming))
    for dst, (ty, vec) in extracts.items():
        if widening.get(vec) == ty:
            widening[dst] = "float"
    products = {dst for dst, (_, op, ty, a, b) in binary.items()
                if op == "fmul" and widening.get(a) == widening.get(b) == ty}

    # An add taking exactly one step from a valid accumulator, or a merge
    # of valid incoming accumulators. Prune invalid inputs through the graph
    # rather than assuming loop-carried PHIs are either safe or unsafe.
    deps = dict(phis)
    for dst, (_, op, _, a, b) in binary.items():
        if op == "fadd" and (a in products or b in products):
            deps[dst] = (b if a in products else a,)
    valid = products | deps.keys() | widening.keys()
    users = defaultdict(list)
    for dst, sources in deps.items():
        for source in sources:
            if not _zero(source):
                users[source].append(dst)
    invalid = [source for source in users if source not in valid]
    for source in invalid:
        for user in users[source]:
            if user in valid:
                valid.remove(user)
                invalid.append(user)

    uses = Counter(re.findall(ID, body))
    count, types = 0, set()
    for dst, (i, op, ty, a, b) in binary.items():
        if op != "fadd" or dst not in valid:
            continue
        for term, accum in ((a, b), (b, a)):
            if term not in products or uses[term] != 2 or not (_zero(accum) or accum in valid):
                continue
            _, _, _, x, y = binary[term]
            intrinsic = _intrinsic(ty)
            indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
            lines[i] = f"{indent}{dst} = call {ty} @{intrinsic}({ty} {x}, {ty} {y}, {ty} {accum})\n"
            # Leave the dead definition for LLVM DCE, which renumbers all
            # unnamed values, labels and uses consistently.
            count += 1
            types.add(ty)
            break
    return "".join(lines), count, types


def _intrinsic(ty):
    return "llvm.fmuladd." + ("f32" if ty == "float" else f"v{ty[1]}f32")


def fold(text):
    if re.search(r"\bstrictfp\b", text) or "fpext " not in text or "fmul " not in text:
        return text, 0
    types, count = set(), 0

    def fn(match):
        nonlocal count
        body, n, used_types = _transform(match[0])
        types.update(used_types)
        count += n
        return body

    text = FUNCTION.sub(fn, text)
    for ty in sorted(types):
        name = _intrinsic(ty)
        if not re.search(rf"^declare\b[^\n]*@{re.escape(name)}\(", text, re.M):
            text += f"\ndeclare {ty} @{name}({ty}, {ty}, {ty})\n"
    return text, count


if __name__ == "__main__":
    path = Path(sys.argv[1])
    rewritten, count = fold(path.read_text())
    if count:
        path.write_text(rewritten)
    print(count)
