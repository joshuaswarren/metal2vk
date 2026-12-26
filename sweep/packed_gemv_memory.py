"""Coalesce aligned sub-dword storage-buffer accesses before clspv.

The useful case is a uint-backed quantized weight buffer: a thread reads a
word as four i8 payloads (Q8) or two i16 nibble packs (Q4). A whole aligned
word becomes one <4 x i8> or <2 x i16> load/store. No overfetch, read/modify/
write, or change to the buffer's byte layout. Keep vector elements separate
in SSA so an undefined lane doesn't poison the other lanes via an i32 OR.

Only rewrite a kernel argument when *all* of its accesses can use the same
vector view: mixing typed and scalar GEPs would make clspv split the access
again or infer incompatible pointees. Restrict this text pass to simple i32
index expressions in little-endian SPIR32, and group within a basic block
without crossing other accesses, fences, calls, or control flow. LLVM's
MemorySSA LICM can then hoist invariant loads after the rewrite; this pass
does not assume distinct kernel descriptors are non-aliasing or speculate a
load out of a loop that might not execute.
"""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from pointer_phi_to_index import pointer_index_widths
from psb_ptr_to_int import abi_alignments, align_up, layout, signed_at_width

# Keep typed vector GEPs: InstCombine can undo them in byte-address idioms.
CLEANUP_PASSES = "function(dce,early-cse,loop-simplify,lcssa,loop-mssa(licm),dce)"

SSA = r"%[-\w.$]+"
VALUE = rf"(?:{SSA}|-?\d+)"
FLAGS = r"(?:(?:inbounds|nuw|nusw|nsw) )*"
PTR = "ptr addrspace(1)"
SSA_RE = re.compile(SSA)
# The type ends in ')', so a word boundary cannot match its following space.
ARG = re.compile(rf"{re.escape(PTR)}(?=\s)([^,%]*?)({SSA})(?=\s*[,)])")
DEF = re.compile(rf"({SSA}) = (.*)")
GEP = re.compile(rf"getelementptr {FLAGS}(i8|i16|i32), {re.escape(PTR)} ({SSA}), i32 ({VALUE})")
INDEX = re.compile(rf"(shl|mul|add) {FLAGS}i32 ({SSA}), (-?\d+)")
MEM = rf"{re.escape(PTR)} ({SSA}), align (\d+)(?:, !tbaa !\d+)?"
LOAD = re.compile(rf"({SSA}) = load (i8|i16), {MEM}")
STORE = re.compile(rf"store (i8|i16) ({VALUE}), {MEM}")
PURE = re.compile(r"(?:getelementptr|add|sub|mul|and|or|xor|shl|lshr|ashr|"
                  r"zext|sext|trunc|bitcast|icmp|select|extractelement|insertelement|"
                  r"fadd|fsub|fmul|fneg|fpext|sitofp|uitofp)\b")
BYTES = {"i8": 1, "i16": 2, "i32": 4}


@dataclass(frozen=True)
class Address:
    root: str
    terms: tuple[tuple[str, int], ...] = ()
    offset: int = 0

    def gep(self, index, scale):
        name, factor, offset = index
        terms = dict(self.terms)
        if name:
            terms[name] = signed_at_width(terms.get(name, 0) + scale * factor, 32)
        return Address(self.root, tuple(sorted((n, k) for n, k in terms.items() if k)),
                       signed_at_width(self.offset + scale * offset, 32))


@dataclass(frozen=True)
class Access:
    line: int
    value: str
    load: bool
    ty: str
    address: Address

    @property
    def slot(self):
        return self.address.offset % 4 // BYTES[self.ty]

    @property
    def key(self):
        return self.load, self.ty, self.address.root, self.address.terms, self.address.offset // 4


def index_value(token, indices):
    return indices.get(token, (token, 1, 0)) if token.startswith("%") else (None, 0, signed_at_width(int(token), 32))


def find_accesses(lines):
    """Collect accesses and the pointer roots that must retain their scalar view."""
    addresses = {m[2]: Address(m[2]) for m in ARG.finditer(lines[0])
                 if any(int(n) >= 4 for n in re.findall(r"\balign (\d+)\b", m[1]))}
    indices, unsafe, uses, groups, pending = {}, set(), defaultdict(list), [], []
    for i, line in enumerate(lines[1:], 1):
        text = line.split(";", 1)[0].strip()
        if not text:
            continue
        definition = DEF.fullmatch(text)
        dst, rhs = definition.groups() if definition else (None, text)
        allowed = None
        if (m := GEP.fullmatch(rhs)) and m[2] in addresses:
            ty, allowed, idx = m.groups()
            addresses[dst] = addresses[allowed].gep(index_value(idx, indices), BYTES[ty])
        if m := INDEX.fullmatch(rhs):
            op, arg, n = m[1], m[2], int(m[3])
            name, factor, offset = index_value(arg, indices)
            if op == "add":
                indices[dst] = name, factor, signed_at_width(offset + n, 32)
            elif op == "mul" or 0 <= n < 32:
                k = n if op == "mul" else 1 << n
                indices[dst] = name, signed_at_width(factor * k, 32), signed_at_width(offset * k, 32)

        access = None
        if (m := LOAD.fullmatch(text)) and m[3] in addresses:
            value, ty, allowed = m[1], m[2], m[3]
            access = Access(i, value, True, ty, addresses[allowed])
        elif (m := STORE.fullmatch(text)) and m[3] in addresses:
            ty, value, allowed = m[1], m[2], m[3]
            access = Access(i, value, False, ty, addresses[allowed])
        for name in SSA_RE.findall(rhs):
            if name in addresses and name != allowed:
                unsafe.add(addresses[name].root)

        if access:
            a = access.address
            uses[a.root].append(access)
            if any(scale % 4 for _, scale in a.terms) or a.offset % BYTES[access.ty]:
                pending = []
                continue
            if pending and (pending[0].key != access.key or any(p.slot == access.slot for p in pending)):
                pending = []
            pending.append(access)
            if len(pending) == 4 // BYTES[access.ty]:
                groups.append(pending)
                pending = []
        elif not definition or not PURE.match(rhs):
            pending = []

    grouped = Counter(access.address.root for g in groups for access in g)
    eligible = {root for root, accesses in uses.items() if root not in unsafe
                and grouped[root] == len(accesses) and len({a.ty for a in accesses}) == 1}
    return [g for g in groups if g[0].address.root in eligible]


def replace_groups(lines, groups):
    replacements = {}
    used = {int(n) for n in re.findall(r"%m2v\.pack\.(\d+)\.", "".join(lines))}
    seq = 0
    for group in groups:
        first = group[0]
        a, ty = first.address, first.ty
        vec = f"<{4 // BYTES[ty]} x {ty}>"
        while seq in used:
            seq += 1
        prefix = f"%m2v.pack.{seq}"
        seq += 1
        addr = []
        terms = []
        for i, (name, scale) in enumerate(a.terms):
            if scale == 4:
                terms.append(name)
            else:
                step = f"{prefix}.step{i}"
                addr.append(f"  {step} = mul i32 {name}, {scale // 4}\n")
                terms.append(step)
        if a.offset // 4 or not terms:
            terms.append(str(a.offset // 4))
        index = terms[0]
        for i, term in enumerate(terms[1:]):
            total = f"{prefix}.idx{i}"
            addr.append(f"  {total} = add i32 {index}, {term}\n")
            index = total
        if a.terms:
            # Dividing the affine coefficients commutes with summing only
            # modulo 2**30: the original byte index wrapped at i32 before
            # scaling down. Sign-extend the resulting 30-bit word index.
            addr.append(f"  {prefix}.byte = shl i32 {index}, 2\n")
            index = f"{prefix}.word"
            addr.append(f"  {index} = ashr exact i32 {prefix}.byte, 2\n")
        addr.append(f"  {prefix}.p = getelementptr {vec}, {PTR} {a.root}, i32 {index}\n")

        if first.load:
            word = f"{prefix}.v"
            addr.append(f"  {word} = load {vec}, {PTR} {prefix}.p, align 4\n")
            for access in group:
                replacements[access.line] = [f"  {access.value} = extractelement {vec} {word}, i32 {access.slot}\n"]
            replacements[first.line] = addr + replacements[first.line]
        else:
            word = "poison"
            for i, access in enumerate(group):
                replacements[access.line] = []
                next_word = f"{prefix}.v{i}"
                addr.append(f"  {next_word} = insertelement {vec} {word}, {ty} {access.value}, i32 {access.slot}\n")
                word = next_word
            addr.append(f"  store {vec} {word}, {PTR} {prefix}.p, align 4\n")
            replacements[group[-1].line] = addr
    return "".join(part for i, line in enumerate(lines) for part in replacements.get(i, [line]))


def coalesce(text):
    """Return rewritten LLVM IR and the numbers of vector loads and stores."""
    widths = pointer_index_widths(text)
    if (not re.search(r'^target datalayout = "e(?:-|")', text, re.MULTILINE)
            or widths.get(1, widths.get(0)) != 32):
        return text, 0, 0
    abi = abi_alignments(text)
    strides = {**BYTES, "<4 x i8>": 4, "<2 x i16>": 4}
    if any(align_up(*layout(ty, {}, *abi)) != stride for ty, stride in strides.items()):
        return text, 0, 0
    result, loads, stores = [], 0, 0
    for part in re.split(r"(?m)(?=^define\s)", text):
        body, sep, rest = part.partition("\n}\n")
        if not sep or not re.match(r"define\b[^\n]*\bspir_kernel\b", body):
            result.append(part)
            continue
        lines = (body + sep).splitlines(keepends=True)
        groups = find_accesses(lines)
        loads += sum(g[0].load for g in groups)
        stores += sum(not g[0].load for g in groups)
        result.append(replace_groups(lines, groups) + rest if groups else part)
    return "".join(result), loads, stores
