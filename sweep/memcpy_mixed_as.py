#!/usr/bin/env python3
"""Expand llvm.memcpy calls whose two pointer operands live in different address spaces.

clspv's ReplaceLLVMIntrinsicsPass lowers a memcpy to element load/stores only when it can
infer one element type for both sides; a copy between distinct address spaces (private
alloca <- global buffer, the shape SROA leaves behind after inlining a device-side struct
assignment) survives that pass and hits clspv's "Unexpected instruction" abort. The copies
this sweep produces are small fixed-size struct/record copies, so a byte-wise expansion is
exact and cheap: every source byte is loaded first, then stored (loads up front keep the
expansion correct even if the operands overlap; the signature says noalias, but the cost is
trivial at these sizes). Same-address-space memcpys are left for clspv, which lowers them
to OpCopyMemory itself.

--ptr-copies (physical-storage-buffer mode): a copy whose size is a whole number of
pointers carries pointer values - raw device addresses, e.g. a Metal `device const
ExpertPtrs*` table row. Those are expanded as pointer loads/stores instead of bytes: the
loaded value is a `ptr addrspace(1)` (the address the bytes encode), which is exactly what
a 64-bit physical-pointer module wants, and it is the only shape clspv's pointer-bitcast
pass can rewrite without reassembling a pointer from bytes. Requires a 64-bit module
(pointer size read from the datalayout); a mixed-size copy still falls back to bytes.

Runs as a text pass between the clang/opt front end and clspv. Whole-word, nonvolatile
copies may use i16/i32 only when the existing uses of both addresses prove the same
integer element type. Opaque, aggregate, mixed-type and volatile copies retain the
byte expansion. A copy bigger than MAX_BYTES is left for clspv as before.

Usage: memcpy_mixed_as.py [--ptr-copies] FILE.ll
"""
import pathlib
import re
import sys
from collections import Counter, defaultdict

CALL = re.compile(
    r"^(\s*)(?:tail )?call void @llvm\.memcpy\.[\w.]+\("
    r"(?P<args>.*)\)"
    r"(?P<md>, ![\w. !<>{}]+)?$"
)
PTR = re.compile(r"^ptr(?: addrspace\((\d+)\))?(?: align (\d+))?(?: (?P<val>%[\w.]+|null))?$")
# Keep the original expansion budget, including for volatile byte copies.
MAX_BYTES = 1 << 16
MCP_NAME = re.compile(r"%mcp(\d+)")
LOCAL = r"%[-\w.$]+"
WORD_PTR = rf"ptr(?: addrspace\(\d+\))? ({LOCAL})"
WORD_ARG = re.compile(
    rf"\bptr(?: addrspace\(\d+\))?"
    rf"(?: (?:noalias|nocapture|noundef|nonnull|readonly|writeonly|readnone|"
    rf"captures\(none\)|align \d+|dereferenceable(?:_or_null)?\(\d+\)))* ({LOCAL})(?=,|\))")
WORD_ALLOCA = re.compile(rf"({LOCAL}) = alloca (i16|i32)(?=,|$)")
WORD_GEP = re.compile(rf"({LOCAL}) = getelementptr (?:(?:inbounds|nuw|nusw) )*(i16|i32), {WORD_PTR}, i(?:32|64) ")
WORD_LOAD = re.compile(rf"{LOCAL} = load (?:volatile )?(i16|i32), {WORD_PTR}(?=,|$)")
WORD_STORE = re.compile(rf"store (?:volatile )?(i16|i32) [^,]+, {WORD_PTR}(?=,|$)")


def die(msg):
    sys.exit("memcpy_mixed_as: " + msg)


def pointer_size(txt):
    # spir64 modules carry 8-byte addresses; the 32-bit default keeps the byte
    # expansion. The triple is "spir64-unknown-unknown", not a bare "spir64" -
    # matching the quote after "spir64" never hit, so 64-bit modules got 4.
    if re.search(r'^target triple = "spir64', txt, re.M):
        return 8
    return 4


def split_args(text):
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch in "(<":
            depth += 1
        elif ch in ")>":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def parse_ptr(arg):
    m = PTR.match(arg)
    if not m:
        return None
    return (int(m.group(1) or 0), int(m.group(2) or 0), m.group("val"))


def integer_views(lines):
    """Find consistent i16/i32 pointer components, local to one function.

    Alignment says nothing about clspv's inferred element type. Count only
    modeled pointer uses; a struct GEP, reinterpretation, escaped pointer, or
    unknown definition/use disqualifies its entire connected component.
    """
    text = "".join(lines)
    if '@llvm.memcpy.' not in text or '%"' in text:
        return {}
    seen = Counter(re.findall(LOCAL, text))
    accounted = Counter(m[1] for m in WORD_ARG.finditer(lines[0]))
    aliases, kinds, copies = defaultdict(set), defaultdict(set), defaultdict(set)
    for i, line in enumerate(lines[1:], 1):
        line = line.strip()
        if m := WORD_GEP.match(line):
            ptr, kind, base = m.groups()
            aliases[ptr].add(base)
            aliases[base].add(ptr)
            kinds[ptr].add(kind)
            accounted.update((ptr, base))
        elif m := WORD_ALLOCA.match(line):
            ptr, kind = m.groups()
            kinds[ptr].add(kind)
            accounted[ptr] += 1
        elif m := (WORD_LOAD.match(line) or WORD_STORE.match(line)):
            kind, ptr = m.groups()
            kinds[ptr].add(kind)
            accounted[ptr] += 1
        elif m := CALL.match(line):
            args = split_args(m["args"])
            if len(args) == 4 and args[3] == "i1 false":
                dst, src = map(parse_ptr, args[:2])
                if dst and src and dst[0] != src[0] and all(p[2] and p[2] != "null" for p in (dst, src)):
                    for ptr in (dst[2], src[2]):
                        accounted[ptr] += 1
                        copies[ptr].add(i)

    result, visited = {}, set()
    for ptr in copies:
        if ptr in visited:
            continue
        component = [ptr]
        visited.add(ptr)
        for member in component:
            for alias in aliases[member] - visited:
                visited.add(alias)
                component.append(alias)
        types = set().union(*(kinds[p] for p in component))
        sites = set().union(*(copies.get(p, ()) for p in component))
        if len(types) == 1 and len(sites) == 1 and all(accounted[p] == seen[p] for p in component):
            kind = types.pop()
            result.update(dict.fromkeys(component, kind))
    return result


def copy_lane(size, src, dst, vol, views):
    """Choose one compatible type for the whole copy; never mix word tails."""
    kind = views.get(src[2])
    if not vol and kind is not None and kind == views.get(dst[2]):
        width = {"i16": 2, "i32": 4}[kind]
        if size % width == 0 and min(src[1], dst[1]) >= width:
            return width, kind
    return 1, "i8"


def expand(txt, ptr_mode):
    """The module text with its mixed-address-space memcpys expanded -> (text, whether any was)."""
    psize = pointer_size(txt) if ptr_mode else 0
    lines = txt.splitlines(keepends=True)

    out = []
    changed = False
    # a module can already carry %mcpN names (an earlier pass or a hand-edited file):
    # reusing one would define it twice
    seq = max((int(n) for n in MCP_NAME.findall(txt)), default=0)
    views = {}
    for i, line in enumerate(lines):
        if line.startswith("define "):
            end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == "}"), len(lines))
            views = integer_views(lines[i:end])
        elif line.strip() == "}":
            views = {}
        m = CALL.match(line)
        if not m:
            out.append(line)
            continue
        cargs = split_args(m.group("args"))
        if len(cargs) != 4:
            out.append(line)
            continue
        dst, src = parse_ptr(cargs[0]), parse_ptr(cargs[1])
        size_m = re.fullmatch(r"i32 (\d+)", cargs[2]) or re.fullmatch(r"i64 (\d+)", cargs[2])
        # the flag is spelled `i1 true`: comparing the whole operand with
        # "true" never matched, so every volatile copy expanded to plain
        # accesses and lost the qualifier that keeps them from folding
        vol = cargs[3].strip() == "i1 true"
        if not dst or not src or not size_m or dst[2] is None or src[2] is None:
            out.append(line)
            continue
        if dst[0] == src[0]:
            out.append(line)  # same address space: clspv lowers this itself
            continue
        size = int(size_m.group(1))
        indent = m.group(1)
        if size > MAX_BYTES:
            out.append(line)
            continue
        changed = True
        if size == 0:
            continue  # drop the no-op copy
        vop = "volatile " if vol else ""
        if psize and size % psize == 0:
            # pointer copies: one typed load/store pair per pointer-sized chunk. A side
            # claims no more alignment than the call declared for it (an operand with no
            # align attribute promises 1): pointer bytes copied out of a packed or char
            # field are not an 8-byte-aligned access.
            sal = min(psize, src[1]) if src[1] else 1
            dal = min(psize, dst[1]) if dst[1] else 1
            for k in range(size // psize):
                seq += 1
                if k == 0:
                    sptr = src[2]
                    dptr = dst[2]
                else:
                    out.append(f"{indent}%mcp{seq}g = getelementptr i8, ptr addrspace({src[0]}) {src[2]}, i64 {k * psize}\n")
                    sptr = f"%mcp{seq}g"
                    seq += 1
                    out.append(f"{indent}%mcp{seq}g = getelementptr i8, ptr addrspace({dst[0]}) {dst[2]}, i64 {k * psize}\n")
                    dptr = f"%mcp{seq}g"
                seq += 1
                out.append(f"{indent}%mcp{seq} = load {vop}ptr addrspace(1), ptr addrspace({src[0]}) {sptr}, align {sal}\n")
                out.append(f"{indent}store {vop}ptr addrspace(1) %mcp{seq}, ptr addrspace({dst[0]}) {dptr}, align {dal}\n")
            continue
        # Keep GEPs in the same element type as their loads and stores.
        width, ty = copy_lane(size, src, dst, vol, views)
        names = []
        for idx in range(size // width):
            if idx == 0:
                sptr = src[2]
            else:
                seq += 1
                out.append(f"{indent}%mcp{seq}g = getelementptr {ty}, ptr addrspace({src[0]}) {src[2]}, i64 {idx}\n")
                sptr = f"%mcp{seq}g"
            seq += 1
            out.append(f"{indent}%mcp{seq} = load {vop}{ty}, ptr addrspace({src[0]}) {sptr}, align {width}\n")
            names.append(f"%mcp{seq}")
        # then the stores, in offset order
        for idx, val in enumerate(names):
            if idx == 0:
                dptr = dst[2]
            else:
                seq += 1
                out.append(f"{indent}%mcp{seq}g = getelementptr {ty}, ptr addrspace({dst[0]}) {dst[2]}, i64 {idx}\n")
                dptr = f"%mcp{seq}g"
            out.append(f"{indent}store {vop}{ty} {val}, ptr addrspace({dst[0]}) {dptr}, align {width}\n")

    return "".join(out), changed


def main():
    args = [a for a in sys.argv[1:]]
    ptr_mode = "--ptr-copies" in args
    args = [a for a in args if a != "--ptr-copies"]
    if len(args) != 1:
        die("usage: memcpy_mixed_as.py [--ptr-copies] FILE.ll")
    path = pathlib.Path(args[0])
    new, changed = expand(path.read_text(), ptr_mode)
    if changed:
        path.write_text(new)
        print(f"memcpy_mixed_as: expanded mixed-address-space memcpy calls in {path}")
    else:
        print("memcpy_mixed_as: no mixed-address-space memcpy calls")


if __name__ == "__main__":
    main()
