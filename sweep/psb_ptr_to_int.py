#!/usr/bin/env python3
"""Convert pointer-typed memory accesses to 64-bit integer accesses (PSB mode).

clspv's producer has no codegen for pointer-typed storage or for aggregate types
with pointer members: the LoadInst/StoreInst handlers reach getSPIRVType on the
pointer result type, and a getelementptr whose source element type is a struct
with pointer members makes getSPIRVPointerType infer that struct as the pointee
data type, so getSPIRVType recurses into the pointer member - an upstream
unreachable (compiled out in Release, leaving a segfault). What the PSB address
model wants anyway is the bits: the table rows of the kimi/experts kernels hold
raw device addresses, and the producer emits OpConvertUToPtr/OpConvertPtrToU at
the SSA edges (which is why a module whose table GEP is already i64-typed
compiles and validates).

Two rewrites, in place:

1. GEPs whose source element type transitively contains a pointer become byte
   GEPs (the shape clspv handles natively); the byte offset is computed from the
   module's own type definitions:

     %r = getelementptr inbounds nuw %struct.ExpertPtrs, ptr addrspace(1) %b, i64 %i
       ->  %psbg1 = mul i64 %i, 48
           %r = getelementptr i8, ptr addrspace(1) %b, i64 %psbg1

   Only the address arithmetic changes representation; the address produced is
   the same. Types without a pointer are left alone, and a type the layout
   calculator cannot model leaves its GEPs untouched for clspv to fail loudly.

2. Every remaining `load ptr addrspace(1)` / `store ptr addrspace(1)` becomes an
   i64 access, keeping the loaded value's name on the inttoptr:

     %r = load ptr addrspace(1), ptr addrspace(N) %p   ->  %psbl1 = load i64, ... %p
                                                           %r = inttoptr i64 %psbl1 to ptr addrspace(1)
     store ptr addrspace(1) %v, ptr addrspace(N) %p    ->  %psbs1 = ptrtoint ptr addrspace(1) %v to i64
                                                           store i64 %psbs1, ... %p

Only addrspace(1) values are rewritten; anything else (a pointer of another
address space in memory) is left untouched for clspv, which then fails the
module visibly. Run last in the PSB prep, after psb_promote_ptr_arrays.py
demoted the pointer arrays.

Usage: psb_ptr_to_int.py FILE.ll (in place; a module without the shapes is a no-op)
"""
import pathlib
import re
import sys

LOAD = re.compile(
    r"^(\s*)(%[\w.]+) = load ptr addrspace\(1\), (ptr(?: addrspace\(\d+\))?) (%[\w.]+), align (\d+)\s*$"
)
STORE = re.compile(
    r"^(\s*)store ptr addrspace\(1\) (%[\w.]+|null), (ptr(?: addrspace\(\d+\))?) (%[\w.]+), align (\d+)\s*$"
)
TYPEDEF = re.compile(r"^%([\w.]+) = type (.+?)\s*$")
GEP = re.compile(
    r"^(\s*)(%[\w.]+) = getelementptr ((?:(?:inbounds|nuw|inrange)\s+)*)([^,]+?), "
    r"(ptr(?: addrspace\(\d+\))?) (%[\w.]+)((?:, i\d+ (?:%[\w.]+|\d+))*)\s*$"
)

PRIMS = {"void": (0, 1), "half": (2, 2), "bfloat": (2, 2), "float": (4, 4), "double": (8, 8)}
# LLVM's built-in ABI table; SPIR64 normally overrides i64's ABI to 8 bytes.
LLVM_INTEGER_ABI = ((1, 1), (8, 1), (16, 2), (32, 4), (64, 4))
SPIR64_INTEGER_ABI = (*LLVM_INTEGER_ABI[:-1], (64, 8))


def abi_alignments(text):
    """Sorted integer ABI alignments and exact-width vector overrides, in bytes."""
    integers = dict(LLVM_INTEGER_ABI)
    vectors = {}
    match = re.search(r'^target datalayout = "([^"]*)"\s*$', text, re.M)
    for item in match[1].split("-") if match else ():
        if spec := re.fullmatch(r"([iv])(\d+):(\d+)(?::\d+)?", item):
            kind, width, bits = spec[1], int(spec[2]), int(spec[3])
            if width == 0 or bits < 8 or bits & (bits - 1):
                raise ValueError(f"invalid LLVM datalayout {kind} alignment: {item}")
            table = integers if kind == "i" else vectors
            table[width] = bits // 8
    return tuple(sorted(integers.items())), vectors


def split_top(body):
    """Split a comma-separated type list at the top nesting level."""
    parts, depth, cur = [], 0, ""
    for ch in body:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        if ch == "," and depth == 0:
            if cur.strip():
                parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def deref(name, types):
    m = re.fullmatch(r"%([\w.]+)", name.strip())
    if not m or m.group(1) not in types:
        return None
    return types[m.group(1)]


def align_up(size, align):
    return -(-size // align) * align


def layout(ty, types, integer_abi=SPIR64_INTEGER_ABI, vector_abi=None):
    """(size in bytes, alignment) for a type string, or None if unmodellable."""
    ty = ty.strip()
    if re.fullmatch(r"ptr(?: addrspace\(\d+\))?", ty):
        return (8, 8)  # spir64 PSB modules only: 64-bit pointers
    if ty in PRIMS:
        return PRIMS[ty]
    if m := re.fullmatch(r"i(\d+)", ty):
        bits = int(m.group(1))
        if bits != 1 and (bits == 0 or bits % 8):
            return None
        # LLVM chooses the smallest listed width >= this one, or the largest
        # entry if this type is wider than all entries. Preferred alignment
        # does not enter the GEP layout.
        align = next((abi for width, abi in integer_abi if width >= bits), integer_abi[-1][1])
        return ((bits + 7) // 8, align)
    if body := deref(ty, types):
        return layout(body, types, integer_abi, vector_abi)
    if m := re.fullmatch(r"\[(\d+) x (.+)\]", ty):
        n, elem = int(m.group(1)), m.group(2)
        e = layout(elem, types, integer_abi, vector_abi)
        if not e:
            return None
        stride = align_up(*e)
        return (n * stride, e[1])
    if m := re.fullmatch(r"<(\d+) x (.+)>", ty):
        n, elem = int(m.group(1)), m.group(2).strip()
        e = layout(elem, types, integer_abi, vector_abi)
        if not e or not n or not e[0]:
            return None
        # v<bits> describes the unpadded bit width, not the allocation size.
        # In particular, lanes of <N x i1> are packed into N bits.
        bits = n * (1 if elem == "i1" else 8 * e[0])
        store_size = (bits + 7) // 8
        align = vector_abi.get(bits) if vector_abi is not None else None
        if align is None:
            align = 1 << (store_size - 1).bit_length()
            if align > 128:
                return None  # outside the vector widths this pass models by default
        return (align_up(store_size, align), align)
    if ty.startswith("{") and ty.endswith("}"):
        off, align = 0, 1
        for mem in split_top(ty[1:-1]):
            ml = layout(mem, types, integer_abi, vector_abi)
            if not ml:
                return None
            align = max(align, ml[1])
            # A member consumes its allocation size, including tail padding.
            off = align_up(off, ml[1]) + align_up(*ml)
        return (align_up(off, align), align)
    return None


def contains_ptr(ty, types, seen=frozenset()):
    ty = ty.strip()
    if re.fullmatch(r"ptr(?: addrspace\(\d+\))?", ty):
        return True
    if ty in seen:
        return False
    if body := deref(ty, types):
        return contains_ptr(body, types, seen | {ty})
    if m := re.fullmatch(r"[\[<](\d+) x (.+)[\]>]", ty):
        return contains_ptr(m.group(2), types, seen | {ty})
    if ty.startswith("{") and ty.endswith("}"):
        return any(contains_ptr(mem, types, seen | {ty}) for mem in split_top(ty[1:-1]))
    return False


def gep_offset(src_ty, idxs, types, integer_abi=SPIR64_INTEGER_ABI, vector_abi=None):
    """(literal byte offset, [(operand, index type, byte stride)]) or None.

    LLVM GEP walk: the first index steps whole objects of the source element
    type, every later index steps members (struct) or elements (array/vector).
    """
    whole = layout(src_ty, types, integer_abi, vector_abi)
    if not whole:
        return None
    off, ssa, cur = 0, [], src_ty
    for pos, (ity, iop) in enumerate(idxs):
        if pos == 0:
            stride = whole[0]
        else:
            cur = cur.strip()
            if body := deref(cur, types):
                cur = body
            if cur.startswith("{") and cur.endswith("}"):
                if not re.fullmatch(r"\d+", iop):
                    return None  # dynamic struct member index
                members = split_top(cur[1:-1])
                j = int(iop)
                if not 0 <= j < len(members):
                    return None  # a member index outside the struct is not for us to model
                acc = 0
                for mem in members[:j]:
                    ml = layout(mem, types, integer_abi, vector_abi)
                    if not ml:
                        return None
                    acc = align_up(acc, ml[1]) + align_up(*ml)
                jl = layout(members[j], types, integer_abi, vector_abi)
                if not jl:
                    return None
                # member j starts at its own alignment after the last member's
                # end, not at that end: {i8, i32} member 1 is at 4, not 1
                off += align_up(acc, jl[1])
                cur = members[j]
                continue
            m = re.fullmatch(r"\[(\d+) x (.+)\]", cur)
            v = re.fullmatch(r"<(\d+) x (.+)>", cur)
            if not m and not v:
                return None
            cur = (m or v).group(2).strip()
            el = layout(cur, types, integer_abi, vector_abi)
            if not el or (v and cur == "i1"):
                return None   # packed vector lanes are not byte-addressable
            # Array elements consume their allocation size. Within a vector,
            # lanes are adjacent and have no individual ABI padding.
            stride = el[0] if v else align_up(*el)
        if re.fullmatch(r"\d+", iop):
            # An index operand is signed at its own width; LLVM accepts a
            # literal spelled up to 2**width - 1, so i8 255 and
            # i64 18446744073709551615 are -1, not a large positive offset.
            w = int(ity[1:])
            v = int(iop)
            if w < 1 or v >= 1 << w:
                return None  # a literal that does not fit its index type
            if v >= 1 << (w - 1):
                v -= 1 << w
            off += v * stride
        else:
            ssa.append((iop, ity, stride))
    # Index arithmetic is mod 2**64 on this layout; a literal emitted beyond
    # the signed i64 range is malformed, so spell the offset two's-complement.
    off = ((off + (1 << 63)) % (1 << 64)) - (1 << 63)
    return (off, [(name, ty, stride % (1 << 64)) for name, ty, stride in ssa])


def flatten_geps(lines, types):
    integer_abi, vector_abi = abi_alignments("".join(lines))
    out, changed, seq = [], 0, 0
    for line in lines:
        m = GEP.match(line)
        if m and contains_ptr(m.group(4), types):
            indent, dst, _flags, src_ty, pty, base, idxtail = m.groups()
            pairs = []
            for part in split_top(idxtail) if idxtail else []:
                ity, _, iop = part.partition(" ")
                pairs.append((ity, iop))
            if all(
                re.fullmatch(r"i\d+", a) and re.fullmatch(r"%[\w.]+|\d+", b)
                for a, b in pairs
            ):
                r = gep_offset(src_ty, pairs, types, integer_abi, vector_abi)
                if r is not None:
                    off, ssa = r
                    total = None
                    for name, ity, stride in ssa:
                        # The index rides at i64: narrower operands sign-extend,
                        # wider ones (i128 and up are legal GEP index types)
                        # truncate — sext to a narrower type is malformed IR.
                        w = int(ity[1:])
                        if w != 64:
                            seq += 1
                            op = "sext" if w < 64 else "trunc"
                            out.append(f"{indent}%psbg{seq} = {op} {ity} {name} to i64\n")
                            name = f"%psbg{seq}"
                        seq += 1
                        v = f"%psbg{seq}"
                        lit = stride - (1 << 64) if stride >= 1 << 63 else stride
                        out.append(f"{indent}{v} = mul i64 {name}, {lit}\n")
                        if total is None:
                            total = v
                        else:
                            seq += 1
                            out.append(f"{indent}%psbg{seq} = add i64 {total}, {v}\n")
                            total = f"%psbg{seq}"
                    if total is None:
                        total = str(off)
                    elif off:
                        seq += 1
                        out.append(f"{indent}%psbg{seq} = add i64 {total}, {off}\n")
                        total = f"%psbg{seq}"
                    out.append(f"{indent}{dst} = getelementptr i8, {pty} {base}, i64 {total}\n")
                    changed += 1
                    continue
        out.append(line)
    return out, changed


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: psb_ptr_to_int.py FILE.ll")
    path = pathlib.Path(sys.argv[1])
    lines = path.read_text().splitlines(keepends=True)
    types = {}
    for line in lines:
        if m := TYPEDEF.match(line):
            types[m.group(1)] = m.group(2)
    out = []
    changed = 0
    seq = 0
    for line in lines:
        m = LOAD.match(line)
        if m:
            indent, dst, pty, ptr, align = m.groups()
            seq += 1
            out.append(f"{indent}%psbl{seq} = load i64, {pty} {ptr}, align {align}\n")
            out.append(f"{indent}{dst} = inttoptr i64 %psbl{seq} to ptr addrspace(1)\n")
            changed += 1
            continue
        m = STORE.match(line)
        if m:
            indent, val, pty, ptr, align = m.groups()
            if val == "null":
                out.append(f"{indent}store i64 0, {pty} {ptr}, align {align}\n")
            else:
                seq += 1
                out.append(f"{indent}%psbs{seq} = ptrtoint ptr addrspace(1) {val} to i64\n")
                out.append(f"{indent}store i64 %psbs{seq}, {pty} {ptr}, align {align}\n")
            changed += 1
            continue
        out.append(line)
    out, geps = flatten_geps(out, types)
    if changed or geps:
        path.write_text("".join(out))
        print(f"psb_ptr_to_int: rewrote {changed + geps} pointer accesses "
              f"({geps} pointer GEPs flattened) in {path}")
    else:
        print("psb_ptr_to_int: no pointer-typed loads or stores")


if __name__ == "__main__":
    main()
