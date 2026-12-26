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

Runs as a text pass between the clang/opt front end and clspv; a module without a
mixed-address-space memcpy is a no-op. A copy is expanded one byte (or one pointer) per
instruction, so a copy bigger than MAX_BYTES is left for clspv rather than spelled out a
byte at a time: the sweep's copies are struct and record moves, and a giant copy is the
driver's "Unexpected instruction" report either way, not a billion-line file.

Usage: memcpy_mixed_as.py [--ptr-copies] FILE.ll
"""
import pathlib
import re
import sys

CALL = re.compile(
    r"^(\s*)(?:tail )?call void @llvm\.memcpy\.[\w.]+\("
    r"(?P<args>.*)\)"
    r"(?P<md>, ![\w. !<>{}]+)?$"
)
PTR = re.compile(r"^ptr(?: addrspace\((\d+)\))?(?: align (\d+))?(?: (?P<val>%[\w.]+|null))?$")
# the expansion is one instruction per copied byte; the sweep's struct copies are well under this
MAX_BYTES = 1 << 16
# Volatile copies spell out one access per chunk that clspv must keep
# (unfoldable), so their expansion budget is deliberately tight — the
# sweep's struct/record copies are all far below it.
VOLATILE_MAX_BYTES = 512
MCP_NAME = re.compile(r"%mcp(\d+)")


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


def copy_chunks(size, src_align, dst_align):
    """Partition `size` bytes into `(offset, width, llvm_ty, align)` tuples.

    Widens aligned copies to native 32-bit `i32` words (or 16-bit `i16` words)
    instead of byte-by-byte `i8` loops, cutting IR/SPIR-V memory ops by up to
    4x and avoiding subword 8-bit storage emulation on Vulkan/Honeykrisp.
    Never claims more alignment than the lesser of both operands' declared
    alignments (an omitted align attribute promises 1)."""
    sal = src_align if src_align else 1
    dal = dst_align if dst_align else 1
    chunks = []
    off = 0
    rem = size
    while rem > 0:
        if rem >= 4 and (sal & 3) == 0 and (dal & 3) == 0 and (off & 3) == 0:
            w, ty = 4, "i32"
        elif rem >= 2 and (sal & 1) == 0 and (dal & 1) == 0 and (off & 1) == 0:
            w, ty = 2, "i16"
        else:
            w, ty = 1, "i8"
        chunks.append((off, w, ty, w))
        off += w
        rem -= w
    return chunks


def expand(txt, ptr_mode):
    """The module text with its mixed-address-space memcpys expanded -> (text, whether any was)."""
    psize = pointer_size(txt) if ptr_mode else 0
    lines = txt.splitlines(keepends=True)

    out = []
    changed = False
    # a module can already carry %mcpN names (an earlier pass or a hand-edited file):
    # reusing one would define it twice
    seq = max((int(n) for n in MCP_NAME.findall(txt)), default=0)
    for line in lines:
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
        if vol and size > VOLATILE_MAX_BYTES:
            # A volatile access cannot be folded, so clspv keeps every spelled
            # load/store. The sweep regression hit a kernel whose large volatile
            # copy blew up SPIRVProducer when spelled out; volatile copies past
            # this budget stay on the intrinsic for clspv's own lowering.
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
        # loads first: widest aligned word per chunk, in offset order
        chunks = copy_chunks(size, src[1], dst[1])
        names = []
        for off, _w, ty, al in chunks:
            if off == 0:
                sptr = src[2]
            else:
                seq += 1
                out.append(f"{indent}%mcp{seq}g = getelementptr i8, ptr addrspace({src[0]}) {src[2]}, i64 {off}\n")
                sptr = f"%mcp{seq}g"
            seq += 1
            out.append(f"{indent}%mcp{seq} = load {vop}{ty}, ptr addrspace({src[0]}) {sptr}, align {al}\n")
            names.append(f"%mcp{seq}")
        # then the stores, in offset order
        for (off, _w, ty, al), val in zip(chunks, names):
            if off == 0:
                dptr = dst[2]
            else:
                seq += 1
                out.append(f"{indent}%mcp{seq}g = getelementptr i8, ptr addrspace({dst[0]}) {dst[2]}, i64 {off}\n")
                dptr = f"%mcp{seq}g"
            out.append(f"{indent}store {vop}{ty} {val}, ptr addrspace({dst[0]}) {dptr}, align {al}\n")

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
