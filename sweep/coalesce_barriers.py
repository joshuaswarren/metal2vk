#!/usr/bin/env python3
"""Remove redundant OpenCL rendezvous from straight-line LLVM shader IR."""
import pathlib
import re
import sys

WORKGROUP = "_Z7barrierj"
SUBGROUP = "_Z17sub_group_barrierj"
BUILTINS = rf"(?:{WORKGROUP}|{SUBGROUP})"
DECL = re.compile(rf"^declare (?:dso_local )?(?:spir_func )?void @({BUILTINS})\(", re.MULTILINE)
CALL = re.compile(
    rf"\s*(?:tail )?call (?:spir_func )?void @({BUILTINS})\(i32 (?:noundef )?([0-3])\)"
    r"(?: #\d+)?(?:, ![\w.]+ !\d+)*\s*"
)
SSA = r'\s*%(?:[-\w.]+|"[^"]+")\s*=\s*'
REGISTER_OP = re.compile(
    SSA + r"(?:add|sub|mul|ashr|lshr|shl|and|or|xor|icmp|fcmp|fadd|fsub|fmul|fneg|"
    r"sext|zext|trunc|fpext|fptrunc|sitofp|uitofp|fptoui|fptosi|bitcast|"
    r"getelementptr|select|extractelement|insertelement|shufflevector|"
    r"extractvalue|insertvalue|freeze)\s"
)
ACCESS = r"(?!atomic\s|volatile\s)[^,\n]+,\s*ptr"
# SPIR AS0 is private. Require a bare pointer type followed by an SSA value, not addrspace(...).
PRIVATE_ACCESS = re.compile(r"(?:" + SSA + r"load\s|\s*store\s)" + ACCESS + r"\s+%")
WORKGROUP_READ = re.compile(SSA + r"load\s" + ACCESS + r" addrspace\(3\)\s")


def rewrite(text):
    """Return (IR, count removed), without moving operations across a rendezvous.

    A run of identical waits separated only by lane-private work needs one wait. In a
    subgroup mem_none run, ordinary Workgroup reads can also be enclosed by the first
    and last waits: the middle wait neither fences memory nor separates a writer from
    a reader. This is the A-load/B-load seam of the Steel register tile. Retain both
    endpoints on a read run, and terminate a run at any unrecognized instruction,
    storage mutation, call, or block boundary.
    """
    builtins = set(DECL.findall(text))
    if not builtins:
        return text, 0
    lines = text.splitlines(keepends=True)
    chain = []
    key = None
    reads = reads_since_wait = False
    removed = set()

    def flush():
        nonlocal key, reads, reads_since_wait
        removed.update(chain[1:-1] if reads else chain[1:])
        chain.clear()
        key = None
        reads = reads_since_wait = False

    for i, line in enumerate(lines):
        code = line.partition(";")[0].rstrip()
        m = CALL.fullmatch(code)
        if m and m[1] in builtins:
            current = m.groups()
            if current != key:
                flush()
                key = current
            reads |= reads_since_wait  # trailing reads after the last barrier aren't inside the run
            reads_since_wait = False
            chain.append(i)
        elif chain and (not code or REGISTER_OP.match(code) or PRIVATE_ACCESS.match(code)):
            continue
        elif key == (SUBGROUP, "0") and WORKGROUP_READ.match(code):
            reads_since_wait = True
        else:
            flush()
    flush()
    return ("".join(line for i, line in enumerate(lines) if i not in removed), len(removed)) if removed else (text, 0)


if __name__ == "__main__":
    path = pathlib.Path(sys.argv[1])
    result, count = rewrite(path.read_text())
    if count:
        path.write_text(result)