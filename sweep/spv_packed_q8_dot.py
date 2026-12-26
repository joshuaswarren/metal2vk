#!/usr/bin/env python3
"""Contract four signed byte products of two packed words to OpSDot."""

import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

FLAG = "-DM2V_PACKED_Q8_DOT"
EXTENSION = '"SPV_KHR_integer_dot_product"'
LANES = {0, 8, 16, 24}
# Keep strings (including multiline debug source) opaque to ID-use counting.
TOKEN = re.compile(r'"(?:\\[\s\S]|[^"\\])*"|;[^\r\n]*|\r?\n|[^\s";]+|"')


@dataclass
class Inst:
    line: int
    block: int | None
    op: str
    result: str | None
    args: tuple[str, ...]


class RewriteError(RuntimeError):
    """The requested binary pass could not be completed."""


def _lines(text):
    start, tokens = 0, []
    for match in TOKEN.finditer(text):
        token = match[0]
        if token in ("\n", "\r\n"):
            yield text[start:match.end()], tokens
            start, tokens = match.end(), []
        elif not token.startswith(";"):
            tokens.append(token)
    if start < len(text):
        yield text[start:], tokens


def _int(token):
    try:
        return int(token, 0)
    except ValueError:
        return None


def rewrite_asm(text):
    """Return (assembly, dot count); assume SPIR-V 1.6 unless the header says otherwise."""
    header = re.match(r"(?:[ \t]*;[^\n]*\n)*", text)[0]
    version = re.search(r"^\s*;\s*Version:\s*(\d+)\.(\d+)", header, re.MULTILINE)
    return _rewrite_asm(text, tuple(map(int, version.groups())) if version else (1, 6))


def _rewrite_asm(text, version):
    lines, insts, defs = [], [], {}
    block = None
    for line, tokens in _lines(text):
        at = len(lines)
        lines.append(line)
        if not tokens:
            continue
        result = None
        if len(tokens) >= 3 and tokens[0].startswith("%") and tokens[1] == "=":
            result, tokens = tokens[0], tokens[2:]
        op, *args = tokens
        # Work on conventional, one-instruction-per-line SPIRV-Tools assembly.
        if not re.fullmatch(r"Op\w+", op) or any(a in ('=', '"') for a in args):
            return text, 0
        if op in ("OpFunction", "OpFunctionEnd"):
            block = None
        elif op == "OpLabel":
            block = at
        inst = Inst(at, block, op, result, tuple(args))
        insts.append(inst)
        if result:
            if result in defs:
                return text, 0
            defs[result] = inst

    i32 = {i.result for i in insts if i.op == "OpTypeInt" and i.args in (("32", "0"), ("32", "1"))}
    if not i32:
        return text, 0
    types = {r: i.args[0] for r, i in defs.items() if i.args and i.args[0] in i32
             and not i.op.startswith("OpType") and i.op != "OpFunction"}
    const = {r: _int(i.args[1]) if i.op == "OpConstant" else 0
             for r, i in defs.items() if r in types and
             ((i.op == "OpConstant" and len(i.args) == 2) or i.op == "OpConstantNull")}
    # Any result decoration is conservatively a barrier, including no-wrap
    # promises attached through a decoration group.
    decorated = {r for i in insts for r in
                 (i.args[:1] if i.op.startswith("OpDecorate") else
                  i.args[1:] if i.op == "OpGroupDecorate" else ())}
    names = [i for i in insts if i.op == "OpName"]
    uses = Counter(a for i in insts if i.op != "OpName" for a in i.args if a.startswith("%"))

    def local(r, before):
        i = defs.get(r)
        if (i and i.block == before.block and i.line < before.line
                and r in types and r not in decorated):
            return i
        return None

    def uncast(r, before, nodes):
        while (i := local(r, before)) and i.op == "OpBitcast" and len(i.args) == 2 and i.args[1] in types:
            nodes.add(r)
            before, r = i, i.args[1]
        return r, before

    def extract(r, before, nodes):
        r, before = uncast(r, before, nodes)
        i = local(r, before)
        if i is None:
            return None
        if (i.op == "OpBitFieldSExtract" and len(i.args) == 4 and
                const.get(i.args[2]) in LANES and const.get(i.args[3]) == 8):
            word, offset, before = i.args[1], const[i.args[2]], i
        elif i.op == "OpShiftRightArithmetic" and len(i.args) == 3 and const.get(i.args[2]) == 24:
            # The high byte needs no left shift; other lanes are moved to it.
            word, before = uncast(i.args[1], i, nodes)
            left = local(word, before)
            offset = 24
            if (left and left.op == "OpShiftLeftLogical" and len(left.args) == 3
                    and const.get(left.args[2]) in LANES):
                nodes.add(word)
                word, offset, before = left.args[1], 24 - const[left.args[2]], left
        else:
            return None
        nodes.add(r)
        word, _ = uncast(word, before, nodes)
        return (word, offset) if word in types else None

    def match(root):
        nodes, lanes, pair = set(), set(), None
        pending = [(r, root) for r in root.args[1:]]
        adds = 1
        while pending:
            r, before = pending.pop()
            i = local(r, before)
            if not i or len(i.args) != 3:
                return None
            nodes.add(r)
            if i.op == "OpIAdd" and adds < 3:
                adds += 1
                pending.extend((v, i) for v in i.args[1:])
            elif i.op == "OpIMul":
                a, b = (extract(v, i, nodes) for v in i.args[1:])
                if not a or not b or a[1] != b[1] or a[1] in lanes:
                    return None
                words = tuple(sorted((a[0], b[0])))
                if pair is not None and words != pair:
                    return None
                lanes.add(a[1])
                pair = words
            else:
                return None
        # With four signed byte products, every partial sum fits i32. Any
        # grouping of the plain modulo adds therefore gives the same bits.
        return (pair, nodes) if lanes == LANES else None

    edits, candidates = {}, set()
    reserved = uses.keys() | defs.keys()
    fresh = 0
    count = 0
    suffix = "KHR" if version < (1, 6) else ""
    for root in insts:
        if (root.op != "OpIAdd" or len(root.args) != 3 or root.block is None
                or root.result not in types or root.result in decorated):
            continue
        matched = match(root)
        if not matched:
            continue
        (a, b), nodes = matched
        uses.subtract(root.args)
        uses.update((a, b))
        candidates.update(nodes)
        line = lines[root.line]
        indent = line[:len(line) - len(line.lstrip())]
        newline = "\r\n" if line.endswith("\r\n") else "\n"
        replacement = ""
        if types[a] != types[b]:
            # The two packed operands must have identical types. Their declared
            # signedness does not affect the byte interpretation of OpSDot.
            while (cast := f"%m2v_q8_dot_{fresh}") in reserved:
                fresh += 1
            fresh += 1
            replacement = f"{indent}{cast} = OpBitcast {types[a]} {b}{newline}"
            b = cast
        replacement += (f"{indent}{root.result} = OpSDot{suffix} {root.args[0]} {a} {b} "
                        f"PackedVectorFormat4x8Bit{suffix}{newline}")
        edits[root.line] = replacement
        count += 1
    if not count:
        return text, 0

    # Delete only matched instructions whose last use was removed. This also
    # preserves shared DAG nodes, cross-block uses and nonsemantic debug uses.
    dead = [r for r in candidates if not uses[r]]
    removed = set()
    while dead:
        r = dead.pop()
        removed.add(r)
        i = defs[r]
        edits[i.line] = ""
        for a in i.args:
            if a in candidates:
                uses[a] -= 1
                if not uses[a]:
                    dead.append(a)
    for i in names:
        if i.args and i.args[0] in removed:
            edits[i.line] = ""

    # Capabilities precede extensions, which precede imports and memory model.
    cap_end = next(i.line for i in insts if i.op != "OpCapability")
    ext_end = next(i.line for i in insts if i.op not in ("OpCapability", "OpExtension"))
    caps = {i.args[0].removesuffix("KHR") for i in insts if i.op == "OpCapability" and i.args}
    prefixes = {}
    for cap in ("DotProduct", "DotProductInput4x8BitPacked"):
        if cap not in caps:
            prefixes[cap_end] = prefixes.get(cap_end, "") + f"OpCapability {cap}{suffix}\n"
    if suffix and not any(i.op == "OpExtension" and i.args == (EXTENSION,) for i in insts):
        prefixes[ext_end] = prefixes.get(ext_end, "") + f"OpExtension {EXTENSION}\n"
    return "".join(prefixes.get(n, "") + edits.get(n, line) for n, line in enumerate(lines)), count


def _tool(name, *args):
    command = os.environ.get(name.upper().replace("-", "_"), name)
    try:
        return subprocess.run([command, *args], check=True, capture_output=True, text=True,
                              timeout=300).stdout
    except subprocess.CalledProcessError as exc:
        raise RewriteError(f"{name}: {(exc.stderr or exc.stdout).strip() or exc.returncode}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RewriteError(f"{name}: {exc}") from exc


def rewrite(path):
    """Rewrite a binary in place only after assembling and validating the candidate."""
    path = Path(path)
    with path.open("rb") as binary:
        header = binary.read(20)
    if len(header) != 20 or header[:4] != b"\x03\x02\x23\x07":
        raise RewriteError("expected a little-endian SPIR-V binary")
    encoded = struct.unpack_from("<I", header, 4)[0]
    version = (encoded >> 16, (encoded >> 8) & 255)
    text, count = _rewrite_asm(_tool("spirv-dis", "--raw-id", path), version)
    if count:
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            source = Path(directory) / "dot.spvasm"
            candidate = source.with_suffix(".spv")
            source.write_text(text, encoding="utf-8")
            _tool("spirv-as", "--target-env", f"spv{version[0]}.{version[1]}", "--preserve-numeric-ids",
                  source, "-o", candidate)
            _tool("spirv-val", "--target-env", "vulkan1.3", candidate)
            candidate.replace(path)
    return {"packed_q8_dots": count}


if __name__ == "__main__":
    try:
        print(json.dumps(rewrite(sys.argv[1])))
    except (RewriteError, OSError) as exc:
        sys.exit(f"spv_packed_q8_dot: {exc}")
