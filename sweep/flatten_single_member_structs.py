#!/usr/bin/env python3
"""Rewrite LLVM IR text: named single-member struct types whose only member is a vector become the member type.

clspv cannot lower a dynamic-index GEP into a private alloca array whose element type is an aggregate, no matter
the access shape: an array of struct wrapping <2 x float> with a dynamic index and a vector store dies in
GetIdxsForTyFromOffset ("Unexpected offset for type"), and so does the memberwise scalar form, while the same
stores through a static index, and dynamic indexing of a raw vector array, all pass. The simdgroup_matrix shim
type is exactly such a wrapper (its only member is the two-lane fragment vector), and kernels keep their matrix
arrays in rolled loops, so the aggregate shape itself is the blocker.

A one-member struct and its member have identical size, alignment and ABI, and a named LLVM type may alias any
first-class type, so rewriting

  %"struct.metal::simdgroup_matrix" = type { <2 x i16> }
    ->  %"struct.metal::simdgroup_matrix" = type <2 x i16>

changes no addresses and keeps every GEP, load, store and phi that mentions the name textually valid. Types are
only rewritten when nothing in the module needs the struct shape:

  no GEP whose source type is the struct itself (a member walk),
  no GEP into an array of the struct with a trailing member index,
  no extractvalue / insertvalue on the type,
  no by-value argument, return or struct constant literal.

Anything else is left untouched for clspv.

Runs as a text pass between the front end and clspv; a module without a candidate type is a no-op.

Usage: flatten_single_member_structs.py FILE.ll
"""
import pathlib
import re
import sys

DEF = re.compile(r'^%("([^"]+)"|[\w.$-]+) = type \{ (.+) \}\s*$')
VECTOR = re.compile(r"^<\d+ x [iufhd][\w*]*>$")
# A GEP line keeps its result name: `%g = getelementptr ...`. Matching the opcode at the start of the
# line is why the member-walk check below never fired; the optional name prefix covers quoted results too.
GEP = re.compile(r'^\s*(?:%(?:"[^"]*"|[\w.$-]+)\s*=\s*)?(?:tail )?getelementptr(?:\s+\w+)*\s+(.+)$')


def die(msg):
    sys.exit("flatten_single_member_structs: " + msg)


def spellings(name):
    """The type token as it can appear, quoted and bare, each with a boundary that keeps suffixes out."""
    e = re.escape(name)
    return [f'%"{e}"', f"%{e}"]


def operands(rest):
    """The comma-separated parts of an instruction tail, honouring the commas inside quoted
    names and nested type delimiters.

    A quoted type name may contain a comma — `%"struct.metal::pair<float, float>"` — and a plain
    split(",") cuts that name in half, hiding both the source type and the member index that follows.
    A struct or array literal source such as `{ i32, %s }` or `[4 x { i32, %s }]` carries a comma of
    its own: cutting there truncates the source type so the candidate name is never seen."""
    parts, cur, quoted = [], [], False
    closers = {"[": "]", "{": "}", "(": ")"}
    stack = []
    for ch in rest:
        if ch == '"':
            quoted = not quoted
            cur.append(ch)
        elif not quoted and ch in closers:
            stack.append(closers[ch])
            cur.append(ch)
        elif not quoted and stack and ch == stack[-1]:
            stack.pop()
            cur.append(ch)
        elif ch == "," and not quoted and not stack:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def strip_comment(line):
    """The code of one line: drop the tail comment, honouring semicolons inside quoted
    names. `%"a;b"` is a legal identifier, and a plain split(";") cut the line at the
    quote's semicolon - the half that survived no longer matched the type token, so the
    guard skipped a use it must refuse (the same hazard operands() fixes for commas)."""
    out, quoted = [], False
    for ch in line:
        if ch == '"':
            quoted = not quoted
        elif ch == ";" and not quoted:
            break
        out.append(ch)
    return "".join(out)


def needs_struct_shape(name, body):
    """True when some instruction uses the struct shape of the type and would not survive flattening."""
    # spellings() already returns escaped patterns; escaping them a second time turns `s\.v` into
    # `s\\.v` and the guard matches nothing at all — the check was dead for every dotted name.
    toks = "|".join(spellings(name))
    for ln in body.splitlines():
        code = strip_comment(ln)
        if not re.search(toks, code):
            continue
        if "extractvalue" in code or "insertvalue" in code:
            return True
        g = GEP.match(code.strip())
        if g:
            parts = operands(g.group(1))
            src = parts[0].strip()
            if re.fullmatch(toks, src):
                return True
            if re.search(toks, src):
                # Indices reach the candidate after the pointer step plus one select per
                # enclosing level ([N x ...], { ... }); one index past that walks into the
                # former struct's member. The shallowest occurrence sets the bound — a
                # deeper sibling aggregate ({ [4 x i32], %s }) must not inflate it — and an
                # index that only lands on the element is the case this pass exists to
                # flatten: clspv cannot lower a dynamic index into an aggregate element.
                def _depth(pos):
                    unquoted = re.sub(r'"[^"]*"', "", src[:pos])
                    depth = 0
                    for ch in unquoted:
                        if ch in "[{":
                            depth += 1
                        elif ch in "]}":
                            depth -= 1
                    return depth

                shallow = min(_depth(m.start()) for m in re.finditer(toks, src))
                if len(parts) - 2 > 1 + shallow:
                    return True
        # By-value use: on a call, define or declare the type name directly followed by a value, function or
        # struct literal opening. (A store or phi spelling the type before a value or bracket list survives
        # flattening, because the name keeps aliasing a first-class type.)
        if re.match(r"^\s*(define|declare)\b", code) and re.search(toks + r"\s+([%@][\w.$-]+|\{)", code):
            return True
        if re.search(r"\bcall\b[^\n]*" + toks + r"\s+([%@][\w.$-]+|\{)", code):
            return True
    return False


def main():
    if len(sys.argv) != 2:
        die("usage: flatten_single_member_structs.py FILE.ll")
    p = pathlib.Path(sys.argv[1])
    lines = p.read_text().splitlines(keepends=True)
    candidates = []
    for i, ln in enumerate(lines):
        m = DEF.match(ln.rstrip("\n"))
        if m and VECTOR.fullmatch(m.group(3)):
            name = m.group(2) if m.group(2) is not None else m.group(1)
            candidates.append((i, name, m.group(3)))
    if not candidates:
        return
    body = "".join(ln for ln in lines if not DEF.match(ln.rstrip("\n")))
    for i, name, inner in candidates:
        if not needs_struct_shape(name, body):
            lines[i] = re.sub(r" = type \{ " + re.escape(inner) + r" \}", " = type " + inner, lines[i], count=1)
    p.write_text("".join(lines))


if __name__ == "__main__":
    main()
