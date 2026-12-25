#!/usr/bin/env python3
"""A struct copied out of `constant` memory.

Metal copies a struct out of any address space: `Args a` as a by-value parameter fed from `constant Args& args`, or
`const Slot s = slots[i];` with `constant Slot* slots`. C++ for OpenCL does not: the implicit copy constructor and the
implicit assignment take a reference to private memory, and a reference to `__constant` memory does not convert to it.
clang then reports

    k.cl:165:23:{165:29-165:37}: error: no matching constructor for initialization of 'const __private Slot'
    k.cl:69:8:{69:8-69:21}: note: candidate constructor (the implicit copy constructor) not viable: cannot bind
        reference in address space '__constant' to object in address space '__generic' in 1st argument

with the source range of the expression it could not copy (-fdiagnostics-print-source-range-info). rewrite() wraps
each such expression in m2v_constant_value(), the shim's copy of the object's bytes (include/metal_stdlib), and
compile() runs the compiler again. The class has no declaration to fix: a constructor from `__constant` added to the
struct would end its aggregate initialization.

The same helper gives a conditional its operands. Metal's `c ? *(const device bfloat4*)p : bfloat4(z)` has the value of
the operand it picks; in C++ for OpenCL two operands of one class in different address spaces have no common type, and
clang reports

    k.cl:6:29:{6:31-6:63}{6:66-6:87}: error: incompatible operand types ('const __global bfloat4' and 'bfloat4')

with the range of each operand. An operand whose type names an address space or `const` is an object, and it is wrapped:
both operands are then values of the class, and only the one that is picked is read.

Two things keep this from making an entry worse. Only a diagnostic of exactly this shape is acted on, and only where it
is in the generated text itself: a location in a header or in the driver's wrapper is left as the error it is. And a
round after which the compiler reports a new error at a wrapped expression is undone, so the entry fails with the
error it had.
"""
import re

HELPER = "m2v_constant_value"

# FLAG makes clang print the {line:col-line:col} ranges; the end column is one past the last character.
FLAG = "-fdiagnostics-print-source-range-info"
# In clang's output when a compile may hold such a copy: compile() asks for the ranges only then.
MARK = "cannot bind reference in address space '__constant'"
# The same for a conditional between two objects of one class.
OPERANDS_MARK = "incompatible operand types ('"
# How often compile() compiles again. clang reports one failed copy per call: of two such arguments it names the first, and the second
# once the first compiles. So a call needs as many rounds as it has such arguments.
ROUNDS = 8

# file:line:col: error: message, with :{range}{range} after the column when clang has ranges for it
_HEAD = re.compile(r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+)(?::(?P<ranges>(?:\{\d+:\d+-\d+:\d+\})+))?: (?:fatal error|error): (?P<msg>.*)$")
_RANGE = re.compile(r"\{(\d+):(\d+)-(\d+):(\d+)\}")
# what was copied -> the message of the error, the candidate its note names, and which of the error's ranges is the expression to wrap
_SHAPES = (
    (re.compile(r"no matching constructor for initialization of '(?P<type>[^']*)'$"), "candidate constructor (the implicit copy constructor)", 1, 0),
    (re.compile(r"no viable overloaded '='$"), "candidate function (the implicit copy assignment operator)", 2, 1),
)
# the two operand types of a conditional, each with the type it is an alias of when clang prints one
_OPERANDS = re.compile(r"incompatible operand types \('(?P<a>[^']*)'(?: \(aka '(?P<aka_a>[^']*)'\))? and '(?P<b>[^']*)'(?: \(aka '(?P<aka_b>[^']*)'\))?\)$")
_QUALIFIER = re.compile(r"\b(?:const|volatile|__global|__local|__constant|__private|__generic)\b")
_SPACE = re.compile(r"\b__(?:global|local|constant|private|generic)\b")


def _blocks(diagnostics):
    """clang's output as (match of the error line, the lines up to the next error) for each error."""
    out = []
    for ln in diagnostics.splitlines():
        m = _HEAD.match(ln)
        if m:
            out.append((m, []))
        elif out:
            out[-1][1].append(ln)
    return out


def _operands(head):
    """The ranges of the operands of a conditional that need wrapped: the objects, when clang could not give two operands of one class a
    common type because of where they live. () for any other error."""
    m = _OPERANDS.match(head["msg"])
    ranges = [tuple(int(x) for x in rng) for rng in _RANGE.findall(head["ranges"] or "")]
    # a conditional that a macro writes has the macro's call as the range of both operands: there is no operand in the text to wrap
    if not m or len(ranges) != 2 or not (ranges[0][2:] <= ranges[1][:2] or ranges[1][2:] <= ranges[0][:2]):
        return ()
    types = (m["aka_a"] or m["a"], m["aka_b"] or m["b"])
    bare = [" ".join(_QUALIFIER.sub(" ", t).split()) for t in types]
    # two classes, or pointers into two address spaces: no copy gives those a common type. And one type twice is another error.
    if bare[0] != bare[1] or types[0] == types[1] or re.search(r"[*&\[(]", bare[0]) or not any(_SPACE.search(t) for t in types):
        return ()
    return tuple(rng for rng, t, b in zip(ranges, types, bare) if t != b)


def _wraps(head, notes):
    """The ranges of the expressions that one error needs wrapped, () when it is neither a failed copy nor such a conditional."""
    rng = _copy(head, notes)
    return (rng,) if rng else _operands(head)


def _copy(head, notes):
    """The range of the expression that a failed copy out of `constant` memory needs wrapped, or None when the error is not one."""
    ranges = _RANGE.findall(head["ranges"] or "")
    for message, candidate, count, which in _SHAPES:
        m = message.match(head["msg"])
        if not m or len(ranges) != count:
            continue
        # a lambda that captures the object by copy: the closure's member is in `constant` memory itself, and there is no expression to wrap
        if "__constant" in m.groupdict().get("type", ""):
            continue
        if any(f": note: {candidate} not viable: {MARK} " in n for n in notes):
            return tuple(int(x) for x in ranges[which])
    return None


def failed_copies(diagnostics, path):
    """The source ranges (line, col, end line, end col; 1-based, end exclusive) of the expressions in `path` that clang could not copy out of
    `constant` memory, and of the operands of a conditional it could not give a common type, in the order reported and without repeats
    (a template reports one location once per instantiation)."""
    out = []
    for head, notes in _blocks(diagnostics):
        for rng in _wraps(head, notes) if head["file"] == str(path) else ():
            if rng not in out:
                out.append(rng)
    return out


def _balanced(expr):
    """True when every bracket of expr closes inside it, in order: what one expression looks like."""
    stack = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for ch in expr:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs and (not stack or stack.pop() != pairs[ch]):
            return False
    return not stack


def _one_expression(expr):
    """True for text that can be one operand: it starts and ends like one, its brackets pair up, and no statement ends in it."""
    return bool(re.match(r"[\w(*:]", expr)) and bool(re.search(r"[\w)\]]$", expr)) and ";" not in expr and _balanced(expr)


def _spans(text, diagnostics, path):
    """(start, end) offsets in text of the expressions to wrap, and the lines they are on."""
    lines = text.split("\n")
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln) + 1)

    def offset(line, col):
        # clang counts a column in bytes of the UTF-8 text; the offset is in characters
        if not 1 <= line <= len(lines):
            return None
        raw = lines[line - 1].encode()
        if not 1 <= col <= len(raw) + 1:
            return None
        try:
            return starts[line - 1] + len(raw[:col - 1].decode())
        except UnicodeDecodeError:      # a column inside a character
            return None

    spans, touched = [], set()
    for l0, c0, l1, c1 in failed_copies(diagnostics, path):
        a, b = offset(l0, c0), offset(l1, c1)
        if a is None or b is None or not a < b <= len(text):
            continue  # a range at or past the file end is outside the text like any other
        # `Slot s{slots[i]};`: the range is the braces, the expression is what they hold
        if text[a] == "{" and text[b - 1] == "}" and _one_expression(text[a + 1:b - 1]) and "," not in text[a + 1:b - 1]:
            a, b = a + 1, b - 1
        if not _one_expression(text[a:b]):
            continue
        if any(lines[n - 1].lstrip().startswith("#") for n in range(l0, l1 + 1)):
            continue
        if text[:a].rstrip().endswith(HELPER + "("):
            continue
        if any(a < y and x < b for x, y in spans):
            continue
        spans.append((a, b))
        touched.update(range(l0, l1 + 1))
    return spans, touched


def rewrite(text, diagnostics, path):
    """text with every expression that failed_copies() names wrapped in m2v_constant_value(), or None when there is none to wrap.

    A range is skipped when it does not hold one expression: outside the text, on a preprocessor line, already wrapped, overlapping another
    range, or not shaped like an operand. Skipping leaves clang's error in place. No line is added or removed."""
    spans, _ = _spans(text, diagnostics, path)
    return _wrap(text, spans) if spans else None


def _wrap(text, spans):
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + HELPER + "(" + text[a:b] + ")" + text[b:]
    return text


# The helper as clang names it in an error or in the note of an instantiation: 'metal::m2v_constant_value<Slot>', 'm2v_constant_value'.
_IN_HELPER = re.compile(HELPER + r"[<']")


def _brought(before, after, path, touched):
    """The errors of `after` that a round brought to what it wrapped: at one of the `touched` lines of `path`, or with the helper named in the
    error or its notes (an error inside the helper is located in the shim), other than a failed copy and other than an error `before` already
    had."""
    def where(head):
        # a round adds no line, so an error it did not bring is at the line it was at, with its message but for a number in it
        return head["file"], head["line"], re.sub(r"\d+", "N", head["msg"])

    had = {where(head) for head, _ in _blocks(before)}
    out = []
    for head, notes in _blocks(after):
        ours = (head["file"] == str(path) and int(head["line"]) in touched) or any(_IN_HELPER.search(t) for t in (head["msg"], *notes))
        if ours and not _wraps(head, notes) and where(head) not in had:
            out.append(head.group(0))
    return out


def compile(path, run):
    """Compile the text at `path`, wrapping the struct copies clang reports and compiling again until there are none it can wrap.

    run(flags) runs the compiler on `path` with the extra flags and returns (exit status, output). The text at `path` is rewritten in place.
    Returns run(())'s result for the text as it then is, and how many copies were wrapped. A round that brings a new error to an expression
    it wrapped is undone."""
    rc, out = run(())
    if rc == 0 or (MARK not in out and OPERANDS_MARK not in out):
        return rc, out, 0
    ranged = run((FLAG,))[1]
    wrapped = 0
    for _ in range(ROUNDS):
        text = path.read_text()
        spans, touched = _spans(text, ranged, path)
        if not spans:
            break
        path.write_text(_wrap(text, spans))
        rc2, ranged2 = run((FLAG,))
        if rc2 != 0 and _brought(ranged, ranged2, path, touched):
            path.write_text(text)
            break
        wrapped += len(spans)
        ranged = ranged2
        if rc2 == 0:
            break
    # the flag changes how clang prints a source line, so the result is that of the command as the caller wrote it
    return (*run(()), wrapped) if wrapped else (rc, out, 0)
