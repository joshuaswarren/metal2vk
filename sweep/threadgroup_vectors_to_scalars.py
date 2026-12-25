#!/usr/bin/env python3
"""Rewrite LLVM IR text: a threadgroup array of small vector structs becomes an array of their elements.

The shim's bfloat4 is a struct of four 16-bit fields. A kernel that declares `threadgroup bfloat4 tg[2304]` and then
addresses single elements of it (`(threadgroup bfloat*)(tg + i) + lane`, inkling2_exl3/loop_prefill_fuse.metal) gives clspv a
GEP over the struct with a GEP over i16 on top. The module it writes has an OpAccessChain with one index more than the
variable has levels: "reached non-composite type while indexes still remain to be traversed". The same kernel over
`threadgroup bfloat tg[9216]` compiles, so the variable gets that shape here:

    @tg = internal addrspace(3) global [2304 x %"struct.metal::bfloat4"]   ->   [9216 x i16]
    %p = getelementptr %"struct.metal::bfloat4", ptr addrspace(3) @tg, i32 %i
        ->  %p.scalar = mul i32 %i, 4
            %p = getelementptr i16, ptr addrspace(3) @tg, i32 %p.scalar

The bytes and their order do not change. Only the shim's bfloat vectors are taken, never a struct of the kernel's own, and a
module that uses one in threadgroup memory in a way this pass does not read (a load or a store of the whole struct, an array
of arrays) is left as it is. Runs after bfloat_to_i16, next to flatten_single_member_structs.

Usage: threadgroup_vectors_to_scalars.py FILE.ll
"""
import re
import sys

SCALAR = {"i8": 1, "i16": 2, "half": 2, "i32": 4, "float": 4}
NAME = r'%(?:"[^"]*"|[\w.$-]+)'
TYPE = re.compile(r'^(%"struct\.metal::bfloat[234]") = type \{ ([^{}]*) \}$', re.M)
VALUE = r'(?:%(?:"[^"]*"|[\w.$-]+)|-?\d+)'
IR_TRIVIA = re.compile(r"(?:\s|;[^\n]*)*")


class Unread(Exception):
    pass


def vector_structs(text):
    """name -> (scalar type, fields) of the shim's bfloat vectors in this module."""
    out = {}
    for name, body in TYPE.findall(text):
        fields = [f.strip() for f in body.split(",")]
        if fields[0] in SCALAR and len(set(fields)) == 1 and len(fields) > 1:
            out[name] = (fields[0], len(fields))
    return out


def rewrite_struct(text, name, scalar, n):
    t = re.escape(name)
    var = re.compile(rf"(^@.* addrspace\(3\) global )\[(\d+) x {t}\]", re.M)
    if not var.search(text):
        return text, 0
    text, variables = var.subn(lambda m: f"{m[1]}[{int(m[2]) * n} x {scalar}]", text)

    def index(m):
        """The struct's index and the field's, out of a GEP's index list."""
        idx = re.findall(rf"i(?:32|64) ({VALUE})", m["idx"])
        if m["array"]:
            if idx[0] != "0":
                raise Unread("the first index of a GEP over the array is not 0")
            idx = idx[1:] or ["0"]
        if len(idx) > 2 or (len(idx) == 2 and not idx[1].isdigit()):
            raise Unread("a GEP with an index this pass does not read")
        return idx[0], int(idx[1]) if len(idx) == 2 else 0

    source = rf"(?P<array>\[\d+ x )?{t}(?(array)\])"
    indices = rf"(?P<idx>i(?:32|64) {VALUE}(?:, i(?:32|64) {VALUE})*)"

    # constant expressions: clang and opt print these with a byte offset, so do the same
    def constant(m):
        i, field = index(m)
        if not re.fullmatch(r"-?\d+", i):
            raise Unread("a constant GEP with an index that is not a number")
        return f"getelementptr {m['flags']}(i8, ptr addrspace(3) {m['base']}, i32 {(int(i) * n + field) * SCALAR[scalar]})"

    text = re.sub(rf"getelementptr (?P<flags>(?:inbounds |nuw |nusw )*)\({source}, ptr addrspace\(3\) (?P<base>@[\w.$]+), {indices}\)",
                  constant, text)

    def instruction(m):
        # The index regex can match a prefix, e.g. only i32 0 in
        # `i32 0, i16 %lane`. The only legal comma after a complete
        # instruction is a metadata attachment, not another GEP index.
        # Look past newlines/comments as an index can continue there.
        after = IR_TRIVIA.match(m.string, m.end()).end()
        if m.string.startswith(",", after):
            operand = IR_TRIVIA.match(m.string, after + 1).end()
            if not m.string.startswith("!", operand):
                raise Unread("a GEP with an index this pass does not read")
        i, field = index(m)
        # The mul keeps the element index's own type: the last index of an array GEP is the
        # struct-field selector and may be narrower (i64 element index, i32 field) — taking its
        # type produced mul i32 %index on an i64 value (w12 on f8da897d).
        raw = m["idx"].split(", ")
        pad, res, ty = m["pad"], m["res"], raw[1 if m["array"] and len(raw) > 1 else 0].split()[0]
        base = f"{pad}{res} = getelementptr {m['flags']}{scalar}, ptr addrspace(3) {m['base']}, {ty} "
        if re.fullmatch(r"-?\d+", i):
            return base + str(int(i) * n + field)
        stem = res[:-1] if res.endswith('"') else res
        tail = '"' if res.endswith('"') else ""
        new = f"{stem}.scalar{tail}" if not re.fullmatch(r"%\d+", res) else f"%gep{res[1:]}.scalar"
        out = f"{pad}{new} = mul {ty} {i}, {n}\n"
        if field:
            first = new
            new = new[:-1] + '.field"' if new.endswith('"') else new + ".field"
            out += f"{pad}{new} = add {ty} {first}, {field}\n"
        return out + base + new

    text = re.sub(rf"^(?P<pad>\s*)(?P<res>{NAME}) = getelementptr (?P<flags>(?:inbounds |nuw |nusw )*){source}, "
                  rf"ptr addrspace\(3\) (?P<base>{NAME}|@[\w.$]+|getelementptr [^()]*\([^()]*addrspace\(3\) @[\w.$]+, [^()]*\)), {indices}(?=[ \t]*(?:[,;]|$))",
                  instruction, text, flags=re.M)
    left = re.search(rf"^.*{t}.*addrspace\(3\).*$", text, re.M)
    if left:
        raise Unread(f"left in threadgroup memory: {left[0].strip()[:120]}")
    return text, variables


def rewrite(text):
    count = 0
    if re.search(r"%[^\s,()]*\.(?:scalar|field)\b", text):  # the names this pass gives
        return text, 0
    for name, (scalar, n) in vector_structs(text).items():
        original = text
        try:
            text, k = rewrite_struct(text, name, scalar, n)
        except Unread as e:
            # rewrite_struct mutates as it goes (the declaration, then the
            # constant GEPs, then the instruction GEPs) and raises at the
            # final left-in-threadgroup-memory scan, after those subs ran.
            # A refusal must leave the module byte-for-byte as it arrived -
            # the docstring's "left as it is" - not half-rewritten with the
            # variable already scalar and a whole-struct use still naming
            # the old type.
            text = original
            print(f"{name} stays: {e}")
            continue
        count += k
    return text, count


def main():
    path = sys.argv[1]
    with open(path) as f:
        text = f.read()
    new, count = rewrite(text)
    if count:
        with open(path, "w") as f:
            f.write(new)
        print(f"{count} threadgroup arrays of vectors are arrays of elements")


if __name__ == "__main__":
    main()
