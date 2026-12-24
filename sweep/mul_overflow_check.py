#!/usr/bin/env python3
"""Rewrite LLVM IR text: a 32-bit overflow check on a widened product compares mul_hi with 0.

`ulong(a) * b > 0xFFFFFFFF` (qwen4/safetensors_moe.metal, q4_sf_plan) is a zext of both factors, a 64-bit multiply and a
compare. InstCombine, which clspv runs, folds the compare to llvm.umul.with.overflow.i32, and clspv has no lowering for
that intrinsic: "undefined reference to 'llvm.umul.with.overflow.i32'". The product of two 32-bit numbers passes 2^32 - 1
exactly when its upper half is not 0, and clspv lowers OpenCL's mul_hi to OpUMulExtended, so the compare becomes

    %mulhi.0 = call spir_func i32 @_Z6mul_hijj(i32 %a, i32 %b)
    %c = icmp ne i32 %mulhi.0, 0

The multiply stays for its other users. A compare with another constant, a signed one, and a product with a factor that is
not a widened 32-bit value (or a constant that fits one) are left alone, as is every module without the shape.

Usage: mul_overflow_check.py FILE.ll
"""
import re
import sys

V = r"%(?:[\w.$-]+|\"[^\"]*\")"
ZEXT = re.compile(rf"^\s*({V}) = zext (?:nneg )?(i8|i16|i32) ({V}|\d+) to i64\b")
MUL = re.compile(rf"^\s*({V}) = mul (?:nuw )?(?:nsw )?i64 ({V}|\d+), ({V}|\d+)(?=,|\s|$)")
CMP = re.compile(rf"^(\s*)({V}) = icmp (?:samesign )?(ugt|uge|ult|ule) i64 ({V}), (\d+)(?=,|\s|$)(.*)$")
# (predicate, constant) -> how the upper half compares with 0
CHECKS = {("ugt", 2**32 - 1): "ne", ("uge", 2**32): "ne", ("ult", 2**32): "eq", ("ule", 2**32 - 1): "eq"}
DECL = "declare spir_func i32 @_Z6mul_hijj(i32, i32) nounwind willreturn memory(none)"


def rewrite_function(lines, new, first):
    """The lines of one function with its checks rewritten, and how many there were. The new values are %<new>.<first> and up."""
    zext, mul = {}, {}
    for ln in lines:
        if m := ZEXT.match(ln):
            zext[m[1]] = (m[2], m[3])
        elif m := MUL.match(ln):
            mul[m[1]] = (m[2], m[3])

    def factor(v):
        if v.isdigit():
            return ("i32", v) if int(v) < 2**32 else None
        return zext.get(v)

    out, n = [], 0
    for ln in lines:
        m = CMP.match(ln)
        pred = m and CHECKS.get((m[3], int(m[5])))
        factors = [factor(v) for v in mul.get(m[4], ())] if pred else []
        if not factors or None in factors:
            out.append(ln)
            continue
        pad, name, rest = m[1], m[2], m[6]
        args = []
        for i, (ty, v) in enumerate(factors):
            if ty != "i32":
                wide = f"%{new}.{first + n}.{i}"
                out.append(f"{pad}{wide} = zext {ty} {v} to i32")
                v = wide
            # an i32 constant is printed signed
            args.append(f"i32 {int(v) - 2**32 if v.isdigit() and int(v) >= 2**31 else v}")
        out.append(f"{pad}%{new}.{first + n} = call spir_func i32 @_Z6mul_hijj({', '.join(args)})")
        out.append(f"{pad}{name} = icmp {pred} i32 %{new}.{first + n}, 0{rest}")
        n += 1
    return out, n


def rewrite(text):
    out, body, count = [], None, 0
    name = "mulhi"
    while f"%{name}." in text:  # the module has values of that name
        name += "_"
    for ln in text.split("\n"):
        if body is None:
            out.append(ln)
            if ln.startswith("define ") and ln.rstrip().endswith("{"):
                body = []
        elif ln == "}":
            lines, n = rewrite_function(body, name, count)
            out += [*lines, ln]
            count += n
            body = None
        else:
            body.append(ln)
    if body is not None:
        raise ValueError("a function without its closing brace")
    text = "\n".join(out)
    if count and not re.search(r"^(?:declare|define) .*@_Z6mul_hijj\(", text, re.M):
        # with the other declarations, in front of the attribute groups and the metadata
        at = re.search(r"^(?:attributes #|!)", text, re.M)
        at = at.start() if at else len(text)
        text = text[:at] + ("" if text[:at].endswith("\n") else "\n") + DECL + "\n\n" + text[at:]
    return text, count


def main():
    path = sys.argv[1]
    with open(path) as f:
        text = f.read()
    new, count = rewrite(text)
    if count:
        with open(path, "w") as f:
            f.write(new)
        print(f"{count} overflow checks compare mul_hi")


if __name__ == "__main__":
    main()
