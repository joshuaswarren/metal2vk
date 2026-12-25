#!/usr/bin/env python3
"""Rewrite LLVM IR text: the bfloat type (the shim's clang 20+ __bf16 spelling) becomes i16.

clspv rejects the LLVM bfloat type. The memory layout is identical (16 bits), so every bfloat
SSA value, memory operand, GEP source type, signature and constant is retyped to i16 unchanged.
Only the conversion edges and the arithmetic ops carry semantics, and they expand to float ops
plus integer bit twiddling:

  fpext bfloat %x to float   ->  zext i16 %x to i32; shl i32 .., 16; bitcast i32 .. to float
                                 (bf16 is a truncated float32, so widening is exact)
  fptrunc float %x to bfloat ->  bitcast float .. to i32; NaN ? 0x7fc0 : (u + 0x7fff + ((u >> 16) & 1)) >> 16;
                                 trunc to i16 (round to nearest even, byte-identical to the
                                 formula the pre-typedef shim struct used)
  fadd/fsub/fmul/fdiv/frem/fneg bfloat  ->  widen both operands, float op, narrow (a bf16 op is
                                 an fp32 op plus round to nearest even)
  fcmp bfloat                ->  widen both operands, fcmp float
  call/declare of an @llvm.*.bf16 intrinsic  ->  the same intrinsic at .f32 with widened operands
                                 and a narrowed result

Vector forms (<N x bfloat>) expand lane-wise. bfloat constants widen exactly: the decimal
spelling is representable in f32, the 0xHhhhh spelling shifts left by 16. Anything unparseable
fails loudly instead of being silently retyped. Runs as a text pass between the clang/opt front
end and clspv; a module without a bfloat type is a no-op.

Usage: bfloat_to_i16.py FILE.ll
"""
import pathlib
import re
import sys

VT = r"(?:<(\d+) x )?(bfloat|float)(?: x \d+)?>?"  # scalar or vector float type, lane count in group 1


def die(msg):
    sys.exit("bfloat_to_i16: " + msg)


def splat(lanes, text):
    return "<" + ", ".join([text] * lanes) + ">"


def widen_value(dst, tok, lanes, out):
    """Emit code making a float value named dst out of an i16-bits operand: a register, or the zero vector, which has the same
    spelling in both types (`vec<bfloat, 4>(x)` adds x to it)."""
    if not tok.startswith("%") and tok != "zeroinitializer":
        die(f"expected a register operand to widen, got: {tok}")
    v16, v32, vf = (("i16", "i32", "float") if not lanes else
                    (f"<{lanes} x i16>", f"<{lanes} x i32>", f"<{lanes} x float>"))
    sh = splat(lanes, "i32 16") if lanes else "16"
    out.append(f"  %w{dst}a = zext {v16} {tok} to {v32}\n")
    out.append(f"  %w{dst}b = shl {v32} %w{dst}a, {sh}\n")
    out.append(f"  %{dst} = bitcast {v32} %w{dst}b to {vf}\n")


def narrow_value(dst, tok, lanes, out):
    """Emit code making an i16-bits value named dst out of a float operand (register or constant). A NaN becomes 0x7FC0: the
    rounding add would carry a payload of ones through the exponent into the sign (NaN to -0.0) and round a tiny payload away
    (NaN to infinity). The test is on the bits, because a Vulkan driver may assume that no float is a NaN."""
    v32, v16 = (("i32", "i16") if not lanes else (f"<{lanes} x i32>", f"<{lanes} x i16>"))
    sf = f"<{lanes} x float>" if lanes else "float"
    s16 = splat(lanes, "i32 16") if lanes else "16"
    s1 = splat(lanes, "i32 1") if lanes else "1"
    s32767 = splat(lanes, "i32 32767") if lanes else "32767"
    out.append(f"  %n{dst}u = bitcast {sf} {tok} to {v32}\n")
    out.append(f"  %n{dst}h = lshr {v32} %n{dst}u, {s16}\n")
    out.append(f"  %n{dst}l = and {v32} %n{dst}h, {s1}\n")
    out.append(f"  %n{dst}a = add {v32} %n{dst}u, {s32767}\n")
    out.append(f"  %n{dst}r = add {v32} %n{dst}a, %n{dst}l\n")
    out.append(f"  %n{dst}t = lshr {v32} %n{dst}r, {s16}\n")
    out.append(f"  %n{dst}b = trunc {v32} %n{dst}t to {v16}\n")
    vec = (lambda t, v: splat(lanes, f"{t} {v}")) if lanes else (lambda t, v: str(v))
    out.append(f"  %n{dst}m = and {v32} %n{dst}u, {vec('i32', 0x7FFFFFFF)}\n")
    out.append(f"  %n{dst}c = icmp ugt {v32} %n{dst}m, {vec('i32', 0x7F800000)}\n")
    i1 = f"<{lanes} x i1>" if lanes else "i1"
    out.append(f"  %{dst} = select {i1} %n{dst}c, {v16} {vec('i16', 0x7FC0)}, {v16} %n{dst}b\n")


def f64_hex(bits16):
    """The LLVM hex spelling of a bf16 bit pattern as a float constant. Hex float constants print through the
    exact f64 bit pattern (16 digits), the one form every LLVM text parser takes; the short float-width form is
    rejected by both the clspv LLVM and current clang. NaN payloads do not survive the widening, so a NaN becomes
    the quiet double pattern."""
    import struct
    f32 = struct.unpack(">f", struct.pack(">I", bits16 << 16))[0]
    return "0x{:016X}".format(struct.unpack(">Q", struct.pack(">d", f32))[0])


def widen_tok(tok, name, lanes, out, typed=False):
    """Operand token for a float op: constants convert in place, registers get widened. With typed=True the
    operand carries its float type spelling (intrinsic call arguments need it)."""
    if tok.startswith("0xH"):
        const = f64_hex(int(tok[3:], 16))
        const = splat(lanes, f"float {const}") if lanes else const
        return f"float {const}" if typed else const
    m = re.fullmatch(r"[-+]?(inf|[qs]?nan)(?:\(0x[0-9A-Fa-f]+\))?", tok)
    if m:
        # clang 23 spells the infinity and NaN constants literally; hex float constants must carry the exact
        # f64 pattern, so both go through the bit widening like any other constant.
        bits16 = 0x7F80 if m.group(1) == "inf" else 0x7FC0
        if tok.startswith("-"):
            bits16 |= 0x8000
        const = f64_hex(bits16)
        const = splat(lanes, f"float {const}") if lanes else const
        return f"float {const}" if typed else const
    if re.fullmatch(r"[-\d.e+]+", tok):
        const = splat(lanes, f"float {tok}") if lanes else tok
        return f"float {const}" if typed else const
    widen_value(name, tok, lanes, out)
    reg = f"%{name}"
    return f"{f'<{lanes} x float>' if lanes else 'float'} {reg}" if typed else reg


def arg_tokens(rest):
    """Split a call argument list on top-level commas (vector constants contain commas)."""
    args, depth, cur = [], 0, ""
    for ch in rest:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        args.append(cur.strip())
    return args


def bitcast_tok(tok, lanes):
    """The operand of a same-width bfloat<->i16 bitcast, respelled when it carried a bfloat constant spelling."""
    if tok.startswith("0xH"):
        return str(int(tok[3:], 16))
    if re.fullmatch(r"-?\d+\.\d+e[+-]\d+|-?\d+\.\d+|[-+]?inf|[-+]?[qs]?nan(?:\(0x[0-9A-Fa-f]+\))?", tok):
        return str(bf16_bits(tok))
    if tok == "zeroinitializer" and not lanes:
        return "0"
    return tok


def bf16_bits(dec):
    """The bf16 bit pattern of a float spelling (exact: LLVM prints bf16 values, which widen losslessly); any NaN is 0x7FC0."""
    import struct
    if "nan" in dec:
        return 0x7FC0
    f = struct.unpack(">I", struct.pack(">f", float(dec)))[0]
    if f != f:
        return 0x7FC0
    return (f + 0x7FFF + ((f >> 16) & 1)) >> 16


def main():
    if len(sys.argv) != 2:
        die("usage: bfloat_to_i16.py FILE.ll")
    p = pathlib.Path(sys.argv[1])
    txt = p.read_text()
    # A bare bfloat type token. Names like %struct.bfloat (the pre-typedef shim's struct) are not LLVM
    # bfloat types; clspv already accepts them, so leave such modules untouched.
    bare = re.compile(r"(?<![\w.])bfloat\b")
    if not bare.search(txt):
        return
    out = []
    serial = 0
    rx_binop = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*(fadd|fsub|fmul|fdiv|frem)\s+{VT}\s+(\S+)\s*,\s*(\S+)\s*$")
    rx_fneg = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fneg\s+{VT}\s+(\S+)\s*$")
    rx_fcmp = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fcmp\s+(\w+)\s+{VT}\s+(\S+)\s*,\s*(\S+)\s*$")
    rx_fpext = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fpext\s+{VT}\s+(\S+)\s+to\s+((?:<\d+ x )?(?:float|double)(?: x \d+)?>?)\s*$")
    rx_fptrunc = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fptrunc\s+((?:<\d+ x )?(?:float|double)(?: x \d+)?>?)\s+(\S+)\s+to\s+{VT}\s*$")
    rx_call = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*call\s+{VT}\s+(@llvm\.[\w.]+)\((.*)\)\s*$")
    rx_decl = re.compile(rf"^declare\s+{VT}\s+(@llvm\.[\w.]+)\(([^)]*)\)\s*(#.*)?$")
    rx_hex = re.compile(r"\bbfloat 0xH([0-9A-Fa-f]{4})\b")
    float_intrinsics = set(re.findall(r"^declare\s+\S+\s+(@llvm\.[\w.]+)\(", txt, flags=re.M))

    def const_hex(mm):
        return f"i16 {int(mm.group(1), 16)}"

    for ln in txt.splitlines(keepends=True):
        code = ln.split(";")[0]
        if "bfloat" not in code:
            out.append(ln)
            continue
        m = rx_binop.match(code)
        if m:
            serial += 1
            dst, op, lanes, a, b = m.group(1), m.group(2), int(m.group(3) or 0), m.group(5), m.group(6)
            ta = widen_tok(a, f"bin{serial}a", lanes, out)
            tb = widen_tok(b, f"bin{serial}b", lanes, out)
            vf = f"<{lanes} x float>" if lanes else "float"
            out.append(f"  %bin{serial} = {op} {vf} {ta}, {tb}\n")
            narrow_value(dst, f"%bin{serial}", lanes, out)
            continue
        m = rx_fneg.match(code)
        if m:
            serial += 1
            dst, lanes, a = m.group(1), int(m.group(2) or 0), m.group(4)
            ta = widen_tok(a, f"fn{serial}a", lanes, out)
            vf = f"<{lanes} x float>" if lanes else "float"
            out.append(f"  %fn{serial} = fneg {vf} {ta}\n")
            narrow_value(dst, f"%fn{serial}", lanes, out)
            continue
        m = rx_fcmp.match(code)
        if m:
            serial += 1
            dst, pred, lanes, a, b = m.group(1), m.group(2), int(m.group(3) or 0), m.group(5), m.group(6)
            ta = widen_tok(a, f"fc{serial}a", lanes, out)
            tb = widen_tok(b, f"fc{serial}b", lanes, out)
            vf = f"<{lanes} x float>" if lanes else "float"
            out.append(f"  %{dst} = fcmp {pred} {vf} {ta}, {tb}\n")
            continue
        m = rx_fpext.match(code)
        if m:
            dst, lanes, tok, ty = m.group(1), int(m.group(2) or 0), m.group(4), m.group(5)
            tl = re.match(r"<(\d+) x", ty)
            if int(tl.group(1) if tl else 0) != lanes:
                die(f"fpext changes the lane count: {code.strip()}")
            if "double" in ty:
                # bf16 widens exactly to float; a further fpext carries it to double losslessly.
                # The float step's name starts with a letter: LLVM's lexer reads a name that
                # starts with a digit as a value number, so %7w would be value 7 plus a stray w.
                widen_value(f"f{dst}w", tok, lanes, out)
                vf = f"<{lanes} x float>" if lanes else "float"
                out.append(f"  %{dst} = fpext {vf} %f{dst}w to {ty}\n")
            else:
                widen_value(dst, tok, lanes, out)
            continue
        m = rx_fptrunc.match(code)
        if m:
            dst, ty, tok, lanes = m.group(1), m.group(2), m.group(3), int(m.group(4) or 0)
            tl = re.match(r"<(\d+) x", ty)
            if int(tl.group(1) if tl else 0) != lanes:
                die(f"fptrunc changes the lane count: {code.strip()}")
            if "double" in ty:
                # like every conversion here the double narrows through float: the one boundary where a
                # double-rounded result differs from a direct double->bf16 round is the shim's model
                serial += 1
                vf = f"<{lanes} x float>" if lanes else "float"
                out.append(f"  %dt{serial} = fptrunc {ty} {tok} to {vf}\n")
                narrow_value(dst, f"%dt{serial}", lanes, out)
            else:
                narrow_value(dst, tok, lanes, out)
            continue
        m = re.match(rf"^\s*%([\w.$.-]+)\s*=\s*([su])itofp\s+((?:<\d+ x )?i\d+>?)\s+(\S+)\s+to\s+{VT}\s*$", code)
        if m:
            serial += 1
            dst, sx, ity, tok, lanes = m.group(1), m.group(2), m.group(3), m.group(4), int(m.group(5) or 0)
            vf = f"<{lanes} x float>" if lanes else "float"
            out.append(f"  %if{serial} = {sx}itofp {ity} {tok} to {vf}\n")
            narrow_value(dst, f"%if{serial}", lanes, out)
            continue
        m = re.match(rf"^\s*%([\w.$.-]+)\s*=\s*(fptosi|fptoui)\s+{VT}\s+(\S+)\s+to\s+((?:<\d+ x )?i\d+>?)\s*$", code)
        if m:
            serial += 1
            dst, op, lanes, tok, ity = m.group(1), m.group(2), int(m.group(3) or 0), m.group(5), m.group(6)
            widen_value(f"fp{serial}", tok, lanes, out)
            sf = f"<{lanes} x float>" if lanes else "float"
            out.append(f"  %{dst} = {op} {sf} %fp{serial} to {ity}\n")
            continue
        # bitcast bfloat <-> i16 is a same-width copy: after the respell both sides would name i16, which no
        # parser accepts as a bitcast. An `or` with zero keeps the value and its name.
        m = re.match(rf"^\s*%([\w.$.-]+)\s*=\s*bitcast\s+{VT}\s+(\S+)\s+to\s+((?:<\d+ x )?i16>?)\s*$", code)
        if m:
            dst, lanes, tok, ty = m.group(1), int(m.group(2) or 0), m.group(4), m.group(5)
            v16 = f"<{lanes} x i16>" if lanes else "i16"
            if ty != v16:
                die(f"bitcast width mismatch: {code.strip()}")
            out.append(f"  %{dst} = or {v16} {bitcast_tok(tok, lanes)}, {'zeroinitializer' if lanes else '0'}\n")
            continue
        m = re.match(rf"^\s*%([\w.$.-]+)\s*=\s*bitcast\s+((?:<\d+ x )?i16>?)\s+(\S+)\s+to\s+{VT}\s*$", code)
        if m:
            dst, ty, tok, lanes = m.group(1), m.group(2), m.group(3), int(m.group(4) or 0)
            v16 = f"<{lanes} x i16>" if lanes else "i16"
            if ty != v16:
                die(f"bitcast width mismatch: {code.strip()}")
            out.append(f"  %{dst} = or {v16} {bitcast_tok(tok, lanes)}, {'zeroinitializer' if lanes else '0'}\n")
            continue
        m = rx_call.match(code)
        if m and ".bf16" in m.group(4):
            serial += 1
            dst, lanes, callee, argstr = m.group(1), int(m.group(2) or 0), m.group(4), m.group(5)
            newname = callee.replace(".bf16", f".v{lanes}f32" if lanes else ".f32")
            if newname == callee:
                die(f"unsupported intrinsic spelling: {code.strip()}")
            wargs = []
            for i, ar in enumerate(arg_tokens(argstr)):
                am = re.match(rf"^{VT}\s+(\S+)$", ar)
                if am and am.group(2) == "bfloat":
                    wargs.append(widen_tok(am.group(3), f"cl{serial}x{i}", int(am.group(1) or 0), out, typed=True))
                else:
                    wargs.append(re.sub(r"\bbfloat\b", "i16", ar))
            vf = f"<{lanes} x float>" if lanes else "float"
            out.append(f"  %bfcl{serial} = call {vf} {newname}({', '.join(wargs)})\n")
            narrow_value(dst, f"%bfcl{serial}", lanes, out)
            continue
        m = rx_decl.match(code)
        if m and ".bf16" in m.group(3):
            lanes, callee, params = int(m.group(1) or 0), m.group(3), m.group(4)
            vf = f"<{lanes} x float>" if lanes else "float"
            newname = callee.replace(".bf16", f".v{lanes}f32" if lanes else ".f32")
            nparams = len(arg_tokens(params)) if params.strip() else 0
            if newname not in float_intrinsics:
                attrs = m.group(5)
                out.append(f"declare {vf} {newname}({', '.join([vf] * nparams)}){' ' + attrs if attrs else ''}\n")
            continue
        if re.search(r"\b(fadd|fsub|fmul|fdiv|frem|fneg|fcmp|fpext|fptrunc|fptosi|fptoui|[su]itofp)\b", code):
            die(f"unhandled float op on a bfloat: {code.strip()}")
        if "@llvm." in code and ".bf16" in code:
            die(f"unhandled llvm intrinsic at bfloat: {code.strip()}")
        ln = rx_hex.sub(const_hex, ln)
        # clang 23 also spells a float constant as a bare integer wherever the
        # type keyword already sits (`bfloat 1` is 1.0). Retyped to i16 the
        # literal would read as the bit pattern 0x0001 instead of 0x3F80:
        # 1.0 would come back as a subnormal. Respell through bf16_bits (an
        # integer-looking "-0" is -0.0, which keeps its sign through float()). The
        # lookahead keeps the integer pattern out of a decimal head: `bfloat 1.000000e+00`
        # is the float spelling already and must reach the decimal pass untouched.
        ln = re.sub(r"\bbfloat (-?\d+)(?![\w.])", lambda mm: f"i16 {bf16_bits(mm.group(1))}", ln)
        if re.match(r"^\s*%[\w.$.-]+ = phi (?:<\d+ x )?bfloat", code):
            # The phi incoming position carries no type keyword at all:
            # `phi bfloat [ 1, %bb ]` means 1.0 the same way. respell_phi
            # covers `phi float`; a bfloat phi reaches it already spelled
            # i16, where the integer literal is valid but wrong, so the
            # incoming is respelled here while the type still says bfloat.
            ln = re.sub(r"\[ (-?\d+), ", lambda mm: f"[ {bf16_bits(mm.group(1))}, ", ln)
        ln = re.sub(r"\bbfloat\b", "i16", ln)
        # Bare constants inherit the instruction's (former bfloat, now i16) type: phi incomings and select arms
        # spelled as decimal floats or bare 0xHhhhh. Skip literals carrying an explicit float type keyword.
        ln = re.sub(r"(?<![\w.])(?<!float )(?<!double )(?<!half )0xH([0-9A-Fa-f]{4})\b",
                    lambda mm: str(int(mm.group(1), 16)), ln)
        # clang 23 signs its literals (`+inf`) and names NaNs `+qnan`, `+snan(0x1)` or `+nan(0x3F)`; all of it is the literal.
        ln = re.sub(r"(?<![\w.])(?<!float )(?<!double )(?<!half )"
                    r"(-?\d+\.\d+e[+-]\d+|-?\d+\.\d+|[-+]?inf|[-+]?[qs]?nan(?:\(0x[0-9A-Fa-f]+\))?)(?![\w.(])",
                    lambda mm: str(bf16_bits(mm.group(1))), ln)
        # a same-width bfloat->bfloat bitcast respells to i16->i16, which is valid LLVM
        # (CastInst::castIsValid accepts any two non-pointer types of equal width, the
        # same type included); it keeps the cast as written
        if bare.search(ln.split(";")[0]):
            die(f"unhandled bfloat reference after the rewrite: {ln.strip()}")
        out.append(ln)

    def respell_phi(line):
        # clang 23 writes plain integer constants for float types; older LLVM text parsers (the one inside
        # clspv) reject them in the type-less phi incoming position ("integer/byte constant must have
        # integer/byte type"). Respell bare integer incoming values of float phis as exact float hex.
        m = re.match(r"^(\s*%[\w.$.-]+ = phi (?:<\d+ x )?float(?: x \d+)?\s+)([^\n]*)", line)
        if not m:
            return line

        def pair(mm):
            import struct
            d = struct.unpack(">Q", struct.pack(">d", float(int(mm.group(1)))))[0]
            return f"[ 0x{d:016X}, "

        return m.group(1) + re.sub(r"\[ (-?\d+), ", pair, m.group(2)) + line[m.end():]

    p.write_text("".join(respell_phi(ln) for ln in out))


if __name__ == "__main__":
    main()
