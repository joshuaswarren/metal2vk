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
spelling is representable in f32, the 0xRhhhh or 0xHhhhh spelling shifts left by 16. Anything unparseable
fails loudly instead of being silently retyped. Runs as a text pass between the clang/opt front
end and clspv; a module without a bfloat type is a no-op.

Usage: bfloat_to_i16.py FILE.ll
"""
import math
import pathlib
import re
import struct
import sys

VT = r"(?:<(\d+) x )?(bfloat|float)(?: x \d+)?>?"  # scalar or vector float type, lane count in group 1
FMF = r"(?:(?:nnan|ninf|nsz|arcp|contract|afn|reassoc|fast)\s+)*"
BF16_HEX = ("0xR", "0xH")
BF16_SUFFIX = re.compile(r"\.(?:v\d+)?bf16\b")
BF16_SIGN_INTRINSIC = re.compile(r"^@llvm\.(fabs|copysign)\.(?:v\d+)?bf16$")
SWAP_PRED = {
    "oeq": "oeq", "une": "une", "one": "one", "ueq": "ueq",
    "ord": "ord", "uno": "uno",
    "ogt": "olt", "olt": "ogt", "oge": "ole", "ole": "oge",
    "ugt": "ult", "ult": "ugt", "uge": "ule", "ule": "uge",
}


def die(msg):
    sys.exit("bfloat_to_i16: " + msg)


def splat(lanes, text):
    return "<" + ", ".join([text] * lanes) + ">"


def i16_mask(lanes, value):
    return splat(lanes, f"i16 {value}") if lanes else str(value)


def bf16_i16_tok(tok, lanes):
    """An i16 operand spelling for a bfloat register or scalar/zero literal, or None for complex vector constants."""
    if tok.startswith("%"):
        return tok
    if tok == "zeroinitializer":
        return "zeroinitializer" if lanes else "0"
    if lanes:
        return None
    if tok.startswith(BF16_HEX):
        return str(int(tok[3:], 16))
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]\d+)?|[-+]?inf|[-+]?[qs]?nan(?:\(0x[0-9A-Fa-f]+\))?", tok):
        return str(bf16_bits(tok))
    return None


def bf16_const_bits(tok, lanes, is_float_ty=False):
    """Parse a scalar or uniform-splat non-NaN constant that is exact in bf16.
    Returns `(bits16, i16_operand_spelling)` or None."""
    if lanes:
        if tok == "zeroinitializer":
            return 0, "zeroinitializer"
        if tok.startswith("<") and tok.endswith(">"):
            elts = arg_tokens(tok[1:-1])
            if len(elts) == lanes:
                want_ty = "float" if is_float_ty else "bfloat"
                vals = []
                for el in elts:
                    parts = el.split(None, 1)
                    if len(parts) != 2 or parts[0] != want_ty:
                        return None
                    vals.append(parts[1].strip())
                if len(set(vals)) == 1:
                    sc = bf16_const_bits(vals[0], 0, is_float_ty=is_float_ty)
                    if sc is not None:
                        return sc[0], splat(lanes, f"i16 {sc[0]}")
        return None
    if tok == "zeroinitializer":
        return 0, "0"
    if not is_float_ty:
        if tok.startswith(BF16_HEX):
            bits = int(tok[3:], 16)
            return None if (bits & 0x7FFF) > 0x7F80 else (bits, str(bits))
        if re.fullmatch(r"[-+]?inf", tok):
            bits = 0xFF80 if tok.startswith("-") else 0x7F80
            return bits, str(bits)
        if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]\d+)?", tok):
            bits = bf16_bits(tok)
            return None if (bits & 0x7FFF) > 0x7F80 else (bits, str(bits))
        return None
    # Float constant: accept only values representable in bf16 with zero low-16-bit loss.
    if re.fullmatch(r"0x[0-9A-Fa-f]{16}", tok):
        d = struct.unpack(">d", struct.pack(">Q", int(tok, 16)))[0]
        if math.isnan(d):
            return None
        if math.isinf(d):
            bits = 0xFF80 if d < 0 else 0x7F80
            return bits, str(bits)
        try:
            u32 = struct.unpack(">I", struct.pack(">f", d))[0]
        except OverflowError:
            return None
        if (u32 & 0xFFFF) == 0 and struct.unpack(">f", struct.pack(">I", u32))[0] == d:
            bits = u32 >> 16
            return bits, str(bits)
        return None
    if re.fullmatch(r"[-+]?inf", tok):
        bits = 0xFF80 if tok.startswith("-") else 0x7F80
        return bits, str(bits)
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]\d+)?", tok):
        d = float(tok)
        if math.isnan(d):
            return None
        if math.isinf(d):
            bits = 0xFF80 if tok.startswith("-") else 0x7F80
            return bits, str(bits)
        try:
            u32 = struct.unpack(">I", struct.pack(">f", d))[0]
        except OverflowError:
            return None
        if (u32 & 0xFFFF) == 0 and float(struct.unpack(">f", struct.pack(">I", u32))[0]) == d:
            bits = u32 >> 16
            return bits, str(bits)
    return None


def emit_i16_fcmp_same(dst, pred, lanes, reg, serial, out):
    """Lower same-operand bfloat fcmp (`x != x`, `x == x`, `uno`, `ord`, ...) to 2 i16 ops."""
    v16 = f"<{lanes} x i16>" if lanes else "i16"
    if pred in ("uno", "une", "ult", "ugt"):
        out.append(f"  %fc{serial}m = and {v16} {reg}, {i16_mask(lanes, 0x7FFF)}\n")
        out.append(f"  %{dst} = icmp ugt {v16} %fc{serial}m, {i16_mask(lanes, 0x7F80)}\n")
        return True
    if pred in ("ord", "oeq", "ole", "oge"):
        out.append(f"  %fc{serial}m = and {v16} {reg}, {i16_mask(lanes, 0x7FFF)}\n")
        out.append(f"  %{dst} = icmp ule {v16} %fc{serial}m, {i16_mask(lanes, 0x7F80)}\n")
        return True
    return False


def emit_i16_fcmp_const(dst, pred, lanes, reg, bits16, const_i16_tok, serial, out):
    """Lower bfloat fcmp against +/-0.0 (all 14 predicates) or exact non-zero finite/+/-inf
    constants (oeq/une/uno/ord) directly to 16-bit integer ops without widening to float."""
    if (bits16 & 0x7FFF) > 0x7F80:
        return False
    v16 = f"<{lanes} x i16>" if lanes else "i16"
    i1 = f"<{lanes} x i1>" if lanes else "i1"
    if (bits16 & 0x7FFF) == 0:
        if pred in ("oeq", "une"):
            op = "eq" if pred == "oeq" else "ne"
            out.append(f"  %fc{serial}m = and {v16} {reg}, {i16_mask(lanes, 0x7FFF)}\n")
            out.append(f"  %{dst} = icmp {op} {v16} %fc{serial}m, {i16_mask(lanes, 0)}\n")
            return True
        if pred in ("uno", "ord"):
            op = "ugt" if pred == "uno" else "ule"
            out.append(f"  %fc{serial}m = and {v16} {reg}, {i16_mask(lanes, 0x7FFF)}\n")
            out.append(f"  %{dst} = icmp {op} {v16} %fc{serial}m, {i16_mask(lanes, 0x7F80)}\n")
            return True
        if pred in ("ogt", "ule"):
            op = "ult" if pred == "ogt" else "uge"
            out.append(f"  %fc{serial}s = add {v16} {reg}, {i16_mask(lanes, 0xFFFF)}\n")
            out.append(f"  %{dst} = icmp {op} {v16} %fc{serial}s, {i16_mask(lanes, 0x7F80)}\n")
            return True
        if pred in ("olt", "uge"):
            op = "ult" if pred == "olt" else "uge"
            out.append(f"  %fc{serial}s = add {v16} {reg}, {i16_mask(lanes, 0x7FFF)}\n")
            out.append(f"  %{dst} = icmp {op} {v16} %fc{serial}s, {i16_mask(lanes, 0x7F80)}\n")
            return True
        if pred in ("oge", "ult"):
            op1, op2, comb = ("ule", "eq", "or") if pred == "oge" else ("ugt", "ne", "and")
            out.append(f"  %fc{serial}a = icmp {op1} {v16} {reg}, {i16_mask(lanes, 0x7F80)}\n")
            out.append(f"  %fc{serial}b = icmp {op2} {v16} {reg}, {i16_mask(lanes, 0x8000)}\n")
            out.append(f"  %{dst} = {comb} {i1} %fc{serial}a, %fc{serial}b\n")
            return True
        if pred in ("ole", "ugt"):
            op1, op2, comb = ("ule", "eq", "or") if pred == "ole" else ("ugt", "ne", "and")
            out.append(f"  %fc{serial}n = xor {v16} {reg}, {i16_mask(lanes, 0x8000)}\n")
            out.append(f"  %fc{serial}a = icmp {op1} {v16} %fc{serial}n, {i16_mask(lanes, 0x7F80)}\n")
            out.append(f"  %fc{serial}b = icmp {op2} {v16} {reg}, {i16_mask(lanes, 0)}\n")
            out.append(f"  %{dst} = {comb} {i1} %fc{serial}a, %fc{serial}b\n")
            return True
        if pred in ("one", "ueq"):
            op = "ult" if pred == "one" else "uge"
            out.append(f"  %fc{serial}m = and {v16} {reg}, {i16_mask(lanes, 0x7FFF)}\n")
            out.append(f"  %fc{serial}s = add {v16} %fc{serial}m, {i16_mask(lanes, 0xFFFF)}\n")
            out.append(f"  %{dst} = icmp {op} {v16} %fc{serial}s, {i16_mask(lanes, 0x7F80)}\n")
            return True
        return False
    # Non-zero finite or +/-inf: unique bf16 bit pattern.
    if pred == "oeq":
        out.append(f"  %{dst} = icmp eq {v16} {reg}, {const_i16_tok}\n")
        return True
    if pred == "une":
        out.append(f"  %{dst} = icmp ne {v16} {reg}, {const_i16_tok}\n")
        return True
    if pred in ("uno", "ord"):
        op = "ugt" if pred == "uno" else "ule"
        out.append(f"  %fc{serial}m = and {v16} {reg}, {i16_mask(lanes, 0x7FFF)}\n")
        out.append(f"  %{dst} = icmp {op} {v16} %fc{serial}m, {i16_mask(lanes, 0x7F80)}\n")
        return True
    return False


def try_lower_i16_fcmp(dst, pred, lanes, a, b, is_float_ty, fpext_src, serial, out):
    if is_float_ty:
        ha, hb = fpext_src.get(a), fpext_src.get(b)
        ra = ha[1] if (ha is not None and ha[0] == lanes) else None
        rb = hb[1] if (hb is not None and hb[0] == lanes) else None
    else:
        ra = a if a.startswith("%") else None
        rb = b if b.startswith("%") else None
    if ra is not None and rb is not None and ra == rb:
        return emit_i16_fcmp_same(dst, pred, lanes, ra, serial, out)
    if ra is not None and rb is None:
        c = bf16_const_bits(b, lanes, is_float_ty=is_float_ty)
        if c is not None:
            return emit_i16_fcmp_const(dst, pred, lanes, ra, c[0], c[1], serial, out)
    if rb is not None and ra is None and pred in SWAP_PRED:
        c = bf16_const_bits(a, lanes, is_float_ty=is_float_ty)
        if c is not None:
            return emit_i16_fcmp_const(dst, SWAP_PRED[pred], lanes, rb, c[0], c[1], serial, out)
    return False


def resolve_float_to_i16_expr(tok, lanes, fpext_src, float_sign_op, float_select_op, depth=0):
    """Resolve a promoted float SSA value (or exact bf16 float constant) back to an i16 expression
    tree of fpext leaves, exact constants, bitwise sign ops, and selects (bounded depth)."""
    hit = fpext_src.get(tok)
    if hit is not None and hit[0] == lanes:
        return ("atom", hit[1])
    if depth < 4:
        sig = float_sign_op.get(tok)
        if sig is not None and sig[1] == lanes:
            return ("sign", sig[0], sig[2])
        sel = float_select_op.get(tok)
        if sel is not None and sel[0] == lanes:
            _, cty, cond, t_tok, f_tok = sel
            te = resolve_float_to_i16_expr(t_tok, lanes, fpext_src, float_sign_op, float_select_op, depth + 1)
            fe = resolve_float_to_i16_expr(f_tok, lanes, fpext_src, float_sign_op, float_select_op, depth + 1)
            if te is not None and fe is not None:
                return ("select", cty, cond, te, fe)
    c = bf16_const_bits(tok, lanes, is_float_ty=True)
    if c is not None:
        return ("atom", c[1])
    return None


def emit_i16_expr(dst, lanes, expr, serial_box, out):
    v16 = f"<{lanes} x i16>" if lanes else "i16"
    kind = expr[0]
    if kind == "atom":
        out.append(f"  %{dst} = or {v16} {expr[1]}, {'zeroinitializer' if lanes else '0'}\n")
        return
    if kind == "sign":
        serial_box[0] += 1
        emit_bitwise_sign(dst, expr[1], lanes, expr[2], serial_box[0], out)
        return
    if kind == "select":
        _, cty, cond, te, fe = expr
        if te[0] == "atom":
            t_tok = te[1]
        else:
            serial_box[0] += 1
            t_name = f"sel{serial_box[0]}"
            emit_i16_expr(t_name, lanes, te, serial_box, out)
            t_tok = f"%{t_name}"
        if fe[0] == "atom":
            f_tok = fe[1]
        else:
            serial_box[0] += 1
            f_name = f"sel{serial_box[0]}"
            emit_i16_expr(f_name, lanes, fe, serial_box, out)
            f_tok = f"%{f_name}"
        out.append(f"  %{dst} = select {cty} {cond}, {v16} {t_tok}, {v16} {f_tok}\n")
        return
    die(f"unknown i16 expr kind: {kind}")


def emit_bitwise_sign(dst, op, lanes, srcs, serial, out):
    """Emit exact 16-bit bitwise IEEE-754 sign operations (fneg, fabs, copysign) directly on i16 bits."""
    v16 = f"<{lanes} x i16>" if lanes else "i16"
    if op == "fneg":
        out.append(f"  %{dst} = xor {v16} {srcs[0]}, {i16_mask(lanes, 0x8000)}\n")
    elif op == "fabs":
        out.append(f"  %{dst} = and {v16} {srcs[0]}, {i16_mask(lanes, 0x7FFF)}\n")
    elif op == "copysign":
        out.append(f"  %cs{serial}m = and {v16} {srcs[0]}, {i16_mask(lanes, 0x7FFF)}\n")
        out.append(f"  %cs{serial}s = and {v16} {srcs[1]}, {i16_mask(lanes, 0x8000)}\n")
        out.append(f"  %{dst} = or {v16} %cs{serial}m, %cs{serial}s\n")
    else:
        die(f"unknown bitwise sign op: {op}")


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
    if tok.startswith(BF16_HEX):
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
    if tok.startswith(BF16_HEX):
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
    fpext_src = {}
    float_sign_op = {}
    float_select_op = {}
    rx_binop = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*(fadd|fsub|fmul|fdiv|frem)\s+{FMF}{VT}\s+(\S+)\s*,\s*(\S+)\s*$")
    rx_fneg = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fneg\s+{FMF}{VT}\s+(\S+)\s*$")
    rx_fcmp = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fcmp\s+{FMF}(\w+)\s+{VT}\s+(\S+|<[^>]+>)\s*,\s*(\S+|<[^>]+>)\s*$")
    rx_fpext = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fpext\s+{VT}\s+(\S+)\s+to\s+((?:<\d+ x )?(?:float|double)(?: x \d+)?>?)\s*$")
    rx_fptrunc = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fptrunc\s+((?:<\d+ x )?(?:float|double)(?: x \d+)?>?)\s+(\S+)\s+to\s+{VT}\s*$")
    rx_call = re.compile(
        rf"^\s*%([\w.$.-]+)\s*=\s*(?:(?:tail|musttail|notail)\s+)?call\s+{FMF}{VT}\s+(@llvm\.[\w.]+)\((.*)\)(?:\s+#\d+)?\s*$"
    )
    rx_decl = re.compile(rf"^declare\s+{VT}\s+(@llvm\.[\w.]+)\(([^)]*)\)\s*(#.*)?$")
    rx_float_fneg = re.compile(rf"^\s*%([\w.$.-]+)\s*=\s*fneg\s+{FMF}(?:<(\d+) x )?float>?\s+(%[\w.$.-]+)\s*$")
    rx_float_fabs = re.compile(
        rf"^\s*%([\w.$.-]+)\s*=\s*(?:(?:tail|musttail|notail)\s+)?call\s+{FMF}(?:spir_func\s+)?(?:<(\d+) x )?float>?\s+"
        rf"(?:@llvm\.fabs\.(?:v\d+)?f32|@_Z4fabs(?:f|Dv\d+_f))\((?:<(\d+) x )?float>?\s+(?:noundef\s+)?(%[\w.$.-]+)\)(?:\s+#\d+)?\s*$"
    )
    rx_float_copysign = re.compile(
        rf"^\s*%([\w.$.-]+)\s*=\s*(?:(?:tail|musttail|notail)\s+)?call\s+{FMF}(?:spir_func\s+)?(?:<(\d+) x )?float>?\s+"
        rf"(?:@llvm\.copysign\.(?:v\d+)?f32|@_Z8copysign(?:ff|Dv\d+_fS_))\("
        rf"(?:<(\d+) x )?float>?\s+(?:noundef\s+)?(%[\w.$.-]+)\s*,\s*"
        rf"(?:<(\d+) x )?float>?\s+(?:noundef\s+)?(%[\w.$.-]+)\)(?:\s+#\d+)?\s*$"
    )
    rx_float_fcmp = re.compile(
        rf"^\s*%([\w.$.-]+)\s*=\s*fcmp\s+{FMF}(\w+)\s+(?:<(\d+) x )?float>?\s+(\S+|<[^>]+>)\s*,\s*(\S+|<[^>]+>)\s*$"
    )
    rx_float_select = re.compile(
        rf"^\s*%([\w.$.-]+)\s*=\s*select\s+{FMF}((?:<\d+ x )?i1>?)\s+(\S+)\s*,\s*"
        rf"(?:<(\d+) x )?float>?\s+(\S+|<[^>]+>)\s*,\s*(?:<(\d+) x )?float>?\s+(\S+|<[^>]+>)\s*$"
    )
    rx_hex = re.compile(r"\bbfloat 0x[RH]([0-9A-Fa-f]{4})\b")
    float_intrinsics = set(re.findall(r"^declare\s+\S+\s+(@llvm\.[\w.]+)\(", txt, flags=re.M))

    def const_hex(mm):
        return f"i16 {int(mm.group(1), 16)}"

    for ln in txt.splitlines(keepends=True):
        code = ln.split(";")[0]
        if code.lstrip().startswith("define "):
            fpext_src.clear()
            float_sign_op.clear()
            float_select_op.clear()
        if "bfloat" not in code:
            if fpext_src:
                mf = rx_float_fcmp.match(code)
                if mf:
                    dst, pred, lanes, a, b = mf.group(1), mf.group(2), int(mf.group(3) or 0), mf.group(4), mf.group(5)
                    if try_lower_i16_fcmp(dst, pred, lanes, a, b, True, fpext_src, serial + 1, out):
                        serial += 1
                        continue
                mf = rx_float_select.match(code)
                if mf:
                    dst, cty, cond = mf.group(1), mf.group(2), mf.group(3)
                    tl, t_tok, fl, f_tok = int(mf.group(4) or 0), mf.group(5), int(mf.group(6) or 0), mf.group(7)
                    if tl == fl:
                        float_select_op[f"%{dst}"] = (tl, cty, cond, t_tok, f_tok)
                else:
                    mf = rx_float_fneg.match(code)
                    if mf:
                        dst, lanes, src = mf.group(1), int(mf.group(2) or 0), mf.group(3)
                        hit = fpext_src.get(src)
                        if hit is not None and hit[0] == lanes:
                            float_sign_op[f"%{dst}"] = ("fneg", lanes, (hit[1],))
                    else:
                        mf = rx_float_fabs.match(code)
                        if mf:
                            dst, lanes, alanes, src = mf.group(1), int(mf.group(2) or 0), int(mf.group(3) or 0), mf.group(4)
                            hit = fpext_src.get(src)
                            if lanes == alanes and hit is not None and hit[0] == lanes:
                                float_sign_op[f"%{dst}"] = ("fabs", lanes, (hit[1],))
                        else:
                            mf = rx_float_copysign.match(code)
                            if mf:
                                dst = mf.group(1)
                                lanes = int(mf.group(2) or 0)
                                al, a, bl, b = int(mf.group(3) or 0), mf.group(4), int(mf.group(5) or 0), mf.group(6)
                                ha, hb = fpext_src.get(a), fpext_src.get(b)
                                if lanes == al == bl and ha is not None and hb is not None and ha[0] == hb[0] == lanes:
                                    float_sign_op[f"%{dst}"] = ("copysign", lanes, (ha[1], hb[1]))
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
            i16_a = bf16_i16_tok(a, lanes)
            if i16_a is not None:
                emit_bitwise_sign(dst, "fneg", lanes, (i16_a,), serial, out)
            else:
                ta = widen_tok(a, f"fn{serial}a", lanes, out)
                vf = f"<{lanes} x float>" if lanes else "float"
                out.append(f"  %fn{serial} = fneg {vf} {ta}\n")
                narrow_value(dst, f"%fn{serial}", lanes, out)
            continue
        m = rx_fcmp.match(code)
        if m:
            serial += 1
            dst, pred, lanes, a, b = m.group(1), m.group(2), int(m.group(3) or 0), m.group(5), m.group(6)
            if try_lower_i16_fcmp(dst, pred, lanes, a, b, False, fpext_src, serial, out):
                continue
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
                i16_tok = bf16_i16_tok(tok, lanes)
                if i16_tok is not None:
                    fpext_src[f"%{dst}"] = (lanes, i16_tok)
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
                fused = float_sign_op.get(tok)
                if fused is not None and fused[1] == lanes:
                    serial += 1
                    emit_bitwise_sign(dst, fused[0], lanes, fused[2], serial, out)
                elif tok in fpext_src or tok in float_select_op:
                    expr = resolve_float_to_i16_expr(tok, lanes, fpext_src, float_sign_op, float_select_op)
                    if expr is not None:
                        sbox = [serial]
                        emit_i16_expr(dst, lanes, expr, sbox, out)
                        serial = sbox[0]
                    else:
                        narrow_value(dst, tok, lanes, out)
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
        if m and BF16_SUFFIX.search(m.group(4)):
            serial += 1
            dst, lanes, callee, argstr = m.group(1), int(m.group(2) or 0), m.group(4), m.group(5)
            sign_m = BF16_SIGN_INTRINSIC.match(callee)
            if sign_m:
                raw_args = arg_tokens(argstr)
                want_n = 1 if sign_m.group(1) == "fabs" else 2
                parsed = []
                if len(raw_args) == want_n:
                    for ar in raw_args:
                        am = re.match(rf"^{VT}\s+(?:noundef\s+)?(\S+)$", ar)
                        if am and am.group(2) == "bfloat" and int(am.group(1) or 0) == lanes:
                            tok16 = bf16_i16_tok(am.group(3), lanes)
                            if tok16 is not None:
                                parsed.append(tok16)
                if len(parsed) == want_n:
                    emit_bitwise_sign(dst, sign_m.group(1), lanes, tuple(parsed), serial, out)
                    continue
            newname = BF16_SUFFIX.sub(f".v{lanes}f32" if lanes else ".f32", callee)
            if newname == callee:
                die(f"unsupported intrinsic spelling: {code.strip()}")
            wargs = []
            for i, ar in enumerate(arg_tokens(argstr)):
                am = re.match(rf"^{VT}\s+(?:noundef\s+)?(\S+)$", ar)
                if am and am.group(2) == "bfloat":
                    wargs.append(widen_tok(am.group(3), f"cl{serial}x{i}", int(am.group(1) or 0), out, typed=True))
                else:
                    wargs.append(re.sub(r"\bbfloat\b", "i16", ar))
            vf = f"<{lanes} x float>" if lanes else "float"
            out.append(f"  %bfcl{serial} = call {vf} {newname}({', '.join(wargs)})\n")
            narrow_value(dst, f"%bfcl{serial}", lanes, out)
            continue
        m = rx_decl.match(code)
        if m and BF16_SUFFIX.search(m.group(3)):
            lanes, callee, params = int(m.group(1) or 0), m.group(3), m.group(4)
            if BF16_SIGN_INTRINSIC.match(callee):
                continue
            vf = f"<{lanes} x float>" if lanes else "float"
            newname = BF16_SUFFIX.sub(f".v{lanes}f32" if lanes else ".f32", callee)
            nparams = len(arg_tokens(params)) if params.strip() else 0
            if newname not in float_intrinsics:
                attrs = m.group(5)
                out.append(f"declare {vf} {newname}({', '.join([vf] * nparams)}){' ' + attrs if attrs else ''}\n")
            continue
        if re.search(r"\b(fadd|fsub|fmul|fdiv|frem|fneg|fcmp|fpext|fptrunc|fptosi|fptoui|[su]itofp)\b", code):
            die(f"unhandled float op on a bfloat: {code.strip()}")
        if "@llvm." in code and BF16_SUFFIX.search(code):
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
        # spelled as decimal floats or bare hex. Skip literals carrying an explicit float type keyword.
        ln = re.sub(r"(?<![\w.])(?<!float )(?<!double )(?<!half )0x[RH]([0-9A-Fa-f]{4})\b",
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
