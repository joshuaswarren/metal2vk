"""Exact CPU references for m2v-test.py's cases/*.metal checks, in plain Python (no numpy) so CI tests them directly.

fma_ref is IEEE binary32 fma from exact rational arithmetic rounded once; in_half_domain is the input domain on which
any correct fma, fused or not, must equal it; lcg_coeffs gives the k-step map of dispatch_attribution.metal's LCG."""
import fractions
import math
import struct

F = fractions.Fraction


def f32_round(x, negative_zero=False):
    """Exact rational x rounded once to binary32: nearest, ties to even, subnormals, overflow to inf."""
    if x == 0:
        return -0.0 if negative_zero else 0.0
    m = abs(x)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    e -= F(2) ** e > m  # now 2^e <= m < 2^(e+1)
    q = F(2) ** (max(e, -126) - 23)  # one unit in the last place, fixed below the normal range
    v = round(m / q) * q  # Fraction rounding is half-to-even
    return (-1.0 if x < 0 else 1.0) * (math.inf if v >= 2 ** 128 else float(v))


def fma_ref(a, b, c):
    """IEEE fma(a, b, c) in binary32 (a, b, c binary32 values). An exact zero is -0 only when a*b and c are both -0."""
    neg = math.copysign(1, a) * math.copysign(1, b) < 0 and math.copysign(1, c) < 0 and a * b == 0 and c == 0
    return f32_round(F(a) * F(b) + F(c), neg)


def is_f32(v):
    return math.isfinite(v) and struct.unpack("<f", struct.pack("<f", v))[0] == v


def is_f16(v):
    try:
        return math.isfinite(v) and struct.unpack("<e", struct.pack("<e", v))[0] == v
    except OverflowError:
        return False


def in_half_domain(a, b, c):
    """The finite-half domain of an FP16 GEMV with an FP32 accumulator: a and b finite FP16 values, c a finite
    binary32 multiple of 2^-48 with |c| <= 2^64, and a*b + c not exactly zero. Then a*b (at most 22 significant bits,
    between 2^-48 and 2^32 in magnitude) is exact in binary32, so fma(a, b, c) equals the single correctly rounded
    add fl(a*b) + c whether the device fuses or not; every nonzero result is a multiple of 2^-48, so no subnormal
    and no overflow arise. An exact-zero result is excluded: its sign is not defined without SignedZeroInfNanPreserve."""
    c_ok = is_f32(c) and abs(c) <= 2.0 ** 64 and (F(c) * 2 ** 48).denominator == 1
    return is_f16(a) and is_f16(b) and c_ok and F(a) * F(b) + F(c) != 0


TINY, MINN, BIG = 2.0 ** -149, 2.0 ** -126, struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]
# FP32 boundaries: subnormal operands and results, signed zeros, overflow, fused cancellation, rounding ties
FMA_GENERAL = [(1 + 2 ** -23, 1 - 2 ** -23, -1.0), (BIG, 2.0, -BIG), (TINY, 1.0, 0.0), (MINN, 0.5, 0.0), (-MINN, 0.5, 0.0),
               (TINY, 0.5, TINY), (-0.0, 1.0, -0.0), (0.0, -1.0, 0.0), (2.0 ** -20, 2.0 ** -20, -(2.0 ** -40)),
               (2.0 ** -70, 2.0 ** -70, 0.0), (-(2.0 ** -70), 2.0 ** -70, 0.0), (MINN, 1.5, -MINN),
               (1 - 2 ** -24, 1 - 2 ** -24, -1.0), (BIG, 2.0, 0.0), (3.0, struct.unpack("<f", struct.pack("<f", 1 / 3))[0], -1.0),
               (TINY, TINY, 0.0)]
# inside in_half_domain: extremes of FP16, its smallest subnormal 2^-24, the 2^-48 lattice, cancellation, a rounding tie
FMA_HALF = [(63.0, 65504.0, 1.0), (2.0 ** -24, -(2.0 ** -24), 2.0 ** -24), (2.0 ** -24, 2.0 ** -24, 0.0),
            (2.0 ** -24, 2.0 ** -24, -(2.0 ** -46)), (1 + 2 ** -10, 1 - 2 ** -10, -1.0), (63.0, 2.0 ** -8, -0.125),
            (-63.0, 2.0 ** -9, 0.125), (0.0, 65504.0, 2.0 ** -48), (65504.0, 65504.0, -4290773760.0),
            (-65504.0, 65504.0, 2.0 ** 33), (2.0 ** -24, 65504.0, -65503 * 2.0 ** -24), (2047 / 1024, 2047 / 1024, -4.0),
            (2.0 ** -14, 2.0 ** -10, 2.0 ** -48), (-(2.0 ** -24), 65504.0, 2.0 ** 64), (1.5, 1.5, -(2.0 ** -48)),
            (-2047 / 1024, 2047 / 1024, 3.0)]
# each outside the domain for one reason: FP32 subnormal operand, operand not FP16, addend off the lattice, zero result
OUT_OF_DOMAIN = [(TINY, 1.0, 0.0), (2.0 ** -25, 1.0, 0.0), (1.0, 1.0, 2.0 ** -50), (65504.0, 65504.0, -4290774016.0)]

LCG_A, LCG_C = 1664525, 1013904223  # dispatch_attribution.metal's step(x) = x * A + C (mod 2^32)


def lcg_coeffs(steps):
    """(A_k, C_k) with step^k(x) = A_k * x + C_k (mod 2^32), by repeated squaring of the affine map."""
    a, c, sa, sc = 1, 0, LCG_A, LCG_C
    while steps:
        if steps & 1:
            a, c = (a * sa) % 2 ** 32, (c * sa + sc) % 2 ** 32
        sa, sc, steps = (sa * sa) % 2 ** 32, (sc * sa + sc) % 2 ** 32, steps >> 1
    return a, c
