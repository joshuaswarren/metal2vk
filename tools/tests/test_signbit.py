#!/usr/bin/env python3
"""cases/signbit.metal: `signbit(v)` and `metal::signbit(v)` for float, half and bfloat. Checked two ways:

  Shim       the kernel compiled for this machine and run. Every word must equal the sign bits of its three inputs, for
             zeros, NaNs and infinities of both signs. The unqualified calls on float and half are OpenCL's builtin,
             which the host program supplies; the test also says which function each call names. Needs CLANG and a C++
             compiler.
  FrontDoor  tools/m2v-compile on the case, and spirv-val on the module. Needs CLANG, OPT, CLSPV and SPIRV_VAL.

The kernel does not compile when the shim's float or half signbit is a plain function: the unqualified call is then
ambiguous with the builtin. None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E
is set.
"""
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "signbit.metal"
sys.path.insert(0, str(HERE))
import test_coopmat_epilogue as harness

# OpenCL's two builtins under the names clang gives them, and the kernel once per element.
DRIVER = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
typedef unsigned uint;
static uint builtin_calls;
extern "C" int m2v_host_signbit_float(float x) __asm__("_Z7signbitf");
extern "C" int m2v_host_signbit_float(float x) { builtin_calls++; uint u; std::memcpy(&u, &x, 4); return (int)(u >> 31); }
extern "C" int m2v_host_signbit_half(_Float16 x) __asm__("_Z7signbitDh");
extern "C" int m2v_host_signbit_half(_Float16 x) { builtin_calls++; unsigned short u; std::memcpy(&u, &x, 2); return u >> 15; }
extern "C" void signbits(const float* x, const unsigned short* h, const unsigned short* b, uint* out, uint i);

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const uint n = std::atoi(argv[1]);
  std::vector<float> x(n);
  std::vector<unsigned short> h(n), b(n);
  std::vector<uint> out(n + 1, 0xFFFFFFFFu);
  if (std::fread(x.data(), 4, n, stdin) != n || std::fread(h.data(), 2, n, stdin) != n || std::fread(b.data(), 2, n, stdin) != n) return 3;
  for (uint i = 0; i < n; i++) signbits(x.data(), h.data(), b.data(), out.data(), i);
  out[n] = builtin_calls;
  std::fwrite(out.data(), 4, out.size(), stdout);
  return 0;
}
"""

# Which function a call names: the builtin returns int, the shim's returns bool.
NAMES = r"""
kernel void names(device uint* out) {
  static_assert(__is_same(decltype(signbit(1.0f)), int), "signbit(float) is OpenCL's");
  static_assert(__is_same(decltype(signbit(half(1.0f))), int), "signbit(half) is OpenCL's");
  static_assert(__is_same(decltype(signbit(bfloat(1.0f))), bool), "signbit(bfloat) is the shim's: OpenCL has none");
  static_assert(__is_same(decltype(metal::signbit(1.0f)), bool), "metal::signbit(float)");
  static_assert(__is_same(decltype(metal::signbit(half(1.0f))), bool), "metal::signbit(half)");
  static_assert(__is_same(decltype(metal::signbit(bfloat(1.0f))), bool), "metal::signbit(bfloat)");
  static_assert(__is_same(decltype(signbit(float4(1.0f))), int4), "signbit of a vector stays OpenCL's");
  out[0] = 0u;
}
"""

HOST_FLAGS = ["--target=x86_64-unknown-linux-gnu", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header",
              "-cl-ext=-__opencl_c_generic_address_space", "-O1", "-fPIC", "-w", f"-I{ROOT / 'include'}"]

# Bit patterns without the sign: zero, one, the smallest and the largest number, infinity, a quiet and two signalling NaNs, a third.
FLOAT_MAGNITUDES = (0x00000000, 0x3F800000, 0x00000001, 0x7F7FFFFF, 0x7F800000, 0x7FC00000, 0x7F800001, 0x7FFFFFFF, 0x3EAAAAAB)
HALF_MAGNITUDES = (0x0000, 0x3C00, 0x0001, 0x7BFF, 0x7C00, 0x7E00, 0x7C01, 0x7FFF, 0x3555)
BFLOAT_MAGNITUDES = (0x0000, 0x3F80, 0x0001, 0x7F7F, 0x7F80, 0x7FC0, 0x7F81, 0x7FFF, 0x3EAA)   # a bfloat is the upper half of a float


def inputs():
    """Every combination of the three signs with every magnitude; the three types take their magnitudes in different orders."""
    floats, halves, bfloats = [], [], []
    for signs in range(8):
        for m in range(9):
            floats.append(FLOAT_MAGNITUDES[m] | (signs & 1) << 31)
            halves.append(HALF_MAGNITUDES[(m + 3) % 9] | (signs >> 1 & 1) << 15)
            bfloats.append(BFLOAT_MAGNITUDES[(m + 5) % 9] | (signs >> 2 & 1) << 15)
    return floats, halves, bfloats


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        td = pathlib.Path(cls.dir.name)
        cls.clang, cxx = harness.tool("CLANG", "clang"), harness.tool("CXX", "c++")
        (td / "probe.cl").write_text("#include <metal_stdlib>\n")
        r = subprocess.run([cls.clang, *HOST_FLAGS, "-fsyntax-only", str(td / "probe.cl")], capture_output=True, text=True, timeout=300, check=False)
        if r.returncode and not os.environ.get("M2V_REQUIRE_E2E"):
            raise unittest.SkipTest(f"{cls.clang} cannot parse the shim")
        (td / "k.cl").write_text(CASE.read_text() + NAMES)
        r = subprocess.run([cls.clang, *HOST_FLAGS, "-c", str(td / "k.cl"), "-o", str(td / "k.o")], capture_output=True, text=True, timeout=300, check=False)
        if r.returncode:
            raise AssertionError(f"the case does not compile:\n{r.stderr[-3000:]}")
        (td / "driver.cpp").write_text(DRIVER)
        r = subprocess.run([cxx, "-O1", "-w", str(td / "driver.cpp"), str(td / "k.o"), "-o", str(td / "run")],
                           capture_output=True, text=True, timeout=300, check=False)
        if r.returncode:
            raise AssertionError(f"the driver does not link:\n{r.stderr[-3000:]}")
        cls.exe = td / "run"

    def run_case(self, floats, halves, bfloats):
        n = len(floats)
        data = struct.pack(f"<{n}I", *floats) + struct.pack(f"<{n}H", *halves) + struct.pack(f"<{n}H", *bfloats)
        r = subprocess.run([str(self.exe), str(n)], input=data, capture_output=True, timeout=120, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = struct.unpack(f"<{n + 1}I", r.stdout)
        return out[:n], out[n]

    def test_every_call_gives_the_sign_bit(self):
        floats, halves, bfloats = inputs()
        got, _ = self.run_case(floats, halves, bfloats)
        # bits 0 and 1 for the float, 2 and 3 for the half, 4 and 5 for the bfloat: the unqualified call and the qualified one
        want = tuple(3 * (f >> 31) | 12 * (h >> 15) | 48 * (b >> 15) for f, h, b in zip(floats, halves, bfloats))
        self.assertEqual(got, want)
        self.assertEqual(set(want), {0, 3, 12, 15, 48, 51, 60, 63})

    def syntax(self, text):
        """Exit status and errors of clang on a kernel source."""
        cl = pathlib.Path(self.dir.name) / "probe.cl"
        cl.write_text("#include <metal_stdlib>\nusing namespace metal;\n" + text)
        r = subprocess.run([self.clang, *HOST_FLAGS, "-fsyntax-only", str(cl)], capture_output=True, text=True, timeout=300, check=False)
        return r.returncode, [ln for ln in r.stderr.splitlines() if " error: " in ln]

    def test_the_shim_takes_a_float_a_half_or_a_bfloat_and_nothing_else(self):
        # a vector has no single sign and an integer no sign bit to read: neither converts into one of the three
        for call, error in (("metal::signbit(float4(1.0f))", "no matching function for call to 'signbit'"),
                            ("metal::signbit(1)", "call to 'signbit' is ambiguous"),
                            ("metal::signbit(1.0)", "call to 'signbit' is ambiguous"),
                            ("signbit(1)", "call to 'signbit' is ambiguous")):
            with self.subTest(call):
                rc, errors = self.syntax(f"kernel void k(device uint* out) {{ out[0] = {call} ? 1u : 0u; }}\n")
                self.assertNotEqual(rc, 0)
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(error, errors[0])

    def test_a_kernel_with_a_signbit_template_of_its_own_compiles(self):
        rc, errors = self.syntax("""template <typename T> static bool signbit(T v) { return v < T(0); }
kernel void k(device const float* x, device const half* h, device const bfloat* b, device uint* out) {
  out[0] = (signbit(x[0]) ? 1u : 0u) + (signbit(h[0]) ? 2u : 0u) + (signbit(b[0]) ? 4u : 0u);
}
""")
        self.assertEqual((rc, errors), (0, []))

    def test_the_unqualified_calls_on_float_and_half_are_the_builtin(self):
        # two builtin calls per element; the bfloat call and the three qualified ones are the shim's
        floats, halves, bfloats = inputs()
        _, calls = self.run_case(floats, halves, bfloats)
        self.assertEqual(calls, 2 * len(floats))


class FrontDoor(unittest.TestCase):
    def test_m2v_compile_gives_a_module_spirv_val_accepts(self):
        tools = {env: harness.tool(env, name) for env, name in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"), ("SPIRV_VAL", "spirv-val"))}
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        td = pathlib.Path(d.name)
        env = dict(os.environ, **tools, PATH=os.pathsep.join([str(pathlib.Path(tools["SPIRV_VAL"]).parent), os.environ["PATH"]]))
        r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--out", str(td), "--cache", str(td / "cache")],
                           env=env, capture_output=True, text=True, timeout=600, check=False)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        r = subprocess.run([tools["SPIRV_VAL"], "--target-env", "vulkan1.3", str(td / "signbits.spv")], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
