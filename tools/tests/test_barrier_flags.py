#!/usr/bin/env python3
"""Barriers and simd_broadcast_first keep Metal's meaning in the instructions the shim picks. A barrier that forgets a memory and a
broadcast from an inactive lane both pass spirv-val, so only the instruction itself shows the mistake. test_coherent_device.py has the
fences; the relaxed one is here.

  ShimIR     the OpenCL builtin calls clang emits for the shim. Needs CLANG.
  FrontDoor  the same calls through m2v-compile, read back from the SPIR-V. Needs CLANG, OPT and CLSPV.

None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import test_coopmat_epilogue as harness  # noqa: E402

LOCAL, GLOBAL = 1, 2  # CLK_LOCAL_MEM_FENCE, CLK_GLOBAL_MEM_FENCE
FLAGS = {
    "mem_flags::mem_threadgroup": LOCAL,
    "mem_flags::mem_device": GLOBAL,
    "mem_flags::mem_device | mem_flags::mem_threadgroup": GLOBAL | LOCAL,
    # never 0: Vulkan rejects an ordered barrier that names no storage class
    "mem_flags::mem_none": LOCAL,
}

KERNEL = """#include <metal_stdlib>
using namespace metal;
[[kernel]] void barriers(device uint* out [[buffer(0)]], threadgroup uint* tg [[threadgroup(0)]],
                         uint t [[thread_index_in_threadgroup]]) {
  tg[t] = out[t];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  simdgroup_barrier(mem_flags::mem_device);
  if (t & 1) out[t] = simd_broadcast_first(tg[t ^ 1]);
}
"""


def calls(*statements):
    """For each statement, [(builtin, integer arguments)] of the OpenCL builtin calls in the IR of a kernel with only that statement."""
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "k.cl"
        src.write_text("#include <metal_stdlib>\nusing namespace metal;\n" + "".join(
            f"__kernel void k{i}(__global float* p, __global float4* v) {{ {s}; }}\n" for i, s in enumerate(statements)))
        r = subprocess.run([harness.tool("CLANG", "clang"), "--target=spir", "-x", "cl", "-cl-std=clc++2021", "-Xclang",
                            "-finclude-default-header", "-cl-ext=-__opencl_c_generic_address_space", "-O1", "-w",
                            f"-I{ROOT / 'include'}", "-S", "-emit-llvm", str(src), "-o", "-"],
                           capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise AssertionError(f"the shim does not compile:\n{r.stderr[-3000:]}")
    bodies = dict(re.findall(r"^define [^\n]*@k(\d+)\((.*?)^}", r.stdout, re.M | re.S))
    return [[(name[:int(n)], [int(a) for a in re.findall(r"i32 (?:noundef )?(\d+)", args)])
             for n, name, args in re.findall(r"call [^\n]*@_Z(\d+)(\w+)\(([^\n]*)\)", bodies[str(i)])]
            for i in range(len(statements))]


class ShimIR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            calls()  # the shim alone: a clang too old for it says nothing about these calls
        except AssertionError as e:
            if os.environ.get("M2V_REQUIRE_E2E"):
                raise
            raise unittest.SkipTest(str(e))
    def test_a_barrier_orders_every_memory_it_names(self):
        for call, builtin in (("threadgroup_barrier", "barrier"), ("simdgroup_barrier", "sub_group_barrier")):
            with self.subTest(call=call):
                self.assertEqual(calls(*(f"{call}({flags})" for flags in FLAGS)), [[(builtin, [bits])] for bits in FLAGS.values()])

    def test_a_relaxed_fence_is_nothing(self):
        # it orders nothing, and Vulkan rejects an OpMemoryBarrier without an order
        self.assertEqual(calls("atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed)"), [[]])

    def test_broadcast_first_reads_the_first_active_thread(self):
        # lane 0 may be inactive under a branch, and a broadcast from an inactive lane is undefined
        # OpenCL has no half overload; a vector is one call in a loop over its elements
        self.assertEqual(calls("p[0] = simd_broadcast_first(p[0])", "p[0] = simd_broadcast_first(half(p[0]))",
                               "v[0] = simd_broadcast_first(v[0])"), [[("sub_group_broadcast_first", [])]] * 3)


class FrontDoor(unittest.TestCase):
    def test_the_module_has_the_instructions(self):
        clang, opt, clspv = (harness.tool(*t) for t in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv")))
        val, dis = harness.tool("SPIRV_VAL", "spirv-val"), harness.tool("SPIRV_DIS", "spirv-dis")
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "src" / "barriers.metal"  # m2v-compile hashes the two directories above the kernel
            src.parent.mkdir()
            src.write_text(KERNEL)
            env = dict(os.environ, CLANG=clang, OPT=opt, CLSPV=clspv,
                       PATH=os.pathsep.join([str(pathlib.Path(val).parent), os.environ["PATH"]]))
            r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(src), "--out", td,
                                "--cache", str(pathlib.Path(td) / "cache")], env=env, capture_output=True, text=True, timeout=600)
            spv = pathlib.Path(td) / "barriers.spv"
            self.assertTrue(spv.exists(), r.stdout + r.stderr)
            r = subprocess.run([val, "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            text = subprocess.run([dis, "--no-color", str(spv)], capture_output=True, text=True, check=True).stdout
        const = {name: int(value) for name, value in re.findall(r"(%\S+) = OpConstant %\S+ (\d+)\n", text)}

        barriers = [[const[a] for a in line.split()] for line in re.findall(r"^ *OpControlBarrier (.*)$", text, re.M)]
        # scopes: 2 workgroup, 3 subgroup; semantics: 0x8 acquire-release, 0x40 uniform (device), 0x100 workgroup memory
        self.assertEqual(barriers, [[2, 2, 0x148], [3, 3, 0x48]])
        self.assertEqual(text.count(" = OpGroupNonUniformBroadcastFirst "), 1)


if __name__ == "__main__":
    unittest.main()
