#!/usr/bin/env python3
"""Check the shim's barrier/scope IR and measure fence removal in Steel GEMM.

The full Nemotron shader is compiled both ways and disassembled. A smaller
staged tile also runs both variants on software Vulkan against a CPU reference.
A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "sweep"))
import coalesce_barriers  # noqa: E402
import test_coopmat_epilogue as harness  # noqa: E402
import test_m2v_run as runner  # noqa: E402

LOCAL, GLOBAL = 1, 2  # CLK_LOCAL_MEM_FENCE, CLK_GLOBAL_MEM_FENCE
FLAGS = {
    "mem_flags::mem_threadgroup": LOCAL,
    "mem_flags::mem_device": GLOBAL,
    "mem_flags::mem_device | mem_flags::mem_threadgroup": GLOBAL | LOCAL,
    "mem_flags::mem_none": 0,
    "mem_flags::mem_threadgroup_imageblock": LOCAL,
}

KERNEL = """#include <metal_stdlib>
using namespace metal;
[[kernel]] void barriers(device uint* out [[buffer(0)]], threadgroup uint* tg [[threadgroup(0)]],
                         uint t [[thread_index_in_threadgroup]]) {
  threadgroup_barrier(mem_flags::mem_none);
  tg[t] = out[t];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  simdgroup_barrier(mem_flags::mem_none);
  simdgroup_barrier(mem_flags::mem_device);
  if (t & 1) out[t] = simd_broadcast_first(tg[t ^ 1]);
}
"""


NEMOTRON = ROOT / "sweep/mlx-batch/vlmb/nemotron_bm32_steel_linear_nt.metal"

STAGED_TILE = """#include <metal_stdlib>
using namespace metal;
[[kernel]] void staged_tile(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
                            uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint a[64];
  threadgroup uint b[64];
  uint acc = 0;
  for (uint k = 0; k < 4; ++k) {
    threadgroup_barrier(mem_flags::mem_threadgroup); // previous panel's readers have finished
    a[lane] = in[k * 128 + lane];
    b[lane] = in[k * 128 + 64 + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup); // publish both tiles to the whole group
    simdgroup_barrier(mem_flags::mem_none);
    const uint av = a[lane ^ 32u];
    simdgroup_barrier(mem_flags::mem_none);
    const uint bv = b[lane ^ 1u];
    simdgroup_barrier(mem_flags::mem_none);
    acc += av * bv;
  }
  threadgroup_barrier(mem_flags::mem_none);
  out[lane] = acc;
}
"""


def with_old_fences(source):
    """Model the old shim for explicit mem_none calls without touching the checked-in Metal."""
    return source.replace("barrier(mem_flags::mem_none)", "barrier(mem_flags::mem_threadgroup)")


def compile_shader(work, source, filename, *, keep_barriers=False):
    tools = {env: harness.tool(env, name) for env, name in (
        ("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"),
        ("SPIRV_VAL", "spirv-val"), ("SPIRV_DIS", "spirv-dis"),
    )}
    src = work / "src" / filename
    src.parent.mkdir(parents=True)
    src.write_text(source)
    cmd = [sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(src), "--out", str(work / "out"),
           "--cache", str(work / "cache"), "--json", "--timeout", "180"]
    env = {**os.environ, **tools, "M2V_KEEP_BARRIERS": "1" if keep_barriers else ""}
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240, check=False)
    if r.returncode != 0:
        raise AssertionError(r.stdout + r.stderr)
    result = json.loads(r.stdout.strip().splitlines()[-1])
    subprocess.run([tools["SPIRV_VAL"], "--target-env", "vulkan1.3", result["spv"]], check=True, timeout=30)
    dis = subprocess.check_output([tools["SPIRV_DIS"], "--no-color", result["spv"]], text=True, timeout=30)
    return result, dis


def control_barriers(text):
    """(execution scope, memory scope, memory semantics) of each emitted rendezvous."""
    const = {name: int(value) for name, value in re.findall(r"(%\S+) = OpConstant %\S+ (\d+)\n", text)}
    const.update(dict.fromkeys(re.findall(r"(%\S+) = OpConstantNull %\S+\n", text), 0))
    return [tuple(const[a] for a in line.split()) for line in re.findall(r"^ *OpControlBarrier (.*)$", text, re.MULTILINE)]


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


SUBGROUP_WAIT = "  tail call spir_func void @_Z17sub_group_barrierj(i32 noundef 0) #0\n"
GROUP_WAIT = "  tail call spir_func void @_Z7barrierj(i32 noundef 1) #0\n"
READ = "  %a = load i32, ptr addrspace(3) %tile, align 4\n"
READ_2 = "  %b = load i32, ptr addrspace(3) %tile2, align 4\n"


def barrier_ir(body):
    return """target triple = "spir-unknown-unknown"

define spir_kernel void @panel(ptr addrspace(3) %tile, ptr addrspace(3) %tile2, ptr addrspace(1) %out) {
entry:
""" + body + """  ret void
}

declare spir_func void @_Z17sub_group_barrierj(i32) #0
declare spir_func void @_Z7barrierj(i32) #0

attributes #0 = { convergent nounwind }
"""


class CoalescingIR(unittest.TestCase):
    def test_read_only_chain_preserves_both_endpoints_and_removes_middle_wait(self):
        before = barrier_ir(SUBGROUP_WAIT + READ + SUBGROUP_WAIT + READ_2 + SUBGROUP_WAIT
                            + "  %sum = add i32 %a, %b\n  store i32 %sum, ptr addrspace(1) %out, align 4\n")
        after, removed = coalesce_barriers.rewrite(before)
        self.assertEqual(removed, 1)
        self.assertEqual(before.count(SUBGROUP_WAIT), 3)
        self.assertEqual(after.count(SUBGROUP_WAIT), 2)
        self.assertIn(SUBGROUP_WAIT + READ + READ_2 + SUBGROUP_WAIT, after)
        self.assertEqual(coalesce_barriers.rewrite(after), (after, 0))
        opt = harness.tool("OPT", "opt")
        for arm, text in (("before", before), ("after", after)):
            with self.subTest(arm=arm):
                r = subprocess.run([opt, "-passes=verify", "-disable-output", "-"], input=text,
                                   capture_output=True, text=True, timeout=20, check=False)
                self.assertEqual(r.returncode, 0, r.stderr)
        print("LLVM Steel tile-read waits: 3 -> 2 (opt verified both arms)", flush=True)

    def test_identical_workgroup_waits_coalesce_across_lane_private_work(self):
        alloca = "  %tmp = alloca i32, align 4\n"
        private = "  store i32 7, ptr %tmp, align 4\n  %val = load i32, ptr %tmp, align 4\n"
        before = barrier_ir(alloca + GROUP_WAIT + private + GROUP_WAIT + GROUP_WAIT)
        self.assertEqual(coalesce_barriers.rewrite(before), (barrier_ir(alloca + GROUP_WAIT + private), 2))

    def test_register_ops_without_trailing_spaces_keep_the_wait_run(self):
        registers = "  %sum = add i32 1, 2\n  %value = mul i32 %sum, 4\n"
        store = "  store i32 %value, ptr addrspace(1) %out, align 4\n"
        before = barrier_ir(GROUP_WAIT + registers + GROUP_WAIT + store)
        self.assertEqual(
            coalesce_barriers.rewrite(before),
            (barrier_ir(GROUP_WAIT + registers + store), 1),
        )

    def test_effects_scopes_masks_and_cfg_keep_rendezvous(self):
        for cut in ("  store i32 0, ptr addrspace(3) %tile, align 4\n",
                    "  store i32 0, ptr addrspace(1) %out, align 4\n",
                    "  %a = load volatile i32, ptr addrspace(3) %tile, align 4\n",
                    "  %a = load atomic i32, ptr addrspace(3) %tile monotonic, align 4\n",
                    "  fence acq_rel\n", "  call spir_func void @other()\n",
                    GROUP_WAIT, SUBGROUP_WAIT.replace("noundef 0", "noundef 1"),
                    "  br label %next\nnext:\n"):
            with self.subTest(cut=cut):
                before = barrier_ir(SUBGROUP_WAIT + cut + SUBGROUP_WAIT)
                self.assertEqual(coalesce_barriers.rewrite(before), (before, 0))
        masked = SUBGROUP_WAIT.replace("noundef 0", "noundef 1")
        before = barrier_ir(masked + READ + masked + READ_2 + masked)
        self.assertEqual(coalesce_barriers.rewrite(before), (before, 0))

    def test_private_arithmetic_does_not_hide_alias_space_conversions(self):
        # A generic store through a cast is not lane-private.
        before = barrier_ir(SUBGROUP_WAIT + READ + SUBGROUP_WAIT
                            + "  %p = addrspacecast ptr addrspace(3) %tile to ptr addrspace(4)\n"
                              "  store i32 5, ptr addrspace(4) %p, align 4\n"
                            + SUBGROUP_WAIT + READ_2 + SUBGROUP_WAIT)
        self.assertEqual(coalesce_barriers.rewrite(before), (before, 0))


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
        with tempfile.TemporaryDirectory() as td:
            _, text = compile_shader(pathlib.Path(td), KERNEL, "barriers.metal")
        # scopes: 2 workgroup, 3 subgroup; semantics: 0x8 acquire-release, 0x40 uniform (device), 0x100 workgroup memory
        self.assertEqual(control_barriers(text), [(2, 2, 0), (2, 2, 0x148), (3, 3, 0), (3, 3, 0x48)])
        self.assertEqual(text.count(" = OpGroupNonUniformBroadcastFirst "), 1)

    def test_steel_gemm_shader_drops_the_fences_but_not_the_rendezvous(self):
        source = NEMOTRON.read_text()
        with tempfile.TemporaryDirectory() as td:
            work = pathlib.Path(td)
            _, before = compile_shader(work / "old", with_old_fences(source), NEMOTRON.name, keep_barriers=True)
            _, after = compile_shader(work / "new", source, NEMOTRON.name, keep_barriers=True)
            _, coalesced = compile_shader(work / "coalesced", source, NEMOTRON.name)
        old = Counter(control_barriers(before))
        new = Counter(control_barriers(after))
        optimized = Counter(control_barriers(coalesced))
        self.assertFalse(optimized - new, "coalescing introduced a new barrier or fence")
        print(f"Full Nemotron Steel OpControlBarrier count: {sum(new.values())} -> {sum(optimized.values())}", flush=True)
        self.assertGreaterEqual(new[(3, 3, 0)], 3, "the subgroup barriers around the A/B tiles must be present")
        self.assertGreaterEqual(new[(2, 2, 0)], 2, "the workgroup entry and exit rendezvous must be present")
        self.assertGreater(new[(2, 2, 0x108)], 0, "actual shared-memory exchange still needs fences")
        restored = Counter()
        for (execution, memory, semantics), count in new.items():
            restored[execution, memory, semantics or 0x108] += count
        self.assertEqual(old, restored)
        print(f"Nemotron Steel OpControlBarrier counts (execution scope, memory scope, semantics): "
              f"before={dict(old)}, after={dict(new)}", flush=True)

    def test_staged_tile_has_bit_exact_vulkan_parity(self):
        harness.tool("CC", "cc")
        if not runner.LVP:
            if os.environ.get("M2V_REQUIRE_E2E"):
                self.fail("install mesa-vulkan-drivers for the lavapipe parity check")
            self.skipTest("lavapipe ICD manifest not installed")
        values = [(i * 11939 + 17) & 0xFFFF for i in range(4 * 128)]
        expected = [
            sum(values[k * 128 + (l ^ 32)] * values[k * 128 + 64 + (l ^ 1)] for k in range(4)) & 0xFFFFFFFF
            for l in range(64)
        ]
        with tempfile.TemporaryDirectory() as td:
            work = pathlib.Path(td)
            variants = [
                (variant, *compile_shader(work / variant, source, "tile.metal", keep_barriers=keep))
                for variant, source, keep in (("old-fences", with_old_fences(STAGED_TILE), True),
                                               ("before", STAGED_TILE, True), ("after", STAGED_TILE, False))
            ]
            before = Counter(control_barriers(variants[1][2]))
            after = Counter(control_barriers(variants[2][2]))
            subgroup = (3, 3, 0)
            self.assertGreater(before[subgroup], 0)
            self.assertEqual(after[subgroup] * 3, before[subgroup] * 2)
            self.assertEqual(after - Counter({subgroup: after[subgroup]}),
                             before - Counter({subgroup: before[subgroup]}))
            print(f"SPIR-V Steel tile-read OpControlBarrier (Subgroup, mem_none): "
                  f"{before[subgroup]} -> {after[subgroup]}", flush=True)
            exe = runner.build(td)
            self.assertIsNotNone(exe, "could not build the Vulkan parity runner")
            src, init = work / "x", work / "init"
            src.write_bytes(struct.pack(f"<{len(values)}I", *values))
            init.write_bytes(b"\xA5" * (64 * 4))
            env = {**os.environ, "VK_ICD_FILENAMES": str(runner.LVP), "M2V_DEV": "0"}
            for variant, result, text in variants:
                with self.subTest(variant=variant):
                    self.assertIn((3, 3, 0x108 if variant == "old-fences" else 0), control_barriers(text))
                    out = work / f"{variant}.bin"
                    r = subprocess.run(
                        [str(exe), result["spv"], result["name"], "1", "1", "1", "--local", "64", "1", "1",
                         "--no-timestamps", "--buf", str(src), "--buf", str(init), "--dump", f"1:{out}"],
                        env=env, text=True, capture_output=True, timeout=30, check=False,
                    )
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual(out.read_bytes(), struct.pack("<64I", *expected))


if __name__ == "__main__":
    unittest.main()
