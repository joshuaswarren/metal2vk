"""Check packed Q4/Q8 memory lowering, loop motion and lavapipe parity."""
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import packed_gemv_memory as packed

DL = 'target datalayout = "e-p:32:32-i64:64"\ntarget triple = "spir-unknown-unknown"\n'


def llvm_probe(*, guarded=False, write_in_loop=False):
    body, latch, exit_result = "", "loop", "%next"
    branch = "  %again = icmp ult i32 %t.next, %n\n  br i1 %again, label %loop, label %exit"
    if guarded:
        body = "  %again = icmp ult i32 %t, %n\n  br i1 %again, label %body, label %exit\nbody:\n"
        latch, exit_result, branch = "body", "%acc", "  br label %loop"
    write = "  store i32 %next, ptr addrspace(1) %out, align 4\n" if write_in_loop else ""
    return DL + f'''define spir_kernel void @probe(ptr addrspace(1) align 4 %w, ptr addrspace(1) align 4 %out, i32 %row, i32 %n) {{
entry:
  br label %loop
loop:
  %t = phi i32 [ 0, %entry ], [ %t.next, %{latch} ]
  %acc = phi i32 [ 0, %entry ], [ %next, %{latch} ]
{body}  %byte = shl i32 %row, 2
  %base = getelementptr i8, ptr addrspace(1) %w, i32 %byte
  %lo = load i16, ptr addrspace(1) %base, align 2
  %hi.ptr = getelementptr i16, ptr addrspace(1) %base, i32 1
  %hi = load i16, ptr addrspace(1) %hi.ptr, align 2
  %lo.wide = zext i16 %lo to i32
  %hi.wide = zext i16 %hi to i32
  %both = add i32 %lo.wide, %hi.wide
  %next = add i32 %acc, %both
{write}  %t.next = add i32 %t, 1
{branch}
exit:
  store i32 {exit_result}, ptr addrspace(1) %out, align 4
  ret void
}}
'''


def tool(env, fallback):
    path = shutil.which(os.environ.get(env) or fallback)
    if path:
        return path
    if os.environ.get("M2V_REQUIRE_E2E"):
        raise AssertionError(f"{env} / {fallback} not found")
    raise unittest.SkipTest(f"{env} / {fallback} not found")


class PackedIR(unittest.TestCase):
    def test_i16_group_uses_one_aligned_vector_at_the_word_index(self):
        text = llvm_probe()
        out, loads, stores = packed.coalesce(text)
        self.assertEqual((loads, stores), (1, 0))
        self.assertIn("%m2v.pack.0.byte = shl i32 %row, 2", out)
        self.assertIn("%m2v.pack.0.word = ashr exact i32 %m2v.pack.0.byte, 2", out)
        self.assertIn("getelementptr <2 x i16>, ptr addrspace(1) %w, i32 %m2v.pack.0.word", out)
        self.assertEqual(out.count("load <2 x i16>"), 1)
        self.assertNotIn("load i16", out)
        self.assertIn("%hi = extractelement <2 x i16> %m2v.pack.0.v, i32 1", out)
        self.assertEqual(packed.coalesce(out), (out, 0, 0))

    def test_i8_stores_put_source_values_in_the_right_vector_lanes(self):
        text = DL + '''define spir_kernel void @copy(ptr addrspace(1) align 4 %out, i32 %row, i8 %a, i8 %b, i8 %c, i8 %d) {
entry:
  %base = getelementptr i32, ptr addrspace(1) %out, i32 %row
  %p1 = getelementptr i8, ptr addrspace(1) %base, i32 1
  %p2 = getelementptr i8, ptr addrspace(1) %base, i32 2
  %p3 = getelementptr i8, ptr addrspace(1) %base, i32 3
  store i8 %d, ptr addrspace(1) %p3, align 1
  store i8 %a, ptr addrspace(1) %base, align 1
  store i8 %c, ptr addrspace(1) %p2, align 1
  store i8 %b, ptr addrspace(1) %p1, align 1
  ret void
}
'''
        out, loads, stores = packed.coalesce(text)
        self.assertEqual((loads, stores), (0, 1))
        self.assertIn("getelementptr <4 x i8>, ptr addrspace(1) %out, i32 %m2v.pack.0.word", out)
        self.assertEqual(re.findall(r"insertelement <4 x i8> [^,]+, i8 (%\w+), i32 (\d+)", out),
                         [("%d", "3"), ("%a", "0"), ("%c", "2"), ("%b", "1")])
        self.assertNotIn("store i8", out)
        self.assertIn("store <4 x i8> %m2v.pack.0.v3, ptr addrspace(1) %m2v.pack.0.p, align 4", out)

    def test_signed_displacement_survives_byte_to_word_conversion(self):
        for displacement in ("-1", "4294967295"):
            with self.subTest(displacement=displacement):
                text = llvm_probe().replace(
                    "  %byte = shl i32 %row, 2",
                    f"  %previous = add i32 %row, {displacement}\n"
                    "  %byte = shl i32 %previous, 2",
                )
                out, loads, stores = packed.coalesce(text)
                self.assertEqual((loads, stores), (1, 0))
                self.assertIn("%m2v.pack.0.idx0 = add i32 %row, -1", out)
                self.assertIn("%m2v.pack.0.byte = shl i32 %m2v.pack.0.idx0, 2", out)

    def test_reverse_stride_keeps_a_signed_word_multiplier(self):
        text = llvm_probe().replace(
            "  %byte = shl i32 %row, 2",
            "  %reverse = mul i32 %row, -4\n"
            "  %byte = add i32 %reverse, 28",
        )
        out, loads, stores = packed.coalesce(text)
        self.assertEqual((loads, stores), (1, 0))
        self.assertIn("%m2v.pack.0.step0 = mul i32 %row, -1", out)
        self.assertIn("%m2v.pack.0.idx0 = add i32 %m2v.pack.0.step0, 7", out)
        self.assertIn("%m2v.pack.0.word = ashr exact i32 %m2v.pack.0.byte, 2", out)

    def test_no_partial_mixed_or_unaligned_view(self):
        source = llvm_probe()
        variants = {
            "pointer may be unaligned": source.replace("align 4 %w", "align 2 %w"),
            "dynamic misalignment": source.replace("shl i32 %row, 2", "shl i32 %row, 1"),
            "gap": source.replace("%base, i32 1", "%base, i32 2"),
            "keep volatile": source.replace("%hi = load i16", "%hi = load volatile i16"),
            "do not cross a call": source.replace("  %hi.ptr =", "  call void @fence()\n  %hi.ptr ="),
            "no aliasing write moved": source.replace("  %hi.ptr =", "  store i32 0, ptr addrspace(1) %out, align 4\n  %hi.ptr ="),
            "mixed scalar view": source.replace("  ret void", "  %tail = load i8, ptr addrspace(1) %w, align 1\n  ret void"),
            "changed vector allocation stride": source.replace("i64:64", "i64:64-v32:64"),
            "wide index arithmetic": source.replace("p:32:32", "p:64:64"),
        }
        for reason, text in variants.items():
            with self.subTest(reason=reason):
                self.assertNotEqual(text, source)
                self.assertEqual(packed.coalesce(text), (text, 0, 0))

    def test_licm_hoists_must_execute_invariant_but_not_alias_or_zero_trip(self):
        opt = tool("OPT", "opt")
        for guarded, write, hoisted in ((False, False, True), (True, False, False), (False, True, False)):
            with self.subTest(guarded=guarded, aliasing_write=write):
                text, loads, _ = packed.coalesce(llvm_probe(guarded=guarded, write_in_loop=write))
                self.assertEqual(loads, 1)
                opt_ir = subprocess.check_output([opt, "-passes=" + packed.CLEANUP_PASSES, "-verify-each", "-S", "-o", "-", "-"],
                                                 input=text, text=True, timeout=30)
                self.assertEqual(opt_ir.count("load <2 x i16>"), 1)
                self.assertEqual(opt_ir.index("load <2 x i16>") < opt_ir.index("\nloop:"), hoisted)


def gemv_source(bits):
    """One word-backed Q4 or Q8 dot per lane, over a dynamic number of tokens."""
    ty, lanes = ("ushort", 2) if bits == 4 else ("char", 4)
    logical_k = 32 // bits
    variables = "\n".join(f"  int w{i} = 0;" for i in range(lanes))
    loads = "\n".join(f"    w{i} = int(weights[{i}]);" for i in range(lanes))
    stores = "\n".join(f"  echo_word[{i}] = {ty}(w{i});" for i in range(lanes))
    q = [f"((w{i // 4} >> {4 * (i % 4)}) & 15)" for i in range(logical_k)] if bits == 4 else [f"w{i}" for i in range(lanes)]
    dot = " + ".join(f"{v} * activation[{i}]" for i, v in enumerate(q))
    return f'''#include <metal_stdlib>
using namespace metal;
[[kernel]] void packed_dot(device const uint* q [[buffer(0)]], device const int* x [[buffer(1)]],
                            device int* out [[buffer(2)]], device uint* echo [[buffer(3)]],
                            uint lid [[thread_index_in_threadgroup]]) {{
  const device {ty}* weights = (const device {ty}*)(q + lid);
  const uint tokens = 1u + (uint(x[0]) & 3u);
  int sum = 0;
  uint t = 0;
{variables}
  do {{
{loads}
    const device int* activation = x + 1 + {logical_k} * t;
    sum += {dot};
  }} while (++t < tokens);
  out[lid] = sum;
  device {ty}* echo_word = (device {ty}*)(echo + lid);
{stores}
}}
'''


COMPILE = """
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
import m2v_sweep
row, paths = m2v_sweep.compile_entry(pathlib.Path(sys.argv[2]), outdir=pathlib.Path(sys.argv[3]))
print(json.dumps((row, {k: str(v) for k,v in paths.items()})))
"""


def memory_ops(asm):
    return [len(re.findall(rf"\bOp{op}\b", asm)) for op in ("Load", "Store")]


class VulkanParity(unittest.TestCase):
    def test_q4_and_q8_load_store_counts_and_exact_outputs(self):
        tools = {env: tool(env, name) for env, name in (
            ("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"), ("SPIRV_VAL", "spirv-val"), ("SPIRV_DIS", "spirv-dis"),
        )}
        tool("CC", "cc")
        sys.path.insert(0, str(ROOT / "tools/tests"))
        import test_m2v_run as runner

        if not runner.LVP:
            if os.environ.get("M2V_REQUIRE_E2E"):
                self.fail("lavapipe ICD manifest not installed")
            self.skipTest("lavapipe ICD manifest not installed")
        rng = random.Random(3128)
        lanes = 8
        words = [0, 0xffffffff, 0xa57f80f1, 0x01020408] + [rng.getrandbits(32) for _ in range(lanes - 4)]
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            exe = runner.build(td)
            self.assertIsNotNone(exe, "could not build m2v-run (install libvulkan-dev)")
            for bits, pieces, vec in ((4, 2, "<2 x i16>"), (8, 4, "<4 x i8>")):
                with self.subTest(bits=bits):
                    src = work / f"gemv_q{bits}.metal"
                    src.write_text(gemv_source(bits))
                    act = [rng.randrange(-12, 13) for _ in range(4 * (32 // bits))]
                    q_file, x_file, init = (work / n for n in ("q", "x", "initial"))
                    q_file.write_bytes(struct.pack("<8I", *words))
                    x_file.write_bytes(struct.pack(f"<{1 + len(act)}i", 3, *act))
                    init.write_bytes(b"\xa5" * (4 * lanes))
                    env = {**os.environ, **tools, "M2V_OPT": "-O0 -Xclang -disable-O0-optnone", "M2V_PSB_CASES": ""}
                    metrics = {}
                    for native in (False, True):
                        env["M2V_DEFS"] = "-DM2V_PACKED_GEMV" if native else ""
                        r = subprocess.run([sys.executable, "-c", COMPILE, str(ROOT / "sweep"), str(src), str(work / str(native))],
                                           env=env, capture_output=True, text=True, timeout=240, check=False)
                        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
                        row, paths = json.loads(r.stdout.splitlines()[-1])
                        self.assertEqual(row["val"], "ok", row)
                        if native:
                            self.assertEqual(row["packed_gemv"], {"vector_loads": 1, "vector_stores": 1})
                            ir = Path(paths["ll"]).read_text()
                            self.assertIn(f"load {vec}", ir)
                            self.assertIn(f"store {vec}", ir)
                        asm = subprocess.check_output([tools["SPIRV_DIS"], paths["spv"]], text=True, timeout=30)
                        metrics[native] = memory_ops(asm)
                        out, echo = work / "out", work / "echo"
                        run = subprocess.run([str(exe), paths["spv"], row["kernel"], "1", "1", "1", "--local", str(lanes), "1", "1",
                                              "--no-timestamps", "--buf", str(q_file), "--buf", str(x_file), "--buf", str(init),
                                              "--buf", str(init), "--dump", f"2:{out}", "--dump", f"3:{echo}"], capture_output=True,
                                             text=True, timeout=30, check=False,
                                             env={**env, "VK_ICD_FILENAMES": str(runner.LVP), "M2V_DEV": "0"})
                        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                        expected = []
                        for word in words:
                            weights = [(word >> (4 * i)) & 15 for i in range(8)] if bits == 4 else struct.unpack("<4b", struct.pack("<I", word))
                            expected.append(sum(a * weights[i % len(weights)] for i, a in enumerate(act)))
                        self.assertEqual(out.read_bytes(), struct.pack("<8i", *expected))
                        self.assertEqual(echo.read_bytes(), q_file.read_bytes())
                    before, after = metrics[False], metrics[True]
                    self.assertLess(after[0], before[0])
                    self.assertEqual(before[1] - after[1], pieces - 1)
                    print(f"Q{bits} GEMV OpLoad/OpStore: {before} -> {after}", flush=True)


if __name__ == "__main__":
    unittest.main()
