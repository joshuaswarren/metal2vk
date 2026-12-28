"""Instruction counts, LLVM verification, and Vulkan bit parity for vector peepholes."""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import test_coopmat_epilogue as gemm
import test_m2v_run as runner

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures")
SPV = FIXTURES / "vector_peepholes.spvasm"
FRAGMENT = FIXTURES / "subgroup_fragment.spvasm"
TARGET = ("--target-env", "vulkan1.3")
sys.path.insert(0, str(ROOT / "sweep"))
try:
    from spv_vector import rewrite
finally:
    sys.path.pop(0)


class VectorPeepholeTests(unittest.TestCase):
    def tool(self, env, default):
        cmd = os.environ.get(env, default)
        if not shutil.which(cmd):
            if os.environ.get("M2V_REQUIRE_E2E"):
                self.fail(f"missing {cmd}")
            self.skipTest(f"missing {cmd}")
        return cmd

    def module(self, directory, source=None):
        assembler = self.tool("SPIRV_AS", "spirv-as")
        validator = self.tool("SPIRV_VAL", "spirv-val")
        before = directory / "before.spv"
        asm = directory / "input.spvasm"
        asm.write_text(SPV.read_text() if source is None else source)
        subprocess.run([assembler, *TARGET, "--preserve-numeric-ids", asm, "-o", before], check=True, timeout=30)
        subprocess.run([validator, *TARGET, before], check=True, timeout=30)
        data, counts = rewrite(before.read_bytes())
        after = directory / "after.spv"
        after.write_bytes(data)
        subprocess.run([validator, *TARGET, after], check=True, timeout=30)
        self.assertEqual(rewrite(data)[0], data)
        return before, after, counts

    def test_prefill_already_in_ssa_is_byte_identical(self):
        for blob in (gemm.mc.emit(n=32), gemm.mc.emit_int8(n=32, k=128)):
            data, counts = rewrite(blob)
            self.assertEqual(data, blob)
            self.assertEqual(counts.instructions_removed, 0)

    def test_prefill_accumulator_stays_in_ssa(self):
        source = (FIXTURES / "prefill_gemm.spvasm").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            before, after, counts = self.module(Path(tmp), source)
            a, b, d = (gemm.values(size, seed) for seed, size in enumerate((512, 512, 256)))
            expected = gemm.expected(a, b, d, None, None, 16, 16, 32, acc=True)
            for module in (before, after):
                out = d.copy()
                gemm.execute(module.read_bytes(), [a, b, out])
                self.assertEqual(out, expected)
            self.assertEqual(counts.instructions_removed, 4)
            dis = self.tool("SPIRV_DIS", "spirv-dis")
            text = subprocess.check_output([dis, "--raw-id", after], text=True)
            self.assertEqual([s.split()[-1] for s in text.splitlines() if "OpCooperativeMatrixMulAddKHR" in s],
                             ["%100", "%102"])

    def test_prefill_preserves_observable_tile_accesses(self):
        asm = (FIXTURES / "prefill_gemm.spvasm").read_text()
        variants = {
            "volatile": asm.replace("OpLoad %C %tile", "OpLoad %C %tile Volatile"),
            "volatile store": asm.replace("OpStore %tile %100", "OpStore %tile %100 Volatile"),
            "shared": asm.replace("OpReturn", "%106 = OpCopyObject %C %101\nOpReturn"),
            "other read": asm.replace("%103 =", "%107 = OpLoad %C %tile\n%103 ="),
            "block": asm.replace("%103 =", "OpBranch %next\n%next = OpLabel\n%103 ="),
            "other tile": asm.replace("%pd =", "%other = OpVariable %ptr Function\n%pd =").replace(
                "OpStore %tile %104", "OpStore %other %104"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, source in variants.items():
                with self.subTest(name=name):
                    _, _, counts = self.module(Path(tmp), source)
                    self.assertEqual(counts.instructions_removed, 0 if name == "volatile" else 2)

    def test_subgroup_fragment_rebuild(self):
        dis = self.tool("SPIRV_DIS", "spirv-dis")
        with tempfile.TemporaryDirectory() as tmp:
            for op in ("Shuffle", "ShuffleXor", "Broadcast", "BroadcastFirst"):
                with self.subTest(op=op):
                    source = FRAGMENT.read_text().replace("ShuffleXor", op)
                    if op == "BroadcastFirst":
                        source = source.replace(" %mask\n", "\n")
                    _, after, counts = self.module(Path(tmp), source)
                    self.assertEqual(counts.instructions_removed, 8)
                    text = subprocess.check_output([dis, "--raw-id", after], text=True)
                    self.assertEqual(text.count("OpGroupNonUniform"), 1)
                    self.assertRegex(text, rf"%101 = OpGroupNonUniform{op} %\d+ %\d+ %100\b")

    def test_subgroup_fragment_requires_matching_transfers(self):
        asm = FRAGMENT.read_text()
        variants = {
            "scalar": asm.replace("%113 = OpGroupNonUniformShuffleXor %u %sg %112 %mask", "%113 = OpCopyObject %u %112"),
            "different source": asm.replace("%100 =", "%other = OpLoad %v %p\n%100 =").replace("%100 1", "%other 1"),
            "selector": asm.replace("%112 %mask", "%112 %zero"),
            "opcode": asm.replace("ShuffleXor", "Shuffle", 1),
            "order": asm.replace("%111 %113", "%113 %111"),
            "shared": asm.replace("OpReturn", "%extra = OpCopyObject %u %111\nOpReturn"),
            "precision": asm.replace("OpDecorate %x", "OpDecorate %111 RelaxedPrecision\nOpDecorate %x"),
            "block": asm.replace("%114 =", "OpBranch %next\n%next = OpLabel\n%114 ="),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, source in variants.items():
                with self.subTest(name=name):
                    before, after, _ = self.module(Path(tmp), source)
                    self.assertEqual(before.read_bytes(), after.read_bytes())

    def test_spirv_instruction_counts_and_shuffle_masks(self):
        dis = self.tool("SPIRV_DIS", "spirv-dis")
        with tempfile.TemporaryDirectory() as tmp:
            before, after, counts = self.module(Path(tmp))
            a, b = (subprocess.check_output([dis, "--raw-id", p], text=True, timeout=30) for p in (before, after))
            self.assertLess(after.stat().st_size, before.stat().st_size)
        op = re.compile(r"^\s*(?:%\d+ = )?(Op\w+)", re.MULTILINE)
        old, new = Counter(op.findall(a)), Counter(op.findall(b))
        targeted = ("OpCompositeExtract", "OpCompositeConstruct", "OpCompositeInsert", "OpBitcast")
        self.assertEqual(tuple(old[k] for k in targeted), (7, 1, 3, 2))
        self.assertFalse(any(new[k] for k in targeted))
        self.assertEqual((new["OpVectorShuffle"], new["OpCopyObject"]), (2, 1))
        self.assertEqual((counts.rebuilds, counts.bitcast_round_trips, counts.instructions_removed), (2, 1, 10))
        self.assertEqual(sum(old.values()) - sum(new.values()), 10)
        self.assertIn("%204 = OpVectorShuffle %5 %111 %113 3 4 1 6", b)
        self.assertIn("%215 = OpVectorShuffle %5 %113 %111 3 0 6 7", b)
        print(f"Vector rebuild/bitcast fixture: {sum(old.values())} -> {sum(new.values())} SPIR-V instructions", flush=True)

    def test_preserve_shared_lanes_decorated_values_and_packed_casts(self):
        asm = SPV.read_text()
        variants = {
            "shared extract": asm.replace("OpStore %110 %215", "%230 = OpIAdd %3 %200 %7\nOpStore %110 %215"),
            "decorated construct": asm.replace("OpDecorate %20", "OpDecorate %204 RelaxedPrecision\nOpDecorate %20"),
            "decorated intermediate extract": asm.replace("OpDecorate %20", "OpDecorate %200 RelaxedPrecision\nOpDecorate %20"),
            "decorated inner bitcast": asm.replace("OpDecorate %20", "OpDecorate %220 RelaxedPrecision\nOpDecorate %20"),
            "third source": asm.replace("%200 =", "%114 = OpLoad %5 %110\n%200 =").replace("%3 %111 1", "%3 %114 1"),
            "packed cast": asm.replace("%220 = OpBitcast %6", "%220 = OpBitcast %27").replace(
                "%7 = OpConstant", "%26 = OpTypeInt 64 0\n%27 = OpTypeVector %26 2\n%7 = OpConstant"
            ).replace("OpCapability Shader", "OpCapability Shader\nOpCapability Int64"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, source in variants.items():
                with self.subTest(name=name):
                    _, _, counts = self.module(Path(tmp), source)
                    expected = (2, 0) if name in ("packed cast", "decorated inner bitcast") else (1, 1)
                    self.assertEqual((counts.rebuilds, counts.bitcast_round_trips), expected)

    def test_fp16_vector_lanes_across_blocks(self):
        asm = SPV.read_text().replace(
            "OpCapability Shader",
            "OpCapability Shader\nOpCapability Float16\nOpCapability Int16\nOpCapability StorageBuffer16BitAccess",
        )
        asm = asm.replace("%4 = OpTypeFloat 32", "%28 = OpTypeInt 16 0\n%4 = OpTypeFloat 16")
        asm = asm.replace("%5 = OpTypeVector %3 4", "%5 = OpTypeVector %28 4")
        asm = asm.replace("OpCompositeExtract %3", "OpCompositeExtract %28")
        asm = asm.replace("%204 =", "OpBranch %300\n%300 = OpLabel\n%204 =")
        with tempfile.TemporaryDirectory() as tmp:
            _, _, counts = self.module(Path(tmp), asm)
        self.assertEqual((counts.rebuilds, counts.bitcast_round_trips, counts.instructions_removed), (2, 1, 10))

    def test_llvm_reference_before_after_counts_and_verify(self):
        opt = self.tool("OPT", "opt")
        fixture = FIXTURES / "vector_peepholes.ll"
        ir = subprocess.check_output([opt, "-passes=verify", "-S", fixture, "-o", "-"], text=True, timeout=30)
        pattern = re.compile(r"^\s+%[^ ]+ = (extractelement|insertelement|bitcast|shufflevector)\b", re.MULTILINE)
        before, after = ir.split("define <4 x i32> @after")
        self.assertEqual(Counter(pattern.findall(before)), {"extractelement": 4, "insertelement": 4, "bitcast": 2})
        self.assertEqual(pattern.findall(after), ["shufflevector"])

    def check_vulkan_bits(self, source, local, expected):
        if not runner.LVP:
            if os.environ.get("M2V_REQUIRE_E2E"):
                self.fail("lavapipe is required (install mesa-vulkan-drivers)")
            self.skipTest("lavapipe ICD not installed")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            before, after, _ = self.module(work, source)
            exe = runner.build(tmp)
            self.assertIsNotNone(exe, "could not build m2v-run (install libvulkan-dev)")
            # Signed zero, subnormals, infinity and NaN payloads must survive as bits.
            a = (0xA1, 0x7F800001, 0x80000000, 0x7FC0005A)
            b = (0xFFFFFFFF, 0xB2, 0x7F800000, 0x01)
            initial = work / "input.bin"
            initial.write_bytes(struct.pack("<8I", *a, *b))
            want = struct.pack("<8I", *expected(a, b))
            env = {**os.environ, "VK_ICD_FILENAMES": str(runner.LVP), "M2V_DEV": "0"}
            for module in (before, after):
                out = work / f"{module.stem}.bin"
                result = subprocess.run([exe, module, "main", "1", "1", "1", "--local", str(local), "1", "1",
                                         "--no-timestamps", "--buf", initial, "--dump", f"0:{out}"],
                                        env=env, capture_output=True, text=True, timeout=30, check=False)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(out.read_bytes(), want)

    def test_vulkan_bits_are_identical(self):
        self.check_vulkan_bits(SPV.read_text(), 1, lambda a, b: (b[3], b[0], a[2], a[3], a[3], b[0], a[1], b[2]))

    def test_subgroup_xor_swaps_whole_fragments(self):
        self.check_vulkan_bits(FRAGMENT.read_text(), 2, lambda a, b: b + a)

    def test_cli_keeps_candidate_free_module_byte_identical(self):
        script = ROOT / "sweep" / "spv_vector.py"
        blob = (ROOT / "host/m2v-host/tests/fixtures/descriptors.spv").read_bytes()
        with tempfile.TemporaryDirectory() as td:
            module = Path(td) / "plain.spv"
            module.write_bytes(blob)
            out = subprocess.check_output([sys.executable, str(script), str(module)], text=True, timeout=30)
            self.assertEqual(json.loads(out), {"rebuilds": 0, "bitcast_round_trips": 0, "instructions_removed": 0})
            self.assertEqual(module.read_bytes(), blob)

    def test_cli_passes_an_unparseable_module_through_for_spirv_val(self):
        # compile.sh runs the peephole before spirv-val: a module it cannot
        # parse must exit 0 untouched so the validator records the FAIL
        script = ROOT / "sweep" / "spv_vector.py"
        header = struct.pack("<5I", 0x07230203, 0x00010000, 0, 10, 0)
        # Two OpBitcast headers satisfy the prefilter. A malformed tail must
        # still be reported before trying to rewrite either instruction.
        pair = struct.pack("<8I", 4 << 16 | 124, 1, 2, 3, 4 << 16 | 124, 4, 5, 2)
        cases = (
            (b"\xde\xad\xbe\xef" * 6, "not a little-endian SPIR-V module"),
            (header + b"\0" * 4, "malformed instruction at word 5"),
            (header + pair + struct.pack("<I", 2 << 16), "malformed instruction at word 13"),
        )
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.spv"
            for blob, reason in cases:
                with self.subTest(reason=reason):
                    bad.write_bytes(blob)
                    out = subprocess.check_output([sys.executable, str(script), str(bad)], text=True, timeout=30)
                    self.assertEqual(json.loads(out)["skipped"], reason)
                    self.assertEqual(bad.read_bytes(), blob)
