"""Packed joins: proof-boundary tests and matched captured Phonon dispatches."""

import json
import os
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import test_coopmat_epilogue as harness
import test_m2v_run as runner

ROOT = Path(__file__).resolve().parents[2]
PHONON = ROOT / "sweep/mlx-batch/mlx_audio_phonon_unpack_base5_v1.metal"
sys.path.insert(0, str(ROOT / "sweep"))
import m2v_sweep as sweep
from spv_coherent import instructions
from spv_insert import fold

U32, U8, S32, AMT, MASK, LO, HI, BYTE, BOUNDED, SHIFTED, RESULT = range(100, 111)


def inst(op, *args):
    return ((len(args) + 1) << 16 | op, *args)


def spv(*insns):
    words = [0x07230203, 0x00010500, 0, 200, 0]
    for i in insns:
        words.extend(i)
    return struct.pack(f"<{len(words)}I", *words)


def unpack(data):
    return struct.unpack(f"<{len(data) // 4}I", data)


def program(*body, offset=8, annotations=(), constants=()):
    # Structural fixtures isolate SSA proof boundaries. Real modules below
    # exercise the same rewrite under spirv-val and Vulkan.
    return spv(
        *annotations, inst(21, U32, 32, 0), inst(21, U8, 8, 0), inst(21, S32, 32, 1),
        inst(43, U32, AMT, offset), inst(43, U32, MASK, 255), *constants,
        inst(54, U32, 120, 0, 121), inst(55, U32, LO), inst(55, U32, HI),
        inst(55, U8, BYTE), inst(248, 122), *body, inst(253), inst(56),
    )


class PackedJoins(unittest.TestCase):
    def test_proven_widened_byte_chain_preserves_ids_and_propagates_bounds(self):
        src = program(
            inst(113, U32, BOUNDED, BYTE), inst(196, U32, SHIFTED, BOUNDED, AMT),
            inst(197, U32, RESULT, SHIFTED, BOUNDED),
            inst(196, U32, 112, HI, 113), inst(197, U32, 114, RESULT, 112),
            constants=(inst(43, U32, 113, 16),),
        )
        out, count = fold(src)
        self.assertEqual(count, 2)
        words = unpack(out)
        ops = [(op, p) for _, op, p in instructions(words)]
        self.assertNotIn(196, [op for op, _ in ops])
        inserts = [p for op, p in ops if op == 201]
        const = {p[1]: p[2] for op, p in ops if op == 43}
        self.assertEqual(inserts[0][:-1], (U32, RESULT, BOUNDED, BOUNDED, AMT))
        self.assertEqual(inserts[1][:-1], (U32, 114, RESULT, HI, 113))
        self.assertEqual([const[p[-1]] for p in inserts], [24, 16])
        # Only u32(24) gets a new ID; u32(16) must reuse the fixture's %113.
        self.assertEqual([p[-1] for p in inserts], [200, 113])
        self.assertEqual(words[3], 201)
        self.assertEqual(fold(out), (out, 0))

    def test_masked_low_field_can_be_joined_without_changing_extraction(self):
        src = program(inst(199, U32, BOUNDED, LO, MASK), inst(196, U32, SHIFTED, HI, AMT),
                      inst(197, U32, RESULT, BOUNDED, SHIFTED))
        out, count = fold(src)
        self.assertEqual(count, 1)
        self.assertIn((199, (U32, BOUNDED, LO, MASK)), [(op, p) for _, op, p in instructions(unpack(out))])

    def test_does_not_erase_shared_shift_or_join_overlapping_bits(self):
        shift = inst(196, U32, SHIFTED, HI, AMT)
        join = inst(197, U32, RESULT, BOUNDED, SHIFTED)
        zext = inst(113, U32, BOUNDED, BYTE)
        cases = {
            "unbounded": program(shift, inst(197, U32, RESULT, LO, SHIFTED)),
            "too wide": program(zext, shift, join, offset=7),
            "zero shift": program(zext, shift, join, offset=0),
            "out of width": program(zext, shift, join, offset=32),
            "another user": program(zext, shift, join, inst(128, U32, 123, SHIFTED, LO)),
            "different block": program(zext, shift, inst(249, 123), inst(248, 123), join),
            "decorated result": program(zext, shift, join, annotations=(inst(71, RESULT, 0),)),
            "different insert type": program(zext, inst(124, S32, 123, HI), inst(196, S32, SHIFTED, 123, AMT), join),
        }
        for name, src in cases.items():
            with self.subTest(name):
                self.assertEqual(fold(src), (src, 0))


def function_ops(data):
    ops, inside = Counter(), False
    for _, op, _ in instructions(unpack(data)):
        if op == 54:
            inside = True
        if inside:
            ops[op] += 1
        if op == 56:
            inside = False
    return ops


def phonon_buffers(path, rows):
    """Capture shape: 39 base-5 bytes -> eight words per row in each plane."""
    rng = random.Random(625)
    codes = ((0, 0), (0, 2), (1, 1), (2, 0), (2, 2))
    packed = bytearray()
    expected = [bytearray(), bytearray()]
    for _ in range(rows):
        symbols = [rng.randrange(5) for _ in range(130)]
        for i in range(0, len(symbols), 10):
            word = sum(s * 5**j for j, s in enumerate(symbols[i:i + 10]))
            packed.extend(word.to_bytes(3, "little"))
        for i in range(0, 128, 16):
            for plane in range(2):
                word = sum(codes[s][plane] << (2 * j) for j, s in enumerate(symbols[i:i + 16]))
                expected[plane].extend(struct.pack("<I", word))
    inputs = [packed, struct.pack("<2i", rows, 39), struct.pack("<I", 128), bytes(rows * 32), bytes(rows * 32)]
    buffers = []
    for n, data in enumerate(inputs):
        buf = path / f"buffer-{n}"
        buf.write_bytes(data)
        buffers += ["--buf", str(buf)]
    return buffers, [bytes(x) for x in expected]


@unittest.skipUnless(os.environ.get("M2V_REQUIRE_E2E"), "requires the sweep gate's toolchain")
class CapturedPhonon(unittest.TestCase):
    def test_phonon_shader_a_b(self):
        opt, val, dis = (harness.tool(k, t) for k, t in (
            ("OPT", "opt"), ("SPIRV_VAL", "spirv-val"), ("SPIRV_DIS", "spirv-dis"),
        ))
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            compiled = work / "out"
            src = work / PHONON.name
            src.write_bytes(PHONON.read_bytes())
            results = []
            for tag, defs in (("base", []), ("insert", ["-DM2V_PACKED_FIELD_INSERT"])):
                shutil.rmtree(compiled, ignore_errors=True)
                sweep._PRE_CACHE.clear()
                with mock.patch.object(sweep, "M2V_DEFS", defs):
                    row, paths = sweep.compile_entry(src, outdir=compiled, setname="cases")
                self.assertEqual(row["val"], "ok", row)
                ir = paths["ll"].read_bytes()
                subprocess.run([opt, "-passes=verify", "-disable-output", paths["ll"]], check=True, timeout=30)
                ir_ops = len(re.findall(rb"^  (?:%\S+ = )?[a-z]+\b", ir, re.MULTILINE))
                data = paths["spv"].read_bytes()
                module = work / f"{tag}.spv"
                module.write_bytes(data)
                subprocess.run([val, "--target-env", "vulkan1.3", module], check=True, timeout=30)
                asm = subprocess.check_output([dis, "--no-color", module], text=True, timeout=30)
                results.append((ir, ir_ops, function_ops(data), row, module, asm))

            a, b = results
            self.assertGreater(a[1], 0)
            self.assertEqual(a[:2], b[:2], "a post-clspv pass must not change LLVM input")
            n = b[3]["packed_field_joins"]
            self.assertGreater(n, 0, "no packable word assembly in captured Phonon shader")
            self.assertIn("OpBitFieldInsert", b[5])
            expected = a[2].copy()
            expected[196] -= n  # OpShiftLeftLogical
            expected[197] -= n  # OpBitwiseOr
            expected[201] += n  # OpBitFieldInsert
            self.assertEqual(+expected, b[2])
            print(f"Phonon (captured): LLVM {a[1]} -> {b[1]}, "
                  f"SPIR-V function instructions {sum(a[2].values())} -> {sum(b[2].values())}, {n} joins", flush=True)

            exe = runner.build(td)
            self.assertTrue(exe and runner.LVP, "Vulkan headers and lavapipe are required in the sweep gate")
            rows = 4096
            buffers, oracle = phonon_buffers(work, rows)
            env = {**os.environ, "VK_ICD_FILENAMES": str(runner.LVP), "M2V_DEV": "0"}
            out = [work / "base-q", work / "residual-q"]
            rounds = []
            for _ in range(2):
                cycle = []
                for _, _, _, row, module, _ in (a, b, b, a):
                    r = subprocess.run(
                        [str(exe), str(module), row["kernel"], str(rows), "1", "1", "--local", "8", "1", "1",
                         "--iters", "8", "--warmup", "2", *buffers, "--dump", f"3:{out[0]}", "--dump", f"4:{out[1]}"],
                        env=env, capture_output=True, text=True, timeout=90, check=False,
                    )
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual([p.read_bytes() for p in out], oracle)
                    sample = json.loads(r.stdout.strip().splitlines()[-1])["timing"]
                    cycle.append(sample["gpu_us"] / sample["iters"])
                rounds.append(cycle)
            ratio = statistics.median((x + w) / (y + z) for x, y, z, w in rounds)
            print(f"Phonon lavapipe ABBA (us/dispatch): {rounds}; paired ratio {ratio:.3f}x", flush=True)
