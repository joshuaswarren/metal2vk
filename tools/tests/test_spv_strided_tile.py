from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT / "sweep"))
sys.path.insert(0, str(ROOT / "bench"))
from spv_strided_tile import pad
from strided_tile_abba import build, counts


SPIRV_TOOLS = ("glslangValidator", "spirv-opt", "spirv-val", "spirv-as", "spirv-dis")


@unittest.skipUnless(all(map(shutil.which, SPIRV_TOOLS)), "SPIR-V tools required")
class StridedTileTest(unittest.TestCase):
    def check_shader(self, old="", new="", changed=1, aligned=False):
        source = (ROOT / "bench/strided_tile.comp").read_text()
        with tempfile.TemporaryDirectory() as tmp:
            shader, spv = (Path(tmp) / name for name in ("tile.comp", "tile.spv"))
            shader.write_text(source.replace(old, new) if old else source)
            build(shader, spv)
            if aligned:
                self.assertEqual(pad(spv.read_bytes())[1], 1)
                asm = subprocess.check_output(["spirv-dis", spv], text=True)
                ptr = re.findall(r"(%\w+) = OpAccessChain %\w+ %tile %\w+", asm)[-1]
                stmt = f"OpLoad %uint {ptr}"
                self.assertIn(stmt, asm)
                subprocess.run(["spirv-as", "--target-env", "vulkan1.3", "-o", spv, "-"],
                               input=asm.replace(stmt + "\n", stmt + " Aligned 16\n"), text=True, check=True)
            raw = spv.read_bytes()
            after, count = pad(raw)
            self.assertEqual(count, changed)
            if not changed:
                self.assertEqual(after, raw)
                return
            self.assertEqual(pad(after), (after, 0))
            spv.write_bytes(after)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
            dis = subprocess.check_output(["spirv-dis", spv], text=True)
            self.assertRegex(dis, r"OpTypeArray %uint %uint_33")
            self.assertRegex(dis, r"OpAccessChain %\w+ %tile %\w+ %\w+")
            self.assertLess(counts(after)["function_ops"], counts(raw)["function_ops"])

    def test_pad_only_shared_tile(self):
        self.check_shader()

    def test_commuted_add_and_shift(self):
        self.check_shader("tile[32u * x + y]", "tile[y + (x << 5u)]")

    def test_unproven_column_leaves_entire_tile_unchanged(self):
        self.check_shader("tile[32u * x + y]", "tile[32u * x + (gl_LocalInvocationID.y & 63u)]", changed=0)

    def test_literal_column_at_row_boundary(self):
        self.check_shader("tile[32u * x + y]", "tile[32u * (gl_LocalInvocationID.y & 31u) + 32u]", changed=0)

    def test_stronger_alignment_leaves_entire_tile_unchanged(self):
        self.check_shader("tile[32u * x + y]", "tile[32u * x + 0u]", changed=0, aligned=True)


if __name__ == "__main__":
    unittest.main()
