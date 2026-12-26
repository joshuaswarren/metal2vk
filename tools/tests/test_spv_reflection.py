"""Check that binary reflection keeps the disassembly path's JSON contract."""
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "host/m2v-host/tests/fixtures"
SCRIPT = ROOT / "m2v-reflect.py"
spec = importlib.util.spec_from_file_location("m2v_reflect", SCRIPT)
reflector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reflector)


def versioned_fixture(name):
    # The committed Vulkan fixtures use a versionless import, which older
    # spirv-dis versions print as numeric instructions. Switch the import to
    # .5 (the version clspv emits) without changing the shader or its records.
    data = (FIXTURES / name).read_bytes()
    old = b"NonSemantic.ClspvReflection\0"
    start = data.index(old) - 8
    header, result = struct.unpack_from("<2I", data, start)
    assert header & 0xffff == 11  # OpExtInstImport
    new = b"NonSemantic.ClspvReflection.5\0"
    new = new.ljust((len(new) + 3) // 4 * 4, b"\0")
    return (data[:start] + struct.pack("<2I", ((2 + len(new) // 4) << 16) | 11, result)
            + new + data[start + (header >> 16) * 4:])


class BinaryReflectionTests(unittest.TestCase):
    def test_binary_fixture_golden_without_a_disassembler(self):
        for name, oracle in (("descriptors.spv", "descriptors.json"), ("vary_add.spv", "vary.json")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                module = Path(temp) / name
                module.write_bytes(versioned_fixture(name))
                expected = json.loads((FIXTURES / oracle).read_text())
                expected["module"] = str(module)
                with patch.dict(os.environ, clear=True), patch.object(reflector, "disassembled_metadata") as fallback:
                    self.assertEqual(reflector.reflect(str(module)), expected)
                    fallback.assert_not_called()

    @unittest.skipUnless(shutil.which("spirv-dis") and shutil.which("spirv-val"), "SPIRV-Tools not installed")
    def test_binary_and_disassembler_cli_are_byte_identical(self):
        env = {k: v for k, v in os.environ.items() if k != "SPIRV_DIS"}
        for name in ("descriptors.spv", "vary_add.spv"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                module = Path(temp) / name
                module.write_bytes(versioned_fixture(name))
                subprocess.run(["spirv-val", "--target-env", "vulkan1.3", module], check=True)
                cli = [sys.executable, SCRIPT, module]
                direct = subprocess.check_output(cli, env=env)
                legacy = subprocess.check_output(cli, env={**env, "SPIRV_DIS": shutil.which("spirv-dis")})
                self.assertEqual(direct, legacy)

    def test_versionless_and_malformed_modules_do_not_use_fast_path(self):
        data = versioned_fixture("descriptors.spv")
        for broken in ((FIXTURES / "descriptors.spv").read_bytes(), data[:-4], data[:20] + b"\0" * 4 + data[24:]):
            with self.subTest(size=len(broken)), self.assertRaises(reflector.NeedsDisassembly):
                reflector.binary_metadata(broken)

    @unittest.skipUnless(shutil.which("spirv-dis") and shutil.which("spirv-val"), "SPIRV-Tools not installed")
    def test_unmapped_capability_preserves_disassembler_output(self):
        with tempfile.TemporaryDirectory() as temp:
            module = Path(temp) / "other_capability.spv"
            data = versioned_fixture("descriptors.spv")
            # A valid capability outside the binary reader's small name table.
            module.write_bytes(data[:20] + struct.pack("<2I", (2 << 16) | 17, 50) + data[20:])
            subprocess.run(["spirv-val", "--target-env", "vulkan1.3", module], check=True)
            env = {key: value for key, value in os.environ.items() if key != "SPIRV_DIS"}
            with patch.dict(os.environ, env, clear=True), patch.object(
                reflector, "disassembled_metadata", wraps=reflector.disassembled_metadata
            ) as fallback:
                out = reflector.reflect(str(module))
                fallback.assert_called_once_with(str(module))
            self.assertEqual(out["capabilities"], ["ImageQuery", "Shader"])
            self.assertEqual(len(out["kernels"]), 2)

    def test_spirv_dis_remains_an_explicit_override(self):
        with (
            patch.dict(os.environ, {"SPIRV_DIS": "my-spirv-dis"}),
            patch.object(reflector.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout="  OpCapability Shader\n"
            )) as run,
        ):
            self.assertEqual(reflector.reflect("ignored.spv")["capabilities"], ["Shader"])
            run.assert_called_once_with(["my-spirv-dis", "--no-header", "ignored.spv"],
                                        capture_output=True, text=True, check=True)


if __name__ == "__main__":
    unittest.main()
