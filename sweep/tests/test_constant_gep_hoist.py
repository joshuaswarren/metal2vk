"""Oracle checks for the optional native LLVM constant-buffer GEP pass."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = "function(m2v-hoist-constant-gep),verify"
ACCESS = re.compile(r"\bOp(?:InBounds)?(?:Ptr)?AccessChain\b")
OP = re.compile(r"^\s*(?:%\S+\s*=\s*)?Op\w+\b", re.MULTILINE)


def tool(var, default):
    name = os.environ.get(var, default)
    executable = shutil.which(name)
    if executable:
        return executable
    if os.environ.get("M2V_REQUIRE_CONSTANT_GEP"):
        raise AssertionError(f"missing required tool {var}={name}")
    raise unittest.SkipTest(f"{name} unavailable")


def run(*cmd):
    p = subprocess.run([str(arg) for arg in cmd], text=True, capture_output=True, timeout=90, check=False)
    if p.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))}\n{p.stderr}\n{p.stdout}")
    return p.stdout


def function(ir, name):
    return re.search(r"^define[^\n]*@" + name + r"\([^{}]*\{\n(.*?)^}", ir, re.MULTILINE | re.DOTALL)[1]


def blocks(ir):
    parts = re.split(r"^([\w.]+):[^\n]*\n", ir, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def gep_counts(ir):
    tile = function(ir, "constant_tile")
    by_block = blocks(tile)
    return {"static_geps": tile.count("getelementptr"),
            "in_loop_geps": sum(text.count("getelementptr") for label, text in by_block.items()
                                if label not in ("entry", "done"))}


class ConstantGEPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.opt = tool("OPT", "opt")
        path = os.environ.get("M2V_CONSTANT_GEP_PLUGIN")
        if not path or not Path(path).is_file():
            if os.environ.get("M2V_REQUIRE_CONSTANT_GEP"):
                raise AssertionError("missing M2V_CONSTANT_GEP_PLUGIN")
            raise unittest.SkipTest("optional constant GEP plugin unavailable")
        cls.plugin = Path(path)
        out = os.environ.get("M2V_CONSTANT_GEP_OUT")
        if out:
            cls.out = Path(out)
            cls.out.mkdir(parents=True, exist_ok=True)
        else:
            temp = tempfile.TemporaryDirectory()
            cls.addClassCleanup(temp.cleanup)
            cls.out = Path(temp.name)

    def compile_ir(self, fixture):
        source = HERE / f"constant_gep_{fixture}.ll"
        before = self.out / f"{fixture}.before.ll"
        after = self.out / f"{fixture}.after.ll"
        run(self.opt, "-passes=verify", "-S", source, "-o", before)
        run(self.opt, "-load-pass-plugin", self.plugin, f"-passes={PIPELINE}", "-S", source, "-o", after)
        run(self.opt, "-passes=verify", "-disable-output", after)
        return before, after

    def test_ir_counts_and_no_load_motion(self):
        before, after = self.compile_ir("tile")
        base = before.read_text()
        head = after.read_text()
        counts = {"before": gep_counts(base), "after": gep_counts(head)}
        self.assertEqual(counts, {"before": {"static_geps": 5, "in_loop_geps": 5},
                                  "after": {"static_geps": 4, "in_loop_geps": 3}})
        changed = blocks(function(head, "constant_tile"))
        original = blocks(function(base, "constant_tile"))
        for block in original:
            self.assertEqual(changed[block].count("load i32"), original[block].count("load i32"))
            self.assertEqual(changed[block].count("store i32"), original[block].count("store i32"))
        self.assertIn("getelementptr inbounds %Params", changed["entry"])
        self.assertIn("%device.addr = getelementptr", changed["latch"])
        self.assertIn("%tile.addr = getelementptr", changed["latch"])
        self.assertNotIn("getelementptr i8", head)
        (self.out / "llvm-counts.json").write_text(json.dumps(counts, indent=2) + "\n")
        print("LLVM", counts, flush=True)

    def test_nested_types_and_guarded_successor(self):
        _, after = self.compile_ir("boundaries")
        ir = after.read_text()
        nested = blocks(function(ir, "nested"))
        self.assertIn("%record = getelementptr", nested["entry"])
        self.assertIn("%always = getelementptr", nested["entry"])
        self.assertIn("%outer.idx = getelementptr", nested["outer"])
        self.assertIn("%inner.idx = getelementptr", nested["inner"])
        typed = blocks(function(ir, "typed"))
        self.assertIn("%wide = getelementptr i64", typed["entry"])
        self.assertIn("%bounded = getelementptr inbounds i32", typed["entry"])
        self.assertNotIn("%matching", ir)
        guarded = blocks(function(ir, "guarded"))
        self.assertIn("%guarded.addr = getelementptr", guarded["loop"])

    def test_opencl_spirv_counts(self):
        translate = tool("LLVM_SPIRV", "llvm-spirv")
        val = tool("SPIRV_VAL", "spirv-val")
        dis = tool("SPIRV_DIS", "spirv-dis")
        counts = {}
        for arm, ir in zip(("before", "after"), self.compile_ir("tile"), strict=True):
            bc = self.out / f"{arm}.bc"
            spv = self.out / f"{arm}.opencl.spv"
            run(self.opt, "-passes=verify", ir, "-o", bc)
            run(translate, "--spirv-max-version=1.0", bc, "-o", spv)
            run(val, "--target-env", "opencl2.0", spv)
            text = run(dis, spv)
            (self.out / f"{arm}.opencl.spvasm").write_text(text)
            counts[arm] = {"access_chains": len(ACCESS.findall(text)), "instructions": len(OP.findall(text))}
        self.assertEqual(counts["before"]["access_chains"], counts["after"]["access_chains"] + 1)
        self.assertLess(counts["after"]["instructions"], counts["before"]["instructions"])
        (self.out / "opencl-spirv-counts.json").write_text(json.dumps(counts, indent=2) + "\n")
        print("Validated OpenCL SPIR-V", counts, flush=True)

    def test_vulkan_spirv_counts_if_pinned_clspv_is_available(self):
        compiler = os.environ.get("CLSPV")
        if not compiler:
            self.skipTest("pinned clspv cache unavailable; OpenCL translator test is separate")
        val = tool("CLSPV_SPIRV_VAL", "spirv-val")
        dis = tool("CLSPV_SPIRV_DIS", "spirv-dis")
        counts = {}
        for arm, ir in zip(("before", "after"), self.compile_ir("tile"), strict=True):
            spv = self.out / f"{arm}.vulkan.spv"
            run(compiler, "-x", "ir", "--cl-std=CLC++2021", "--fp16", "--inline-entry-points",
                "--spv-version=1.5", "--long-vector", ir, "-o", spv)
            run(val, "--target-env", "vulkan1.3", spv)
            text = run(dis, spv)
            (self.out / f"{arm}.vulkan.spvasm").write_text(text)
            counts[arm] = {"access_chains": len(ACCESS.findall(text)), "instructions": len(OP.findall(text))}
        # clspv runs LLVM optimizers itself and can already hoist this shape.
        # Record its actual counts without turning an IR win into a GPU claim.
        (self.out / "vulkan-spirv-counts.json").write_text(json.dumps(counts, indent=2) + "\n")
        print("Validated Vulkan SPIR-V", counts, flush=True)


if __name__ == "__main__":
    unittest.main()
