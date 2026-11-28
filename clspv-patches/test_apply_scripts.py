import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = sorted(HERE.glob("apply-*.py"))


def literal(name, script):
    """Module-level string assignment from an apply-*.py script, as data."""
    tree = ast.parse(script.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def run(script, root):
    return subprocess.run([sys.executable, str(script), str(root)],
                          capture_output=True, text=True)


def tree(files):
    d = Path(tempfile.mkdtemp())
    for rel, content in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    g = ["git", "-C", str(d)]
    email = subprocess.run(["git", "config", "user.email"],
                           capture_output=True, text=True).stdout.strip()
    name = subprocess.run(["git", "config", "user.name"],
                          capture_output=True, text=True).stdout.strip()
    subprocess.run(g + ["init", "-q"], check=True)
    subprocess.run(g + ["config", "user.email", email], check=True)
    subprocess.run(g + ["config", "user.name", name], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "c0"], check=True)
    return d


# script name -> {file: content} that trips the idempotency "already" check.
PROD = "lib/SPIRVProducerPass.cpp"
SPB = "lib/SimplifyPointerBitcastPass.cpp"
ALREADY = {
    "apply-bool-vector-bitcast.py": {PROD: "GenerateBoolVectorBitcast"},
    "apply-continue-latch.py": {
        PROD: "no-unique-latch fallback keeps the last non-header block",
        "lib/ComputeStructuredOrder.cpp":
            "no-unique-latch fallback keeps the last non-header block",
        "lib/FixupStructuredCFGPass.cpp": "metal2vk: the helpers below rewrite the CFG"},
    "apply-coopmat-f16.py": {PROD: "M2vGenerateMma m2v_mma_f16"},
    "apply-coopmat-lowering.py": {
        PROD: "M2vGenerateMma case spv::OpTypeCooperativeMatrixKHR: MemoryModelVulkan M2vModuleUsesMma",
        "lib/Compiler.cpp": "__opencl_c_generic_address_space",
        "lib/BitcastUtils.cpp": "M2V: cannot group",
        SPB: "M2V: SimplifyPointerBitcast",
        "lib/ReplaceLLVMIntrinsicsPass.cpp": "case Intrinsic::trap:"},
    "apply-implicit-casts-converge.py": {SPB: "M2V-GIVEUP: implicit-casts-skip"},
    "apply-implicit-casts-hash-break.py": {SPB: "M2V-GIVEUP: implicit-casts-hash"},
    "apply-implicit-casts-lossless-merge.py": {
        SPB: "metal2vk:apply-implicit-casts-lossless-merge:v2"},
    "apply-isolate-continue-exits.py": {
        "lib/FixupStructuredCFGPass.cpp":
            "metal2vk: check every exit block of an inner loop against the latch"},
    "apply-m2v-marker.py": {"lib/Compiler.cpp": "m2v_spec_constants"},
    "apply-producer-private-ptr-access-chain.py": {PROD: "@NEW@"},
    "apply-ptr-convert-route.py": {"lib/BitcastUtils.cpp": "@NEW@@NEW2@"},
    "apply-simplify-iteration-hash-break.py": {SPB: "M2V-GIVEUP: spb-iter-hash"},
    "apply-simplify-no-exit.py": {
        SPB: 'errs() << "M2V-GIVEUP: spb-200iter\\n";'},
    "apply-simplify-ptr-bitcast-converge.py": {
        "lib/BitcastUtils.h": "x", "lib/BitcastUtils.cpp": "x",
        SPB: 'errs() << "M2V-GIVEUP: gepfromgep-skip\\n";',
        PROD: "requires the capability"},
    "apply-spb-converge.py": {SPB: "M2vReach M2vPU"},
    "apply-spec-constants.py": {
        PROD: "M2vGetSpecConstant",
        "lib/Compiler.cpp": "m2v_spec_constants",
        "lib/ClusterConstants.cpp": "__m2v_spec_",
        "lib/NormalizeGlobalVariable.cpp": "__m2v_spec_"},
    "apply-structured-merge-continue.py": {PROD: "RepairNestedMergeContinueCollisions"},
    "apply-untyped-capability-gate.py": {PROD: "@NEW@"},
    "apply-untyped-gep-predicate.py": {PROD: "@NEW@"},
}
NO_ALREADY = {"apply-undef-pointer-type.py"}


class ApplyScripts(unittest.TestCase):
    def test_every_script_refuses_an_empty_tree(self):
        for s in SCRIPTS:
            r = run(s, tempfile.mkdtemp())
            self.assertNotEqual(r.returncode, 0, f"{s.name} accepted an empty tree")

    def test_already_patched_trees_exit_clean(self):
        for name, files in ALREADY.items():
            files = dict(files)
            script = HERE / name
            for rel in list(files):
                if "@NEW@" in files[rel]:
                    files[rel] = files[rel].replace("@NEW@", literal("new", script))
                if "@NEW2@" in files[rel]:
                    files[rel] = files[rel].replace("@NEW2@", literal("new2", script))
            root = tree(files)
            r = run(script, root)
            self.assertEqual(r.returncode, 0, f"{name}: {r.stderr}")
            self.assertIn("already", r.stdout.lower(), name)

    def test_m2v_marker_applies_and_is_idempotent(self):
        root = tree({"lib/Compiler.cpp":
                     "header\n"
                     'static llvm::cl::opt<bool> cl_single_precision_constants(\n'
                     "tail\n"})
        s = HERE / "apply-m2v-marker.py"
        r = run(s, root)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = (root / "lib/Compiler.cpp").read_text()
        self.assertIn("m2v_spec_constants", out)
        self.assertIn('"m2v-spec-constants"', out)
        self.assertIn("cl_single_precision_constants", out)  # anchor kept
        r = run(s, root)
        self.assertEqual(r.returncode, 0)
        self.assertIn("already present", r.stdout)
        self.assertEqual(out, (root / "lib/Compiler.cpp").read_text())

    def test_m2v_marker_missing_anchor_fails_closed(self):
        root = tree({"lib/Compiler.cpp": "no anchor here\n"})
        r = run(HERE / "apply-m2v-marker.py", root)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("anchor not found", r.stderr)


if __name__ == "__main__":
    unittest.main()
