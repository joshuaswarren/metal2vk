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
    subprocess.run(g + ["init", "-q"], check=True)
    subprocess.run(g + ["config", "user.email", "ci@m2v.test"], check=True)
    subprocess.run(g + ["config", "user.name", "ci"], check=True)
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
    "apply-coopmat-matmul2d.py": {PROD: "M2vGenerateMma m2v_matmul2d_f32"},
    "apply-coopmat-epilogue.py": {PROD: "M2vGenerateMatmul2d M2vGenerateCm16"},
    "apply-coopmat-bf16-tile.py": {PROD: "M2vGenerateCm16 M2vEmitCm16Bf16"},
    "apply-coopmat-int8.py": {PROD: "M2vGenerateCm16 M2vGenerateCm16i"},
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
    "apply-pointer-type-fatal.py": {PROD: "@NEW@"},
    "apply-producer-private-ptr-access-chain.py": {PROD: "@NEW@"},
    "apply-producer-ptr-select.py": {PROD: "LowerPointerSelects(*module);"},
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

# every anchor apply-coopmat-matmul2d.py needs, in the shape apply-coopmat-lowering.py leaves them
COOPMAT_TREE = {
    PROD:
        "static bool M2vModuleUsesMma(const Module *M) { return M; }\n"
        "  SPIRVID M2vVar[4];\n"
        "SPIRVID SPIRVProducerPassImpl::M2vGenerateMma(CallInst *Call) {\n"
        "}\n"
        "    return M2vGenerateMma(Call);\n"
        "      M2vEmitCoopVars(F);\n"
        "    case spv::OpStore:\n"
        "    case spv::OpImageWrite:\n"
        "    case spv::OpCooperativeMatrixMulAddKHR:\n",
    "lib/Types.cpp":
        "    case clspv::Builtins::kBuiltinNone:\n"
        "      if (!call->getCalledFunction()->isDeclaration()) {\n",
}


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

    def test_relative_shuffle_applies_and_preserves_the_absolute_writer(self):
        script = HERE / "apply-relative-shuffle.py"
        call, writer = literal("CALL", script), literal("WRITER", script)
        root = tree({PROD: call + writer})
        r = run(script, root)
        self.assertEqual(r.returncode, 0, r.stderr)
        text = (root / PROD).read_text()
        self.assertIn("CapabilityGroupNonUniformShuffleRelative", text)
        self.assertIn("Call->getArgOperand(0) << Call->getArgOperand(1)", text)
        self.assertIn(writer + literal("RELATIVE_CASES", script), text)
        self.assertIn(call, text)
        r = run(script, root)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((root / PROD).read_text(), text)

    def test_integer_product_preserves_existing_subgroup_writer_and_all_group_modes(self):
        script = HERE / "apply-integer-subgroup-product.py"
        call, writer = literal("CALL", script), literal("WRITER", script)
        root = tree({PROD: call + writer})
        result = run(script, root)
        self.assertEqual(result.returncode, 0, result.stderr)
        text = (root / PROD).read_text()
        self.assertIn(writer + literal("WRITE_PRODUCT", script), text)
        self.assertIn("CapabilityGroupNonUniformArithmetic", text)
        for mode in ("Reduce", "InclusiveScan", "ExclusiveScan"):
            self.assertIn("spv::GroupOperation" + mode, text)
        self.assertIn("<< M2vProductOp << Call->getArgOperand(0)", text)
        self.assertIn(call, text)
        result = run(script, root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((root / PROD).read_text(), text)

    def test_integer_product_rejects_producer_drift(self):
        script = HERE / "apply-integer-subgroup-product.py"
        call, writer = literal("CALL", script), literal("WRITER", script)
        for original in (call, writer, call + call + writer):
            with self.subTest(original=original):
                root = tree({PROD: original})
                self.assertNotEqual(run(script, root).returncode, 0)
                self.assertEqual((root / PROD).read_text(), original)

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

    def test_matmul2d_applies_and_is_idempotent(self):
        root = tree(COOPMAT_TREE)
        s = HERE / "apply-coopmat-matmul2d.py"
        r = run(s, root)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = (root / PROD).read_text()
        self.assertIn("m2v_matmul2d_f32", out)
        self.assertIn("OpCooperativeMatrixMulAddKHR", out)
        self.assertIn("OpCooperativeMatrixLoadKHR", out)
        self.assertIn("OpCooperativeMatrixStoreKHR", out)
        self.assertIn("OpConstantNull", out)
        self.assertIn("M2vGenerateMma", out)  # coopmat-lowering's code kept
        # the binary writer aborts on an opcode without a case, and clspv cannot type the builtin's pointers by itself
        self.assertIn("case spv::OpCooperativeMatrixLoadKHR:", out)
        self.assertIn("case spv::OpCooperativeMatrixStoreKHR:", out)
        self.assertIn('m2v.contains("_f32")', (root / "lib/Types.cpp").read_text())
        r = run(s, root)
        self.assertEqual(r.returncode, 0)
        self.assertIn("already", r.stdout.lower())
        self.assertEqual(out, (root / PROD).read_text())

    def test_epilogue_applies_after_matmul2d_and_is_idempotent(self):
        root = tree(COOPMAT_TREE)
        s = HERE / "apply-coopmat-epilogue.py"
        self.assertNotEqual(run(s, root).returncode, 0)  # needs matmul2d first
        self.assertEqual(run(HERE / "apply-coopmat-matmul2d.py", root).returncode, 0)
        r = run(s, root)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = (root / PROD).read_text()
        for op in ("zero", "load", "mma", "bias", "length", "get", "set", "store"):
            self.assertIn(f'Op == "{op}"', out)
        self.assertIn("case spv::OpCooperativeMatrixLengthKHR:", out)
        self.assertEqual(run(s, root).returncode, 0)
        self.assertEqual(out, (root / PROD).read_text())

    def test_int8_applies_after_the_epilogue_and_is_idempotent(self):
        root = tree(COOPMAT_TREE)
        s = HERE / "apply-coopmat-int8.py"
        self.assertEqual(run(HERE / "apply-coopmat-matmul2d.py", root).returncode, 0)
        self.assertNotEqual(run(s, root).returncode, 0)  # needs the epilogue first
        self.assertEqual(run(HERE / "apply-coopmat-epilogue.py", root).returncode, 0)
        r = run(s, root)
        self.assertEqual(r.returncode, 0, r.stderr)
        out, types = (root / PROD).read_text(), (root / "lib/Types.cpp").read_text()
        for op in ("zero", "load", "store"):
            self.assertIn(f'Op == "{op}"', out)
        self.assertIn('if (Op == "mma_s8" || Op == "mma_u8")', out)
        self.assertIn("CooperativeMatrixOperandsMatrixASignedComponentsKHRMask", out)
        self.assertNotIn("SaturatingAccumulationKHRMask", out)
        self.assertIn('starts_with("m2v_cm16i_mma") ? 8 : 32', types)
        self.assertEqual(run(s, root).returncode, 0)
        self.assertEqual((out, types), ((root / PROD).read_text(), (root / "lib/Types.cpp").read_text()))

    def test_every_script_is_in_the_ci_patch_list(self):
        # an unlisted script is never built: tools/apply-clspv-patches.sh reads the same line
        workflow = (HERE.parent / ".github/workflows/sweep.yml").read_text()
        listed = next(l for l in workflow.splitlines() if "for p in apply-" in l)
        self.assertEqual([s.name for s in SCRIPTS if s.name not in listed.split("; do")[0].split()], [])

    def test_matmul2d_without_coopmat_lowering_fails_closed(self):
        root = tree({PROD: "no coopmat code here\n"})
        r = run(HERE / "apply-coopmat-matmul2d.py", root)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
