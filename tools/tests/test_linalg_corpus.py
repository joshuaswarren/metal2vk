"""The five mlx linalg kernels are the parse/compile corpus, and the shim accepts cholesky_mpp's MPP calls."""

import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sweep" / "mlx-linalg"))
import corpus
import run as linalg

HEADER = ROOT / "include" / "MetalPerformancePrimitives" / "MetalPerformancePrimitives.h"

# The MPP surface cholesky_mpp.metal actually calls, without the mlx tree.
FIXTURE = textwrap.dedent("""\
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;

    template <bool Upper>
    [[kernel]] void cholesky_update_mpp(
        device float* a [[buffer(0)]],
        constant int& n [[buffer(1)]]) {
      using Shape = dextents<int, 2>;
      using Tensor = tensor<device float, Shape, tensor_inline>;
      auto strides = array<int, 2>{1, n};
      Tensor panel(a, Shape(8, 4), strides);
      constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
          32, 32, int(dynamic_extent), Upper, !Upper, false);
      static_assert(desc.m2v_mode == mpp::tensor_ops::matmul2d_descriptor::mode::multiply,
                    "omitted mode is multiply");
      static_assert(desc.m2v_k == 0xFFF, "int(dynamic_extent) packs as the K sentinel");
      mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
      auto lhs = panel.slice(0, 0);
      auto product = op.template get_destination_cooperative_tensor<
          decltype(lhs), decltype(lhs), float>();
      op.run(lhs, lhs, product);
      decltype(product) c;
      c.load(lhs);
      for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) c[i] -= product[i];
      }
      c.store(lhs);
    }
    """)


class LinalgCorpus(unittest.TestCase):
    def test_corpus_is_the_five_upstream_files(self):
        self.assertEqual(corpus.FILES, (
            "cholesky.metal",
            "cholesky_mpp.metal",
            "qr.metal",
            "svd.metal",
            "svd_bidiagonal.metal",
        ))
        self.assertEqual(corpus.MLX_SHA, "5f50585850b0dea0691b7c87c3cbefabb40f464b")
        self.assertTrue(corpus.MLX_SHA.startswith("5f50585850"))

    def test_header_declares_the_cholesky_mpp_surface(self):
        text = HEADER.read_text()
        self.assertIn("mode md = mode::multiply", text)
        self.assertIn("dynamic_extent", text)
        self.assertIn("get_capacity()", text)
        self.assertIn("is_valid_element(", text)
        # metal_tensor names, found through `using namespace metal` in the kernel.
        self.assertIn("using mpp::tensor_ops::dextents", text)
        self.assertIn("using mpp::tensor_ops::tensor;", text)
        self.assertIn("using mpp::tensor_ops::tensor_inline", text)

    def test_cholesky_mpp_fixture_parses(self):
        if not linalg.clang_can_parse():
            self.skipTest(f"{linalg.clang_bin()} cannot parse C++ for OpenCL")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "fixture.metal"
            src.write_text(FIXTURE)
            ok, err = linalg.parse_file(src, tmp)
            self.assertTrue(ok, err)

    def test_upstream_linalg_files_enter_the_corpus(self):
        if shutil.which(linalg.clang_bin()) is None:
            self.skipTest(f"{linalg.clang_bin()} is not installed")
        if shutil.which("git") is None:
            self.skipTest("git is not installed")
        src = os.environ.get("MLX_LINALG_SRC")
        if src:
            root = Path(src)
        else:
            root = Path(tempfile.mkdtemp(prefix="mlx-linalg-"))
            self.addCleanup(shutil.rmtree, root, True)
        kernels = linalg.fetch(root)
        rows = linalg.parse_all(kernels, root)
        failed = [r for r in rows if r["parse"] != "ok"]
        self.assertEqual(failed, [], "\n".join(f"{r['file']}: {r['error']}" for r in failed))
        by_file = {r["file"]: r["entries"] for r in rows}
        self.assertEqual(by_file["cholesky_mpp.metal"], [
            "cholesky_update_mpp_l", "cholesky_update_mpp_u"])
        self.assertGreaterEqual(len(by_file["cholesky.metal"]), 6)
        self.assertGreaterEqual(len(by_file["qr.metal"]), 6)
        self.assertGreaterEqual(len(by_file["svd.metal"]), 8)
        self.assertGreaterEqual(len(by_file["svd_bidiagonal.metal"]), 8)


if __name__ == "__main__":
    unittest.main()
