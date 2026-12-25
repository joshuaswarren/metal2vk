#!/usr/bin/env python3
"""sweep/parity_compare.py: the mlx-output collection must be all-or-nothing.

A kernel whose mlx side saved only some of its outputs is a no-reference row,
not a KeyError: the run path builds want_all through _want_from_mlx, the same
helper compare_only uses. No runner, no GPU, no sweep json.
"""
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "sweep"))

import parity_common as pc  # noqa: E402
import parity_compare  # noqa: E402

KERNEL = "omlx_qwen35_moe_router_topk"  # two outputs: indices u32, scores bf16


class WantFromMlxTests(unittest.TestCase):
    def _kern(self):
        return next(k for k in pc.KERNELS if k["name"] == KERNEL)

    def test_all_outputs_saved_returns_the_dict(self):
        with tempfile.TemporaryDirectory() as td:
            kdir = pathlib.Path(td)
            for o in self._kern()["outputs"]:
                np.save(kdir / f"out_{o[0]}.npy", np.zeros(8, np.float32))
            want = parity_compare._want_from_mlx(kdir, self._kern()["outputs"])
            self.assertEqual(set(want), {"indices", "scores"})

    def test_a_partial_save_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            kdir = pathlib.Path(td)
            np.save(kdir / "out_indices.npy", np.zeros(8, np.uint32))
            # out_scores.npy was never written: the mlx side died mid-kernel
            self.assertIsNone(
                parity_compare._want_from_mlx(kdir, self._kern()["outputs"]))

    def test_no_outputs_saved_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(
                parity_compare._want_from_mlx(
                    pathlib.Path(td), self._kern()["outputs"]))


class CompareOnlyPartialOutputsTests(unittest.TestCase):
    def test_partial_mlx_outputs_are_no_reference_not_a_crash(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            kern = next(k for k in pc.KERNELS if k["name"] == KERNEL)
            kdir = root / "mlx" / KERNEL
            cdir = root / "cmp" / KERNEL
            kdir.mkdir(parents=True)
            cdir.mkdir(parents=True)
            np.save(kdir / "probs.npy", np.zeros((1, 32), np.float32))
            # the metal2vk side saved both outputs; the mlx side saved only one
            np.save(kdir / "out_indices.npy", np.zeros((1, 8), np.uint32))
            for o in kern["outputs"]:
                np.save(cdir / f"out_{o[0]}.npy", np.zeros((1, 8), np.float32))
            tsv = root / "parity.tsv"
            parity_compare.compare_only(root / "mlx", root / "cmp", KERNEL, tsv)
            row = tsv.read_text().splitlines()[-1]
            self.assertIn("no-reference", row)
            self.assertIn("mlx outputs missing", row)


if __name__ == "__main__":
    unittest.main()
