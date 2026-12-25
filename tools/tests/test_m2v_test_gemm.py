"""No GPU, no runner: m2v-test.py's gemm argument walk against reflections that
do not match the uzu Gemm contract.

The gemm case reads its reflection's argument ordinals by hand because bind()
cannot describe the 15-argument signature. Before gemm_bind, a module missing
the ordinal-2 output died on StopIteration, a POD ordinal the case does not
push died on KeyError, a module with no push constants died on max([]), and a
POD sized other than 4 bytes was slice-written out of place. Each is now a
CaseFail whose detail names the argument.
"""
import importlib.util
from pathlib import Path
import sys
import unittest

REPO = Path(__file__).resolve().parents[2]
DRIVER = REPO / "m2v-test.py"


def load_driver():
    sys.argv = ["m2v-test.py", "/tmp/m2v-gemm-bind-unused", "/bin/false", "/tmp/no-such-spvdir"]
    spec = importlib.util.spec_from_file_location("m2v_test_gemm", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = load_driver()

PODS = {13: 0, 14: 0}


def kern(*args):
    return {"name": "gemm_f32_t64x64x32", "args": list(args)}


def buf(ordinal, binding=None):
    return {"ordinal": ordinal, "kind": "storage_buffer", "set": 0,
            "binding": ordinal if binding is None else binding}


def pod(ordinal, offset, size=4):
    return {"ordinal": ordinal, "kind": "pod_push_constant", "offset": offset, "size": size}


class GemmBindTests(unittest.TestCase):
    def test_valid_signature_binds_and_sizes(self):
        k = kern(buf(0), buf(1), buf(2), buf(11), buf(12), pod(13, 0), pod(14, 4))
        binds, c_index, size = M.gemm_bind(k, {"PushConstantNumWorkgroups": {"offset": 8, "size": 12}}, PODS)
        self.assertEqual([a["ordinal"] for a in binds], [0, 1, 2, 11, 12])
        self.assertEqual(c_index, 2)
        self.assertEqual(size, 20)

    def test_missing_output_ordinal_refused(self):
        k = kern(buf(0), buf(1), buf(11), buf(12), pod(13, 0), pod(14, 4))
        with self.assertRaises(M.CaseFail) as cm:
            M.gemm_bind(k, {}, PODS)
        self.assertEqual(cm.exception.status, "error")
        self.assertIn("ordinal 2", cm.exception.detail)

    def test_unexpected_pod_ordinal_refused(self):
        # was a raw KeyError on pods[a["ordinal"]]
        k = kern(buf(0), buf(2), pod(5, 0), pod(13, 4), pod(14, 8))
        with self.assertRaises(M.CaseFail) as cm:
            M.gemm_bind(k, {}, PODS)
        self.assertIn("ordinal 5", cm.exception.detail)

    def test_wrong_sized_pod_refused(self):
        # was a silent slice write: push_buf[o:o+4] on an 8-byte field
        k = kern(buf(0), buf(2), pod(13, 0, size=8), pod(14, 8))
        with self.assertRaises(M.CaseFail):
            M.gemm_bind(k, {}, PODS)

    def test_no_push_constants_sizes_zero(self):
        # was ValueError on max([])
        binds, c_index, size = M.gemm_bind(kern(buf(2)), {}, PODS)
        self.assertEqual(size, 0)
        self.assertEqual(c_index, 0)


if __name__ == "__main__":
    unittest.main()
