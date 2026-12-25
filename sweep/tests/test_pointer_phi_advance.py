"""sweep/pointer_phi_to_index.py: the advance incoming must be a constant-stride
GEP chain off the phi — all of it, and nothing else.

Two ways the walk went wrong. A constant chain `gep(gep(%p, 5), 2)` recorded
only the last GEP's bytes as the stride (5, not 7), so the rewritten index phi
under-advanced by the bytes walked before reaching the phi. A chain with a
dynamic index `gep(gep(%p, 5), %j)` recorded a "constant" stride anyway, so a
step that depends on a value became the literal 5 — the new phi is not the old
one on either count, and a wrong rewrite is worse than a phi left for clspv.
"""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pointer_phi_to_index", HERE.parent / "pointer_phi_to_index.py")
pass_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pass_)

CHAIN = """define spir_kernel void @walk(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %n) {
entry:
  %s = getelementptr inbounds i8, ptr addrspace(1) %x, i32 1
  br label %loop

loop:
  %p = phi ptr addrspace(1) [ %adv, %loop ], [ %s, %entry ]
  %v = load i8, ptr addrspace(1) %p, align 1
  store i8 %v, ptr addrspace(1) %out, align 1
  %mid = getelementptr inbounds i8, ptr addrspace(1) %p, i32 5
  %adv = getelementptr inbounds i8, ptr addrspace(1) %mid, i32 2
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]
  %k.next = add i32 %k, 1
  %again = icmp ult i32 %k.next, %n
  br i1 %again, label %loop, label %done

done:
  ret void
}
"""

DYN_ADV = """define spir_kernel void @walk(ptr addrspace(1) %x, ptr addrspace(1) %out, i32 %j, i32 %n) {
entry:
  %s = getelementptr inbounds i8, ptr addrspace(1) %x, i32 1
  br label %loop

loop:
  %p = phi ptr addrspace(1) [ %adv, %loop ], [ %s, %entry ]
  %v = load i8, ptr addrspace(1) %p, align 1
  store i8 %v, ptr addrspace(1) %out, align 1
  %mid = getelementptr inbounds i8, ptr addrspace(1) %p, i32 5
  %adv = getelementptr inbounds i8, ptr addrspace(1) %mid, i32 %j
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]
  %k.next = add i32 %k, 1
  %again = icmp ult i32 %k.next, %n
  br i1 %again, label %loop, label %done

done:
  ret void
}
"""


def rewrite(text, bits=64):
    count = [0]
    return pass_.rewrite_function(text, count, bits), count[0]


class AdvanceChain(unittest.TestCase):
    def test_a_constant_chain_counts_every_byte_it_walks(self):
        # %adv = %p + 5 + 2, so the stride is 7 bytes — the pass used to
        # remember only the last GEP's 5 and under-advance by 2 every lap
        out, count = rewrite(CHAIN)
        self.assertEqual(count, 1)
        self.assertNotIn("phi ptr", out)
        self.assertRegex(out, r"add i64 %m2v\.[\w.]+\.idx, 7\n")

    def test_a_dynamic_index_in_the_chain_leaves_the_phi_alone(self):
        # %adv = %p + 5 + %j is not a constant stride: the phi must be left
        # untouched, not rewritten as if the step were the literal 5
        out, count = rewrite(DYN_ADV)
        self.assertEqual(count, 0)
        self.assertEqual(out, DYN_ADV)


if __name__ == "__main__":
    unittest.main()
