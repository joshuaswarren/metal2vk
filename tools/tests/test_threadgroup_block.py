#!/usr/bin/env python3
"""cases/threadgroup_block.metal: a threadgroup array declared inside a block, its size written with a template argument in
parentheses (`part[(NSG - 1) * 32]`), which is an array of no elements for the instance that never uses it. OpenCL takes a
threadgroup variable only at the top of a kernel and no empty array, so the driver moves the declaration up and gives the
empty array one element. Checked four ways:

  Hoist      the driver's source pass on text written here: which declarations it reads, where they go, and which
             array bounds it takes for zero. No compiler.
  FrontEnd   both instances of the case through the driver to LLVM IR: the array each one gets. With either part of
             the pass switched off, the instance that needs it fails with clang's error. Needs CLANG and OPT.
  Shim       the driver's text for the four-simdgroup instance compiled for this machine and run with one thread per
             GPU thread: 128 threads share the array and meet at the barrier. Every word must equal the sum of its
             four inputs. Needs CLANG and a C++ compiler.
  FrontDoor  tools/m2v-compile on both instances, and spirv-val on the modules. Needs CLANG, OPT, CLSPV and SPIRV_VAL.

None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import json
import os
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "threadgroup_block.metal"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "sweep"))
import m2v_sweep
import test_coopmat_epilogue as harness

BODY = """
  float sum = x[i];
  if (n > 1u) {
    threadgroup float part[(4 - 1) * 8 * 32];
    part[i] = sum;
  }
"""


def decls(text):
    return [d for _s, _e, ds in m2v_sweep.tg_decls(text) for d in ds]


class Hoist(unittest.TestCase):
    def test_a_bound_in_parentheses_is_part_of_the_declaration(self):
        self.assertEqual(decls(BODY), [("float", "part", "[(4 - 1) * 8 * 32]")])
        self.assertEqual(decls("threadgroup uint a[(N)], b[f(2, 3)][4];"), [("uint", "a", "[(N)]"), ("uint", "b", "[f(2, 3)][4]")])
        self.assertEqual(decls("threadgroup atomic_uint cnt[256];\nthreadgroup float one;"), [("atomic_uint", "cnt", "[256]"), ("float", "one", "")])

    def test_a_parameter_is_not_a_declaration(self):
        for text in ("void f(threadgroup float* p, int n) { g(p); }",
                     "void f(threadgroup float p[(2)], int n);",
                     "void f(int n, threadgroup float (&p)[4]) { g(p); }",
                     "threadgroup_barrier(mem_flags::mem_threadgroup);"):
            with self.subTest(text):
                self.assertEqual(decls(text), [])

    def test_a_declaration_with_an_initializer_is_not_read(self):
        # Metal takes `threadgroup uint is_last = 0u;`. What the initializer does there is not settled here, so the line stays as it is
        # and clang refuses it: "'__local' variable cannot have an initializer".
        self.assertEqual(decls("threadgroup uint is_last = 0u;"), [])
        self.assertEqual(decls("threadgroup uint a[(N == 1) ? 1 : 2];"), [])

    def test_the_declaration_moves_to_the_top_of_the_kernel(self):
        out = m2v_sweep.hoist_threadgroups_inplace(BODY, ["x", "i", "n"])
        self.assertEqual(out, "threadgroup float part[(4 - 1) * 8 * 32];\n" + BODY.replace("threadgroup float part[(4 - 1) * 8 * 32];", ""))

    def test_an_array_of_no_elements_gets_one(self):
        out = m2v_sweep.hoist_threadgroups_inplace(BODY.replace("(4 - 1)", "(1 - 1)"), [])
        self.assertTrue(out.startswith("threadgroup float part[1];\n"), out)
        self.assertNotIn("(1 - 1)", out)

    def test_two_blocks_with_one_name_keep_two_arrays(self):
        both = BODY + BODY.replace("8 * 32", "16 * 32")
        out = m2v_sweep.hoist_threadgroups_inplace(both, [])
        self.assertTrue(out.startswith("threadgroup float part[(4 - 1) * 8 * 32];\nthreadgroup float part__1[(4 - 1) * 16 * 32];\n"), out)
        self.assertEqual(out.count("auto& part = part__1;"), 1)

    def test_a_declaration_at_the_top_stays_where_it_is(self):
        top = "\n  threadgroup float part[(4 - 1) * 8];\n  part[i] = 1.0f;\n"
        self.assertEqual(m2v_sweep.hoist_threadgroups_inplace(top, []), top)

    def test_the_value_of_a_bound(self):
        for text, value in (("0", 0), ("7", 7), ("(1 - 1) * 8 * 32", 0), ("(2 - 1) * 8 * 32", 256), ("2 * (3 + 4) - 14", 0), ("-(2) + 2", 0),
                            ("+3", 3), ("4u * 2U", 8), (" ( 1 ) ", 1), ("1 - 2 - 3", -4), ("2 - 3 * 4", -10), ("((2))", 2)):
            with self.subTest(text):
                self.assertEqual(m2v_sweep.literal_product(text), value)

    def test_text_that_is_not_such_a_bound_has_no_value(self):
        for text in ("", " ", "N", "2 * N", "N - N", "4 / 2", "1 << 3", "8 % 4", "()", "(1", "1)", "1 2", "1 +", "* 2", "2 ** 3", "08", "0x10", "1.5",
                     "1e2", "1ul", "sizeof(int)", "f(0)", "1 ? 0 : 2", "0, 1"):
            with self.subTest(text):
                self.assertIsNone(m2v_sweep.literal_product(text))

    def test_only_a_bound_of_zero_changes(self):
        for dims, want in (("[(1 - 1) * 8 * 32]", "[1]"), ("[0]", "[1]"), ("[4][0u]", "[4][1]"), ("[2 - 2][3]", "[1][3]"),
                           ("[(2 - 1) * 8 * 32]", "[(2 - 1) * 8 * 32]"), ("[N]", "[N]"), ("[(1 - 1) * N]", "[(1 - 1) * N]"), ("[1 - 2]", "[1 - 2]"),
                           ("", "")):
            with self.subTest(dims):
                self.assertEqual(m2v_sweep.no_empty_arrays(dims), want)


# The driver's own entry point in a process of its own (it reads the tools from the environment when it is imported). The fourth argument
# switches one part of the pass off: the bound in parentheses, or the empty array.
PROBE = r"""
import json, pathlib, re, sys
sys.path.insert(0, sys.argv[1])
import m2v_sweep
if sys.argv[5] == "no-parentheses":
    m2v_sweep.TG_DECL = re.compile(r"\bthreadgroup\b([^;{}()=]*?);")
if sys.argv[5] == "empty-arrays":
    m2v_sweep.no_empty_arrays = lambda dims: dims
row, paths = m2v_sweep.compile_entry(pathlib.Path(sys.argv[2]), sys.argv[4], outdir=pathlib.Path(sys.argv[3]), setname="cases",
                                     use_spv=sys.argv[6] == "spv")
cl, ll = paths.get("cl"), paths.get("ll")
print(json.dumps({"row": {k: row.get(k) for k in ("parse", "ir", "spv", "val", "error")}, "cl": pathlib.Path(cl).read_text() if cl else "",
                  "ll": pathlib.Path(ll).read_text() if ll and pathlib.Path(ll).exists() else ""}))
"""


def probe(env, out, name, switch="whole", stages="ir"):
    r = subprocess.run([sys.executable, "-c", PROBE, str(ROOT / "sweep"), str(CASE), str(out), name, switch, stages],
                       env=env, capture_output=True, text=True, timeout=600, check=False)
    if r.returncode:
        raise AssertionError(r.stdout[-2000:] + r.stderr[-2000:])
    return json.loads(r.stdout.splitlines()[-1])


class FrontEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools = {env: harness.tool(env, name) for env, name in (("CLANG", "clang"), ("OPT", "opt"))}
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.env = dict(os.environ, **tools)
        cls.got = {name: probe(cls.env, pathlib.Path(cls.dir.name) / name, name) for name in ("tg_block_sum_s1", "tg_block_sum_s4")}
        if any(g["row"]["parse"] != "ok" and "metal_stdlib" in g["row"]["error"] for g in cls.got.values()) and not os.environ.get("M2V_REQUIRE_E2E"):
            raise unittest.SkipTest(f"{tools['CLANG']} cannot parse the shim")

    def arrays(self, name):
        """The threadgroup arrays of one instance's module, as (name, elements)."""
        return re.findall(r"^@\w*?(part\w*) = internal addrspace\(3\) global \[(\d+) x float\]", self.got[name]["ll"], re.M)

    def test_both_instances_compile(self):
        for name, got in self.got.items():
            with self.subTest(name):
                self.assertEqual((got["row"]["parse"], got["row"]["ir"], got["row"]["error"]), ("ok", "ok", ""))

    def test_each_instance_has_its_array(self):
        self.assertEqual(self.arrays("tg_block_sum_s4"), [("part", "96")])
        # the one element that stands for the empty array; nothing in the module reads or writes it
        self.assertEqual(self.arrays("tg_block_sum_s1"), [("part", "1")])
        self.assertNotRegex(self.got["tg_block_sum_s1"]["ll"], r"(?:load|store|getelementptr)[^\n]*@\w*part\b")
        self.assertRegex(self.got["tg_block_sum_s4"]["ll"], r"getelementptr[^\n]*@\w*part\b")

    def test_the_declaration_stands_at_the_top_of_the_kernel(self):
        for name, bound in (("tg_block_sum_s1", "1"), ("tg_block_sum_s4", "(4 - 1) * 32")):
            with self.subTest(name):
                kernel = self.got[name]["cl"].split("__kernel void " + name)[1]
                self.assertEqual(kernel.count("threadgroup float part"), 1)
                self.assertLess(kernel.index(f"threadgroup float part[{bound}];"), kernel.index("float sum ="))

    def test_without_the_bound_in_parentheses_the_declaration_stays_in_its_block(self):
        got = probe(self.env, pathlib.Path(self.dir.name) / "np", "tg_block_sum_s4", "no-parentheses")
        self.assertEqual(got["row"]["parse"], "FAIL")
        self.assertIn("variables in the local address space can only be declared in the outermost scope", got["row"]["error"])   # the row cuts it there

    def test_without_the_one_element_the_empty_array_is_refused(self):
        got = probe(self.env, pathlib.Path(self.dir.name) / "ea", "tg_block_sum_s1", "empty-arrays")
        self.assertEqual(got["row"]["parse"], "FAIL")
        self.assertIn("zero-length arrays are not permitted in OpenCL", got["row"]["error"])
        # the instance with elements does not need that part
        self.assertEqual(probe(self.env, pathlib.Path(self.dir.name) / "ea4", "tg_block_sum_s4", "empty-arrays")["row"]["ir"], "ok")


# The OpenCL functions the kernel calls, defined in its translation unit so that they carry the names its calls carry. Each hands over
# to the driver.
BUILTINS = r"""
extern "C" {
void m2v_test_barrier();
uint m2v_test_id(int which);
}
void barrier(cl_mem_fence_flags) { m2v_test_barrier(); }
size_t get_group_id(uint) { return m2v_test_id(0); }
uint get_sub_group_id() { return m2v_test_id(1); }
uint get_sub_group_local_id() { return m2v_test_id(2); }
"""

# One threadgroup at a time, one thread per GPU thread. A barrier is a meeting: a thread waits there until every thread of the threadgroup
# has arrived. A thread that returns while others wait has left a meeting that can never fill, which the driver counts as broken.
DRIVER = r"""
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
typedef unsigned uint;
extern "C" void tg_block_sum_s4(const float* x, float* out);
static std::mutex m;
static std::condition_variable cv;
static uint running, waiting, meetings, broken, group;
static thread_local uint me;
extern "C" uint m2v_test_id(int which) { return which == 0 ? group : which == 1 ? me / 32u : me % 32u; }
extern "C" void m2v_test_barrier() {
  std::unique_lock<std::mutex> lock(m);
  const uint mine = meetings;
  if (++waiting == running) { waiting = 0; meetings++; cv.notify_all(); }
  else cv.wait(lock, [&] { return meetings != mine; });
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const uint groups = std::atoi(argv[1]), threads = 4 * 32;
  std::vector<float> x(groups * threads), out(groups * 32, -1.0f);
  if (std::fread(x.data(), sizeof(float), x.size(), stdin) != x.size()) return 3;
  for (group = 0; group < groups; group++) {
    running = threads;
    std::vector<std::thread> pool;
    // the last simdgroup starts first, so that the first one would read the array before it is written if the barrier did not hold it
    for (uint t = threads; t-- > 0;)
      pool.emplace_back([&, t] {
        me = t;
        tg_block_sum_s4(x.data(), out.data());
        std::lock_guard<std::mutex> lock(m);
        running--;
        if (running && waiting == running) { broken++; waiting = 0; meetings++; cv.notify_all(); }
      });
    for (auto& th : pool) th.join();
  }
  std::fwrite(out.data(), sizeof(float), out.size(), stdout);
  const uint tail[2] = {meetings, broken};
  std::fwrite(tail, sizeof(uint), 2, stdout);
  return 0;
}
"""

HOST_FLAGS = ["--target=x86_64-unknown-linux-gnu", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header",
              "-cl-ext=-__opencl_c_generic_address_space", "-O1", "-fPIC", "-w", f"-I{ROOT / 'include'}"]


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        td = pathlib.Path(cls.dir.name)
        tools = {env: harness.tool(env, name) for env, name in (("CLANG", "clang"), ("OPT", "opt"))}
        cxx = harness.tool("CXX", "c++")
        got = probe(dict(os.environ, **tools), td / "probe", "tg_block_sum_s4")
        if got["row"]["parse"] != "ok":
            if os.environ.get("M2V_REQUIRE_E2E"):
                raise AssertionError(got["row"]["error"])
            raise unittest.SkipTest(f"{tools['CLANG']} does not compile the case: {got['row']['error']}")
        # the driver's text, the kernel as the pass left it, for this machine
        (td / "k.cl").write_text(got["cl"] + BUILTINS)
        r = subprocess.run([tools["CLANG"], *HOST_FLAGS, "-c", str(td / "k.cl"), "-o", str(td / "k.o")], capture_output=True, text=True, timeout=300, check=False)
        if r.returncode:
            raise AssertionError(f"the kernel does not compile for this machine:\n{r.stderr[-3000:]}")
        (td / "driver.cpp").write_text(DRIVER)
        r = subprocess.run([cxx, "-O1", "-w", "-pthread", str(td / "driver.cpp"), str(td / "k.o"), "-o", str(td / "run")],
                           capture_output=True, text=True, timeout=300, check=False)
        if r.returncode:
            raise AssertionError(f"the driver does not link:\n{r.stderr[-3000:]}")
        cls.exe = td / "run"

    def test_every_word_is_the_sum_of_its_four_simdgroups(self):
        for groups, seed in ((1, 1), (3, 2), (8, 3)):
            with self.subTest(groups=groups):
                r = random.Random(seed)
                x = [float(r.randint(-1000, 1000)) for _ in range(groups * 128)]
                run = subprocess.run([str(self.exe), str(groups)], input=struct.pack(f"<{len(x)}f", *x), capture_output=True, timeout=120, check=False)
                self.assertEqual(run.returncode, 0, run.stderr)
                out = struct.unpack(f"<{groups * 32}f", run.stdout[:groups * 128])
                want = tuple(sum(x[(g * 4 + s) * 32 + lane] for s in range(4)) for g in range(groups) for lane in range(32))
                self.assertEqual(out, want)
                # a word is not the first simdgroup's value alone: the other three reached it through the array
                self.assertTrue(all(o != x[(i // 32 * 4) * 32 + i % 32] for i, o in enumerate(out) if want[i] != x[(i // 32 * 4) * 32 + i % 32]))
                self.assertGreater(sum(want[i] != x[(i // 32 * 4) * 32 + i % 32] for i in range(len(want))), groups * 24)
                # one meeting a threadgroup, with every thread there
                self.assertEqual(struct.unpack("<2I", run.stdout[groups * 128:]), (groups, 0))


class FrontDoor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools = {env: harness.tool(env, name) for env, name in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"),
                                                                 ("SPIRV_VAL", "spirv-val"))}
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.tools = tools
        cls.env = dict(os.environ, **tools, PATH=os.pathsep.join([str(pathlib.Path(tools["SPIRV_VAL"]).parent), os.environ["PATH"]]))

    def test_m2v_compile_gives_modules_spirv_val_accepts(self):
        for name in ("tg_block_sum_s1", "tg_block_sum_s4"):
            with self.subTest(name):
                td = pathlib.Path(self.dir.name) / name
                r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--name", name, "--out", str(td),
                                    "--cache", str(td / "cache")], env=self.env, capture_output=True, text=True, timeout=600, check=False)
                self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
                r = subprocess.run([self.tools["SPIRV_VAL"], "--target-env", "vulkan1.3", str(td / f"{name}.spv")], capture_output=True, text=True, check=False)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_driver_gives_both_instances_valid_modules(self):
        for name in ("tg_block_sum_s1", "tg_block_sum_s4"):
            with self.subTest(name):
                got = probe(self.env, pathlib.Path(self.dir.name) / ("probe-" + name), name, stages="spv")
                self.assertEqual(got["row"], {"parse": "ok", "ir": "ok", "spv": "ok", "val": "ok", "error": ""})


if __name__ == "__main__":
    unittest.main()
