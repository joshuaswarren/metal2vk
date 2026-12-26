#!/usr/bin/env python3
"""cases/coherent_device.metal: threadgroups hand their results to the one that arrives last, through a coherent(device)
buffer and device-scope fences. Checked four ways:

  Pass       sweep/spv_coherent.py on small modules built here word by word: which variable gets the decoration, and
             which modules are refused. No compiler.
  Parameter  the sweep's reading of `coherent(device)` on an entry parameter. No compiler.
  Shim       the kernel compiled for this machine and run with one thread per GPU thread, one threadgroup after
             another. threadgroup_barrier is a meeting of the whole threadgroup; a fence is not. Every word the kernel
             writes must equal the reference: the test values add up exactly in any order.
             NegativeControl makes the fence wait like a barrier, which is what a lowering to barrier() does. Thread 0
             then waits alone at its fence, and the run has to report that.
  FrontDoor  tools/m2v-compile on the .metal source gives a spirv-val clean module in which both views of the shared
             buffer are Coherent and each fence is an OpMemoryBarrier with Device scope. Needs CLANG, OPT and CLSPV.

None of this is a GPU run. A missing tool skips its layer, or fails it when M2V_REQUIRE_E2E is set.
"""
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASE = ROOT / "cases" / "coherent_device.metal"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "sweep"))
import spv_coherent
import test_coopmat_epilogue as harness

# ---- Pass: modules built word by word ----

OP = dict(ext_inst_import=11, ext_inst=12, memory_model=14, entry_point=15, constant=43, variable=59, decorate=71)
COHERENT, BINDING, DESCRIPTOR_SET, NON_WRITABLE = 23, 33, 34, 24
STORAGE_BUFFER, UNIFORM = 12, 2
REFLECTION, UINT, PTR, KERNEL = 1, 2, 3, 4      # ids: the reflection set, a type, a pointer type, the Kernel instruction
ENTRY, OTHER_ENTRY, OTHER_KERNEL = 5, 6, 7
GL_COMPUTE = 5


def inst(opcode, *operands):
    return [((1 + len(operands)) << 16) | opcode, *operands]


def text(s):
    raw = s.encode() + b"\0"
    raw += b"\0" * (-len(raw) % 4)
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def module(buffers, others=(), memory_model=1, storage=STORAGE_BUFFER, reflection="NonSemantic.ClspvReflection.5",
           *, other_buffers=None):
    """A module with one storage buffer variable per (ordinal, descriptor set, binding) of `buffers` and one argument of
    another kind (a POD in push constants) per ordinal of `others`. -> (bytes, {ordinal: variable id})."""
    next_id = [10]

    def new():
        next_id[0] += 1
        return next_id[0]

    consts, const_words = {}, []

    def const(v):
        if v not in consts:
            consts[v] = new()
            const_words.extend(inst(OP["constant"], UINT, consts[v], v))
        return consts[v]

    variables = {}
    decorations, var_words, refl = [], [], []
    for kernel, entries in ((KERNEL, buffers), (OTHER_KERNEL, other_buffers or ())):
        for ordinal, dset, binding in entries:
            v = new()
            if kernel == KERNEL:
                variables[ordinal] = v
            decorations += inst(OP["decorate"], v, DESCRIPTOR_SET, dset) + inst(OP["decorate"], v, BINDING, binding)
            var_words += inst(OP["variable"], PTR, v, storage)
            refl += inst(OP["ext_inst"], UINT, new(), REFLECTION, 3, kernel, const(ordinal), const(dset), const(binding))
    for ordinal in others:
        refl += inst(OP["ext_inst"], UINT, new(), REFLECTION, 7, KERNEL, const(ordinal), const(0), const(4))
    decorations += inst(OP["decorate"], PTR, NON_WRITABLE)       # an annotation after the buffers' own
    words = [spv_coherent.MAGIC, 0x00010500, 0, 0, 0]
    words += inst(OP["ext_inst_import"], REFLECTION, *text(reflection)) + inst(OP["memory_model"], 0, memory_model)
    words += inst(OP["entry_point"], GL_COMPUTE, ENTRY, *text("main"))
    if other_buffers is not None:
        words += inst(OP["entry_point"], GL_COMPUTE, OTHER_ENTRY, *text("other"))
    words += decorations + const_words + var_words + refl
    words[3] = next_id[0] + 1
    # SPIR-V words are u32; negative sentinels (-1 = 0xFFFFFFFF) encode as-is.
    return struct.pack(f"<{len(words)}I", *(w & 0xFFFFFFFF for w in words)), variables


def coherent_ids(data):
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    return [ops[0] for _, opcode, ops in spv_coherent.instructions(words) if opcode == OP["decorate"] and ops[1] == COHERENT]


class Pass(unittest.TestCase):
    def test_the_buffer_of_the_named_argument_is_decorated(self):
        data, var = module([(0, 0, 0), (1, 0, 1), (2, 0, 2)])
        out, added, absent = spv_coherent.decorate(data, [1])
        self.assertEqual((coherent_ids(out), added, absent), ([var[1]], [var[1]], []))
        self.assertEqual(len(out), len(data) + 12)

    def test_set_and_binding_decide_not_the_order_of_the_variables(self):
        # ordinal 0 sits at binding 2 of set 1, ordinal 2 at binding 0 of set 0, and binding 2 exists in both sets
        data, var = module([(0, 1, 2), (1, 0, 2), (2, 0, 0)])
        self.assertEqual(coherent_ids(spv_coherent.decorate(data, [0])[0]), [var[0]])
        self.assertEqual(coherent_ids(spv_coherent.decorate(data, [1])[0]), [var[1]])
        self.assertEqual(coherent_ids(spv_coherent.decorate(data, [2, 0])[0]), [var[0], var[2]])

    def test_the_decoration_joins_the_annotations(self):
        data, var = module([(0, 0, 0)])
        out, _, _ = spv_coherent.decorate(data, [0])
        words = list(struct.unpack(f"<{len(out) // 4}I", out))
        ops = [(opcode, o) for _, opcode, o in spv_coherent.instructions(words)]
        at = ops.index((OP["decorate"], [var[0], COHERENT]))
        self.assertEqual(ops[at - 1], (OP["decorate"], [PTR, NON_WRITABLE]))    # after the module's last annotation
        self.assertEqual(ops[at + 1][0], OP["constant"])                        # and before the first type or constant

    def test_bad_framing_of_an_unrelated_instruction_is_refused(self):
        data, _ = module([(0, 0, 0)])
        for count in (0, 2):
            with self.subTest(count=count):
                bad = data + struct.pack("<I", (count << 16) | 253)  # OpReturn
                with self.assertRaisesRegex(spv_coherent.NotCoherent,
                                            f"malformed instruction at word {len(data) // 4}"):
                    spv_coherent.decorate(bad, [0])

    def test_twice_is_once(self):
        data, _ = module([(0, 0, 0), (1, 0, 1)])
        once, added, _ = spv_coherent.decorate(data, [0, 1])
        again, added_again, _ = spv_coherent.decorate(once, [1, 0, 1])
        self.assertEqual((len(added), added_again, again), (2, [], once))

    def test_nothing_asked_nothing_changed(self):
        data, _ = module([(0, 0, 0)])
        self.assertEqual(spv_coherent.decorate(data, []), (data, [], []))

    def test_other_entry_points_do_not_supply_argument_ordinals(self):
        for other_buffers in ([(0, 0, 7)], []):
            with self.subTest(other_buffers=other_buffers):
                data, _ = module([(0, 0, 0)], other_buffers=other_buffers)
                # The first case aliases ordinal zero to another binding.
                # The second can still steal an unused ordinal from a sibling.
                with self.assertRaisesRegex(spv_coherent.NotCoherent, "multiple entry points"):
                    spv_coherent.decorate(data, [0], count=1)
                self.assertEqual(spv_coherent.decorate(data, []), (data, [], []))

    def test_cli_refusal_leaves_a_multi_entry_module_untouched(self):
        data, _ = module([(0, 0, 0)], other_buffers=[(0, 0, 7)])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "two-entries.spv"
            path.write_bytes(data)
            result = subprocess.run(
                [sys.executable, str(ROOT / "sweep" / "spv_coherent.py"), str(path), "0"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("multiple entry points", result.stderr)
            self.assertEqual(path.read_bytes(), data)

    def test_a_negative_module_ordinal_is_refused(self):
        # a corrupted reflection constant must not wrap a negative argument into a real one
        data, _ = module([(0, 0, 0), (-1, 0, 1)])
        with self.assertRaisesRegex(spv_coherent.NotCoherent, r"places argument -1"):
            spv_coherent.decorate(data, [0])

    def test_a_negative_asked_ordinal_is_refused_on_the_command(self):
        data, _ = module([(0, 0, 0)])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "one.spv"
            path.write_bytes(data)
            for argv in (["-1"], ["0", "-1"], ["not-a-number"]):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "sweep" / "spv_coherent.py"), str(path), *argv],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 1)
                negative = any(a.lstrip().startswith("-") and a[1:].lstrip("-").isdigit() for a in argv)
                self.assertIn("never negative" if negative else "whole number", result.stderr)
            self.assertEqual(path.read_bytes(), data)

    def test_an_argument_that_is_not_a_storage_buffer_is_refused(self):
        data, _ = module([(0, 0, 0)], others=[1])
        with self.assertRaisesRegex(spv_coherent.NotCoherent, "argument 1 is not a storage buffer variable"):
            spv_coherent.decorate(data, [1])

    def test_a_module_whose_buffers_are_addresses_is_refused(self):
        # physical storage buffers: every argument is a value in the push constants
        data, _ = module([], others=[0, 1, 2])
        with self.assertRaisesRegex(spv_coherent.NotCoherent, "argument 1 is not a storage buffer variable"):
            spv_coherent.decorate(data, [1], 3)

    def test_an_argument_the_kernel_never_uses_is_returned_not_refused(self):
        # clspv drops it and keeps the numbers of the others: ordinals 0, 2 and 3 of a kernel with 5 arguments
        data, var = module([(0, 0, 0), (2, 0, 1)], others=[3])
        out, added, absent = spv_coherent.decorate(data, [2, 4, 1], 5)
        self.assertEqual((coherent_ids(out), added, absent), ([var[2]], [var[2]], [1, 4]))

    def test_the_vulkan_memory_model_is_refused(self):
        data, _ = module([(0, 0, 0)], memory_model=3)
        with self.assertRaisesRegex(spv_coherent.NotCoherent, "Vulkan memory model"):
            spv_coherent.decorate(data, [0])

    def test_arguments_that_are_not_the_kernels_are_refused(self):
        # the caller's kernel has 3 arguments; a module that places a fourth numbers something else
        for buffers, others in (([(0, 0, 0), (1, 0, 1), (2, 0, 2)], [3]), ([(0, 0, 0), (1, 0, 1), (3, 0, 2)], [])):
            data, _ = module(buffers, others)
            with self.assertRaisesRegex(spv_coherent.NotCoherent, "places argument 3, the kernel has 3"):
                spv_coherent.decorate(data, [1], 3)
        for buffers, others in (([(0, 0, 0), (1, 0, 1)], [2]), ([(0, 0, 0), (1, 0, 1)], [])):
            data, var = module(buffers, others)
            self.assertEqual(coherent_ids(spv_coherent.decorate(data, [1], 3)[0]), [var[1]])

    def test_a_variable_of_another_storage_class_is_not_the_buffer(self):
        data, _ = module([(0, 0, 0)], storage=UNIFORM)
        with self.assertRaisesRegex(spv_coherent.NotCoherent, "no storage buffer variable at the set and binding of argument 0"):
            spv_coherent.decorate(data, [0])

    def test_another_instruction_set_is_not_the_reflection(self):
        data, _ = module([(0, 0, 0)], reflection="GLSL.std.450")
        with self.assertRaisesRegex(spv_coherent.NotCoherent, "no clspv reflection"):
            spv_coherent.decorate(data, [0])

    def test_what_is_not_a_module_is_refused(self):
        data, _ = module([(0, 0, 0)])
        for bad in (b"", data[:18], b"\0" * 20, data[:-4] + struct.pack("<I", (9 << 16) | 71)):
            with self.assertRaises(spv_coherent.NotCoherent):
                spv_coherent.decorate(bad, [0])


# ---- Parameter: what the sweep reads from an entry parameter ----

class Parameter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import m2v_sweep
        cls.classify = staticmethod(lambda raw: m2v_sweep.classify(raw, [0], [0], [0], [0]))

    def test_the_qualifier_becomes_a_tag_and_leaves_the_declaration(self):
        for raw in ("coherent(device) device float* sums [[buffer(1)]]", "const coherent(device) device float* sums [[buffer(1)]]",
                    "device float coherent( device ) * sums"):
            p = self.classify(raw)
            self.assertEqual((p.kind, p.name, p.tags.get("coherent")), ("buffer", "sums", ["device"]), raw)
            self.assertNotIn("coherent", p.kernel_decl, raw)
            self.assertIn("device float", p.kernel_decl, raw)

    def test_a_reference_keeps_it_too(self):
        p = self.classify("coherent(device) device State& s [[buffer(0)]]")
        self.assertEqual((p.kind, p.tags.get("coherent"), p.kernel_decl), ("ref", ["device"], "device State* s_m2v_p"))

    def test_group_coherence_is_read_as_what_it_is(self):
        self.assertEqual(self.classify("coherent(group) device float* sums").tags.get("coherent"), ["group"])

    def test_a_qualifier_written_twice_leaves_the_declaration_whole(self):
        p = self.classify("coherent(device) const coherent(device) device float* sums")
        self.assertEqual((p.name, p.tags.get("coherent")), ("sums", ["device"]))
        self.assertNotIn("coherent", p.kernel_decl)

    def test_no_qualifier_no_tag(self):
        p = self.classify("device float* coherent_sums [[buffer(1)]]")
        self.assertEqual((p.name, "coherent" in p.tags), ("coherent_sums", False))


# ---- Shim: the kernel on the CPU ----

# The OpenCL functions the shim calls, defined in the kernel's translation unit so that they carry the names the
# kernel's calls carry. Each hands over to the driver. A fence tells the driver which memory it names, whether it is
# sequentially consistent, and its scope: 3 the device, 2 the threadgroup, 1 the simdgroup.
BUILTINS = r"""
extern "C" {
uint m2v_test_fetch_add(volatile atomic_uint* p, uint v);
void m2v_test_store(volatile atomic_uint* p, uint v);
void m2v_test_barrier(int local_memory);
void m2v_test_fence(int device_memory, int threadgroup_memory, int seq_cst, int scope);
}
uint atomic_fetch_add_explicit(volatile atomic_uint* p, uint v, memory_order) { return m2v_test_fetch_add(p, v); }
void atomic_store_explicit(volatile atomic_uint* p, uint v, memory_order) { m2v_test_store(p, v); }
void barrier(cl_mem_fence_flags f) { m2v_test_barrier(f == CLK_LOCAL_MEM_FENCE); }
void atomic_work_item_fence(cl_mem_fence_flags f, memory_order o, memory_scope s) {
  m2v_test_fence((f & CLK_GLOBAL_MEM_FENCE) != 0, (f & CLK_LOCAL_MEM_FENCE) != 0, o == memory_order_seq_cst,
                 s == memory_scope_device ? 3 : s == memory_scope_work_group ? 2 : s == memory_scope_sub_group ? 1 : 0);
}
"""

DRIVER = r"""
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
typedef unsigned uint;
struct HandoffArgs { uint groups, width; };
extern "C" void coherent_handoff(const float* x, uint tg, float* sums, float* total, uint* arrived, const HandoffArgs* a,
                                 const float* seen, uint tid, uint threads);
extern "C" void fence_scopes(uint* out, uint tid);

// One threadgroup runs at a time, one thread per GPU thread. A barrier is a meeting: a thread waits there until every
// thread of the threadgroup that is still running has arrived. A fence is no meeting, unless the test asks for the
// negative control. A meeting is broken when its threads stand at different operations, or when a thread returns while
// the others wait: on a GPU that is a control barrier part of the threadgroup never reaches.
enum Op { BARRIER, FENCE };
static std::mutex m;
static std::condition_variable cv;
static uint running, waiting, meetings, broken;
static std::vector<uint> fences;     // one word per fence: device memory, threadgroup memory, seq_cst, scope, a nibble each
static bool fence_waits;
static thread_local uint me;
static struct { bool here; Op op; } seat[64];

static void conclude(uint threads) {     // with m held
  int first = -1;
  for (uint t = 0; t < threads; t++) {
    if (!seat[t].here) continue;
    if (first < 0) first = (int)t;
    else if (seat[t].op != seat[first].op) broken++;
    seat[t].here = false;
  }
  waiting = 0;
  meetings++;
  cv.notify_all();
}

static uint group_threads;
static void meet(Op op) {
  std::unique_lock<std::mutex> lock(m);
  seat[me] = {true, op};
  const uint mine = meetings;
  if (++waiting == running) conclude(group_threads);
  else cv.wait(lock, [&] { return meetings != mine; });
}

extern "C" {
uint m2v_test_fetch_add(uint* p, uint v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
void m2v_test_store(uint* p, uint v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
void m2v_test_barrier(int) { meet(BARRIER); }
void m2v_test_fence(int device_memory, int threadgroup_memory, int seq_cst, int scope) {
  {
    std::lock_guard<std::mutex> lock(m);
    fences.push_back((uint)device_memory << 12 | (uint)threadgroup_memory << 8 | (uint)seq_cst << 4 | (uint)scope);
  }
  if (fence_waits) meet(FENCE);
}
}

int main(int argc, char** argv) {
  if (argc == 2) {   // fence_scopes, one thread: the word it leaves and its fences in order
    uint out[1] = {0};
    running = 1;
    fence_scopes(out, 0);
    std::fwrite(out, sizeof(uint), 1, stdout);
    std::fwrite(fences.data(), sizeof(uint), fences.size(), stdout);
    return 0;
  }
  if (argc < 5) return 2;
  const uint groups = std::atoi(argv[1]), threads = std::atoi(argv[2]), width = std::atoi(argv[3]);
  fence_waits = std::atoi(argv[4]) != 0;
  std::vector<float> x(groups * width), sums(groups, -1.0f);
  if (std::fread(x.data(), sizeof(float), x.size(), stdin) != x.size()) return 2;
  float total[1] = {-1.0f};
  uint arrived = 0;
  const HandoffArgs a = {groups, width};
  group_threads = threads;
  for (uint g = 0; g < groups; g++) {
    running = threads;
    std::vector<std::thread> pool;
    for (uint t = 0; t < threads; t++)
      pool.emplace_back([&, t] {
        me = t;
        coherent_handoff(x.data(), g, sums.data(), total, &arrived, &a, sums.data(), t, threads);
        std::lock_guard<std::mutex> lock(m);
        running--;
        if (running && waiting == running) {   // the rest wait at a barrier this thread never reached
          broken++;
          conclude(threads);
        }
      });
    for (auto& th : pool) th.join();
  }
  std::fwrite(total, sizeof(float), 1, stdout);
  std::fwrite(sums.data(), sizeof(float), sums.size(), stdout);
  uint as_asked = 0;   // device memory only, sequentially consistent, device scope
  for (uint f : fences) as_asked += f == 0x1013;
  const uint tail[4] = {arrived, (uint)fences.size(), as_asked, broken};
  std::fwrite(tail, sizeof(uint), 4, stdout);
  return 0;
}
"""

SHAPES = [(1, 1, 1), (1, 8, 5), (3, 4, 16), (8, 8, 64), (5, 2, 7), (4, 8, 3), (7, 1, 9)]   # threadgroups, threads, row width


def rows_for(groups, width, seed):
    """Row values that are multiples of 1/8 below 1024: a row's sum and the sum of the rows are exact in fp32 in any order."""
    rng = random.Random(seed)
    return [[rng.randrange(-8191, 8192) / 8 for _ in range(width)] for _ in range(groups)]


def bits(values):
    return list(struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values)))


class Shim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.exe = harness.build_shim(pathlib.Path(cls.dir.name), CASE.read_text() + BUILTINS, DRIVER)["emulated"]

    def run_case(self, groups, threads, width, seed, fence_waits=False):
        rows = rows_for(groups, width, seed)
        blob = struct.pack(f"<{groups * width}f", *[v for row in rows for v in row])
        r = subprocess.run([str(self.exe), str(groups), str(threads), str(width), "1" if fence_waits else "0"],
                           input=blob, capture_output=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-500:])
        words = list(struct.unpack(f"<{1 + groups + 4}I", r.stdout))
        return rows, words[0], words[1:1 + groups], words[1 + groups:]

    def test_the_last_threadgroup_reads_every_row_sum(self):
        for n, (groups, threads, width) in enumerate(SHAPES):
            with self.subTest(groups=groups, threads=threads, width=width):
                rows, total, sums, (arrived, fences, as_asked, broken) = self.run_case(groups, threads, width, 100 + n)
                want = [sum(row) for row in rows]
                self.assertEqual(sums, bits(want))
                self.assertEqual(total, bits([sum(want)])[0])
                self.assertEqual(arrived, 0)        # the last threadgroup reset the counter
                # thread 0 of each threadgroup takes one fence, and every thread of the last threadgroup one more
                self.assertEqual((fences, as_asked), (groups + threads, groups + threads))
                self.assertEqual(broken, 0)

    def test_each_scope_is_its_own_fence(self):
        r = subprocess.run([str(self.exe), "scopes"], capture_output=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-500:])
        words = list(struct.unpack(f"<{len(r.stdout) // 4}I", r.stdout))
        self.assertEqual(words[0], 6)       # the kernel ran to its end
        # no fence for thread_scope_thread; then threadgroup memory against the simdgroup, both memories against the
        # threadgroup, and device memory against the device where the scope is left out; no fence for mem_none
        self.assertEqual([hex(w) for w in words[1:]], ["0x111", "0x1112", "0x1013"])

    def test_the_sums_are_exact(self):
        # what the bit comparison stands on: the reference sums are exact, so the order of the additions cannot show
        for n, (groups, _, width) in enumerate(SHAPES):
            rows = rows_for(groups, width, 100 + n)
            want = [sum(row) for row in rows]
            for v in want + [sum(want)]:
                self.assertEqual(v * 8, int(v * 8))
                self.assertLess(abs(v) * 8, 1 << 24)

    def test_a_fence_that_waits_like_a_barrier_breaks_the_threadgroup(self):
        # Negative control. With more than one thread, thread 0 stands at its fence while the others stand at the next
        # barrier or have returned. A lowering of the fence to barrier() does exactly that on a GPU.
        for n, (groups, threads, width) in enumerate(SHAPES):
            if threads == 1:
                continue
            with self.subTest(groups=groups, threads=threads, width=width):
                _, _, _, (_, _, _, broken) = self.run_case(groups, threads, width, 100 + n, fence_waits=True)
                self.assertGreater(broken, 0)


# ---- FrontDoor: the module ----

class FrontDoor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools = {env: harness.tool(env, name) for env, name in (("CLANG", "clang"), ("OPT", "opt"), ("CLSPV", "clspv"),
                                                                 ("SPIRV_VAL", "spirv-val"), ("SPIRV_DIS", "spirv-dis"))}
        if not all(tools.values()):
            raise unittest.SkipTest("needs CLANG, OPT, CLSPV, SPIRV_VAL and SPIRV_DIS")
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        td = cls.dir.name
        env = dict(os.environ, **tools, PATH=os.pathsep.join([str(pathlib.Path(tools["SPIRV_VAL"]).parent), os.environ["PATH"]]))
        cls.tools = tools
        texts = []
        for name in ("coherent_handoff", "fence_scopes"):
            r = subprocess.run([sys.executable, str(ROOT / "tools/m2v-compile"), "--msl", str(CASE), "--name", name, "--out", td,
                                "--cache", str(pathlib.Path(td) / "cache")], env=env, capture_output=True, text=True, timeout=600)
            if r.returncode:
                raise AssertionError(f"m2v-compile failed ({name}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            spv = pathlib.Path(td) / f"{name}.spv"
            r = subprocess.run([tools["SPIRV_VAL"], "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True)
            if r.returncode:
                raise AssertionError(f"spirv-val ({name}):\n{r.stdout}{r.stderr}")
            texts.append(subprocess.run([tools["SPIRV_DIS"], str(spv)], capture_output=True, text=True, check=True).stdout)
        cls.text, cls.scopes = texts

    def barriers(self, text):
        """(scope, semantics) of each OpMemoryBarrier, as numbers, in the order of the module."""
        import re
        value = {m.group(1): int(m.group(2)) for m in re.finditer(r"(%\w+) = OpConstant %uint (\d+)\n", text)}
        return [(value[a], value[b]) for a, b in re.findall(r"OpMemoryBarrier (%\w+) (%\w+)", text)]

    def coherent_bindings(self, text):
        import re
        binding = {m.group(1): int(m.group(2)) for m in re.finditer(r"OpDecorate (%\w+) Binding (\d+)", text)}
        return {binding[v] for v in re.findall(r"OpDecorate (%\w+) Coherent", text)}

    def test_both_views_of_the_shared_buffer_are_coherent(self):
        # sums (buffer 1) is only written and seen (buffer 5) only read, so nothing but the qualifier marks them.
        # clspv itself marks the counter (buffer 3), which the kernel reads and writes.
        self.assertEqual(self.coherent_bindings(self.text), {1, 3, 5})

    def test_without_the_pass_the_views_are_not_coherent(self):
        # what the test above stands on: clspv's own rule does not reach them
        import m2v_sweep
        with tempfile.TemporaryDirectory() as td:
            os.environ["M2V_NO_COHERENT"] = "1"
            try:
                row, paths = m2v_sweep.compile_entry(CASE, "coherent_handoff", outdir=pathlib.Path(td), setname="cases")
            finally:
                del os.environ["M2V_NO_COHERENT"]
            self.assertEqual(row["val"], "ok", row.get("error"))
            text = subprocess.run([self.tools["SPIRV_DIS"], str(paths["spv"])], capture_output=True, text=True, check=True).stdout
        self.assertEqual(self.coherent_bindings(text), {3})
        self.assertEqual(row["coherent"], {"args": ["sums", "seen"], "module": "not expressed: M2V_NO_COHERENT is set"})

    DEVICE, WORKGROUP, SUBGROUP = 1, 2, 3                          # SPIR-V scopes
    ACQUIRE_RELEASE, UNIFORM_MEMORY, WORKGROUP_MEMORY = 0x8, 0x40, 0x100

    def test_each_fence_is_a_memory_barrier_of_device_scope(self):
        # the two fences of the source
        self.assertEqual(self.barriers(self.text), [(self.DEVICE, self.ACQUIRE_RELEASE | self.UNIFORM_MEMORY)] * 2)
        # the two threadgroup_barriers, and no control barrier from a fence
        self.assertEqual(self.text.count("OpControlBarrier"), 2)

    def test_each_scope_is_its_scope_in_the_module(self):
        # thread_scope_thread and mem_none leave no instruction; between them the simdgroup, the threadgroup, and the
        # device by default
        self.assertEqual(self.barriers(self.scopes), [
            (self.SUBGROUP, self.ACQUIRE_RELEASE | self.WORKGROUP_MEMORY),
            (self.WORKGROUP, self.ACQUIRE_RELEASE | self.UNIFORM_MEMORY | self.WORKGROUP_MEMORY),
            (self.DEVICE, self.ACQUIRE_RELEASE | self.UNIFORM_MEMORY)])
        self.assertEqual(self.scopes.count("OpControlBarrier"), 0)

    def test_the_sweep_row_says_what_became_of_the_qualifier(self):
        import m2v_sweep
        with tempfile.TemporaryDirectory() as td:
            row, _ = m2v_sweep.compile_entry(CASE, "coherent_handoff", outdir=pathlib.Path(td), setname="cases")
        self.assertEqual(row["val"], "ok", row.get("error"))
        self.assertEqual(row["coherent"], {"args": ["sums", "seen"], "module": "Coherent"})

    def row_of(self, source):
        import m2v_sweep
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "k.metal"
            path.write_text("#include <metal_stdlib>\nusing namespace metal;\n" + source)
            row, _ = m2v_sweep.compile_entry(path, outdir=pathlib.Path(td) / "out", setname="cases")
        self.assertEqual(row["val"], "ok", row.get("error"))
        return row

    def test_an_argument_the_kernel_never_uses_is_named(self):
        # clspv drops `never` and `also_never`; `out` keeps its number, 2, and sits at binding 1
        row = self.row_of("""kernel void k(const device float* x [[buffer(0)]], device float* never [[buffer(1)]],
            coherent(device) device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
            coherent(device) device float* also_never [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
          if (tid < n) out[tid] = x[tid];
        }""")
        self.assertEqual(row["coherent"], {"args": ["out", "also_never"], "module": "Coherent", "unused": ["also_never"]})

    def test_system_coherence_is_not_called_expressed(self):
        row = self.row_of("""kernel void k(coherent(system) device uint* stamp [[buffer(0)]], constant uint& v [[buffer(1)]]) {
          stamp[0] = v;
        }""")
        self.assertEqual(row["coherent"], {"args": ["stamp"], "module": "not expressed: coherent(system) has no counterpart in a Vulkan module"})

    def test_device_and_system_coherence_in_one_kernel(self):
        # the device-coherent buffer is decorated all the same, and the system one is named apart
        row = self.row_of("""kernel void k(coherent(system) device uint* stamp [[buffer(0)]],
            coherent(device) device uint* out [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
          out[tid] = tid; stamp[0] = 1u;
        }""")
        self.assertEqual(row["coherent"], {"args": ["out"], "module": "Coherent", "system": {
            "args": ["stamp"], "module": "not expressed: coherent(system) has no counterpart in a Vulkan module"}})

    def test_group_coherence_is_the_default_and_marks_nothing(self):
        row = self.row_of("""kernel void k(coherent(group) device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
          out[tid] = tid;
        }""")
        self.assertNotIn("coherent", row)

    def test_a_kernel_without_the_qualifier_has_no_such_field(self):
        row = self.row_of("kernel void k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) { out[tid] = tid; }")
        self.assertNotIn("coherent", row)


if __name__ == "__main__":
    unittest.main()
