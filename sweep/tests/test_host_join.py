#!/usr/bin/env python3
"""sweep/host_join.py and the sweep's use of it, on a small host written into a temporary directory.

  Chains     which text the resolver puts before a file, for each way a Zig host spells a joined source. No compiler.
  Inventory  m2v_sweep.inventory on that host: the entries of a joined file are compiled from the joined text, start at the
             right entry, and --no-join gives the file alone. Needs CLANG for the preprocessor; skipped without it, or
             failed when M2V_REQUIRE_E2E is set.
"""
import argparse
import os
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import host_join

A = "struct Args { uint n; };\nkernel void a_one(device float* x) { x[0] = 1; }\nkernel void a_two(device float* x) { x[0] = 2; }\n"
B = "kernel void b_one(device float* x, constant Args& a) { x[0] = a.n; }\n"
C = "kernel void c_one(device float* x, constant Args& a) { x[1] = a.n; }"     # no newline at its end
D = "kernel void d_one(device float* x) { x[0] = TOP; }\n"

ZIG = r'''
const std = @import("std");
const other = @import("sub/other.zig");
const dir = "k/";
// pub const ghost = @embedFile("k/a.metal") ++ @embedFile("k/ghost.metal");
pub const source: []const u8 = @embedFile(dir ++ "a.metal") ++ // a comment inside a chain
    @embedFile("k/b.metal");
pub const three = source ++ "\n" ++ @embedFile("k/c.metal") ++ @embedFile("k/e.metal");
pub const top = 8;
pub const printed = std.fmt.comptimePrint("#define TOP {d}\n#define NAME {s}{{}}\n", .{ top, "x" }) ++ @embedFile("k/d.metal");
pub const built = make(4) ++ @embedFile("k/f.metal");
pub const unknown = std.fmt.allocPrint("{d}", .{top}) ++ @embedFile("k/a.metal") ++ @embedFile("k/g.metal");
pub const known = @embedFile("k/a.metal") ++ @embedFile("k/b.metal") ++ @embedFile("k/g.metal");
pub const from_import = other.lib ++ @embedFile("k/h.metal");
pub const inline_import = @import("sub/other.zig").lib ++ @embedFile("k/i.metal");
pub const table = [_]Entry{
    .{ .name = "j", .src = @embedFile("k/a.metal") ++ @embedFile("k/j.metal") },
};
pub const one = @embedFile("k/l.metal");
pub const also = @embedFile("k/a.metal") ++ @embedFile("k/l.metal");
pub const loop_a = loop_b ++ @embedFile("k/m.metal");
pub const loop_b = loop_a ++ @embedFile("k/m.metal");
pub const gone = @embedFile("k/missing.metal") ++ @embedFile("k/n.metal");
pub const short = @embedFile("k/s.metal") ++ @embedFile("k/o.metal");
pub const long = @embedFile("k/a.metal") ++ @embedFile("k/b.metal") ++ @embedFile("k/o.metal");
pub const blank = "\n" ++ @embedFile("k/p.metal");
pub const picked = if (std.debug.runtime_safety) source else three;
pub const multi = \\#define M 1
    \\#define N 2
    ++ "\n" ++ @embedFile("k/u.metal");
pub const either = if (std.debug.runtime_safety) @embedFile("k/a.metal") ++ @embedFile("k/v.metal") else @embedFile("k/s.metal") ++ @embedFile("k/w.metal");
pub const always = @embedFile("k/a.metal") ++ @embedFile("k/b.metal") ++ @embedFile("k/x.metal");
pub fn pick(kind: Kind) []const u8 {
    return switch (kind) {
        .small => @embedFile("k/s.metal") ++ @embedFile("k/x.metal"),
        else => "",
    };
}
pub const padded = std.fmt.comptimePrint("#define TOP {d:0>2}\n", .{top}) ++ @embedFile("k/a.metal") ++ @embedFile("k/y.metal");
'''

REST = "efghijlmnopstuvwxy"


def rest(name):
    return f"kernel void {name}_one(device float* x) {{ x[0] = 0; }}\n"


OTHER = 'pub const lib = @embedFile("../k/a.metal") ++ "// other\\n";\n'


def write_host(root):
    k = root / "k"
    k.mkdir(parents=True)
    (root / "sub").mkdir()
    (root / ".git").mkdir()
    (root / "host.zig").write_text(ZIG)
    (root / "sub" / "other.zig").write_text(OTHER)
    for name, text in (("a", A), ("b", B), ("c", C), ("d", D)):
        (k / f"{name}.metal").write_text(text)
    for name in REST:
        (k / f"{name}.metal").write_text(rest(name))
    for built in (".zig-cache", "zig-out"):     # build output holds copies of host files; a chain there is not the host's
        (root / built).mkdir()
        (root / built / "copy.zig").write_text('pub const stale = @embedFile("../k/s.metal") ++ @embedFile("../k/t.metal");\n')
    return k


class Chains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmp.name).resolve()
        cls.k = write_host(cls.root)
        cls.joins = host_join.Joins(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def before(self, name):
        got = self.joins.prefix(self.k / f"{name}.metal")
        return None if got is None else (got[0], got[1], [m.name for m in got[2]])

    def test_second_file_of_a_chain_follows_the_first(self):
        self.assertEqual(self.before("b"), ("host.zig:source", A, ["a.metal"]))

    def test_first_file_of_a_chain_is_alone(self):
        self.assertIsNone(self.before("a"))

    def test_a_file_no_chain_names_is_alone(self):
        (self.k / "zz.metal").write_text(B)
        self.assertIsNone(self.before("zz"))

    def test_a_named_chain_and_a_literal_are_part_of_the_text(self):
        self.assertEqual(self.before("c"), ("host.zig:three", A + B + "\n", ["a.metal", "b.metal"]))

    def test_the_join_adds_no_newline_of_its_own(self):
        # c.metal ends without one, and the host joins e.metal straight onto its last line
        self.assertEqual(self.before("e"), ("host.zig:three", A + B + "\n" + C, ["a.metal", "b.metal", "c.metal"]))

    def test_comptime_print_of_constants_is_text_before_the_first_file(self):
        self.assertEqual(self.before("d"), ("host.zig:printed", "#define TOP 8\n#define NAME x{}\n", []))

    def test_a_plain_call_makes_no_chain(self):
        self.assertIsNone(self.before("f"))

    def test_a_chain_with_all_its_text_wins_over_one_with_a_call(self):
        self.assertEqual(self.before("g"), ("host.zig:known", A + B, ["a.metal", "b.metal"]))

    def test_a_call_whose_text_is_unknown_is_named_in_the_label(self):
        joins = host_join.Joins(self.root)
        g = self.k / "g.metal"
        joins.before[g] = [b for b in joins.before[g] if "unknown" in b[0]]
        label, text, members = joins.prefix(g)
        self.assertEqual(label, "host.zig:unknown (without the text of std.fmt.allocPrint)")
        self.assertEqual((text, [m.name for m in members]), (A, ["a.metal"]))

    def test_a_constant_of_an_imported_file(self):
        self.assertEqual(self.before("h"), ("host.zig:from_import", A + "// other\n", ["a.metal"]))
        self.assertEqual(self.before("i"), ("host.zig:inline_import", A + "// other\n", ["a.metal"]))

    def test_a_chain_inside_another_expression(self):
        label, text, members = self.before("j")
        self.assertTrue(label.startswith("host.zig:token "), label)
        self.assertEqual((text, members), (A, ["a.metal"]))

    def test_a_file_some_host_embeds_alone_stays_alone(self):
        self.assertIsNone(self.before("l"))

    def test_a_cycle_of_constants_has_no_chain(self):
        self.assertIsNone(self.before("m"))

    def test_a_chain_with_a_file_that_is_absent_is_skipped(self):
        self.assertIsNone(self.before("n"))

    def test_of_two_chains_the_one_with_less_text_before_the_file(self):
        self.assertEqual(self.before("o"), ("host.zig:short", rest("s"), ["s.metal"]))

    def test_blank_text_before_the_first_file_leaves_it_alone(self):
        self.assertIsNone(self.before("p"))

    def test_a_multiline_literal_that_starts_after_the_equals_sign(self):
        self.assertEqual(self.before("u"), ("host.zig:multi", "#define M 1\n#define N 2\n", []))

    def test_a_chain_in_a_branch_is_used_and_named_as_one(self):
        for name, text, member in (("v", A, "a.metal"), ("w", rest("s"), "s.metal")):
            label, got, members = self.before(name)
            self.assertRegex(label, r"^host\.zig:token \d+ \(a branch of a condition\)$")
            self.assertEqual((got, members), (text, [member]))

    def test_an_unconditional_chain_wins_over_a_branch_with_less_text(self):
        self.assertLess(len(rest("s")), len(A + B))
        self.assertEqual(self.before("x"), ("host.zig:always", A + B, ["a.metal", "b.metal"]))

    def test_a_placeholder_this_does_not_format_leaves_the_text_unknown(self):
        self.assertEqual(self.before("y"), ("host.zig:padded (without the text of std.fmt.comptimePrint)", A, ["a.metal"]))

    def test_a_comment_is_not_a_chain(self):
        self.assertNotIn(self.k / "ghost.metal", self.joins.before)

    def test_build_output_is_not_read(self):
        # the copies put t.metal after s.metal; read, they would make t.metal a joined file
        self.assertNotIn(self.k / "t.metal", self.joins.before)
        self.assertIsNone(self.before("t"))

    def test_find_root(self):
        self.assertEqual(host_join.find_root(self.k), self.root)
        self.assertEqual(host_join.find_root(self.k / "a.metal"), self.root)


def clang():
    p = shutil.which(os.environ.get("CLANG") or "clang")
    if not p and os.environ.get("M2V_REQUIRE_E2E"):
        raise AssertionError("clang not found and M2V_REQUIRE_E2E is set (set CLANG)")
    return p


class Inventory(unittest.TestCase):
    def setUp(self):
        found = clang()
        if not found:
            self.skipTest("no clang for the preprocessor (set CLANG)")
        os.environ["CLANG"] = found     # before the import: m2v_sweep reads it once
        import m2v_sweep
        self.sweep = m2v_sweep
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name).resolve() / "host"
        self.k = write_host(self.root)
        self.out = pathlib.Path(self.tmp.name).resolve() / "out"

    def jobs(self, no_join=False):
        self.sweep.JOINED.clear()
        args = argparse.Namespace(set=None, dir=[str(self.k)], only="", no_spv=True, no_join=no_join, out=str(self.out))
        jobs, _rows, sets = self.sweep.inventory(args)
        self.assertEqual(sets, ["k"])
        return {j[4]: j for j in jobs}

    def test_entries_of_a_joined_file_come_from_the_joined_text(self):
        jobs = self.jobs()
        b = jobs["b_one"]
        joined = self.out / "joined" / "k" / "b.metal"
        self.assertEqual((b[1], b[2], b[3]), (joined, "b.metal", 2))     # after a_one and a_two
        self.assertEqual(joined.read_text(), A + B)
        self.assertEqual(self.sweep.JOINED[("k", "b.metal")], "host.zig:source")
        blanked = self.sweep.blank_comments(self.sweep.preprocess(b[1], b[7], []))
        self.assertEqual(self.sweep.find_entries(blanked)[b[3]]["name"], "b_one")

    def test_each_entry_is_listed_once(self):
        jobs = self.jobs()
        self.assertEqual(sorted(jobs), sorted(["a_one", "a_two", "b_one", "c_one", "d_one"] + [f"{n}_one" for n in REST]))

    def test_a_file_alone_is_untouched(self):
        a = self.jobs()["a_one"]
        self.assertEqual((a[1], a[3]), (self.k / "a.metal", 0))
        self.assertNotIn(("k", "a.metal"), self.sweep.JOINED)

    def test_no_join_compiles_every_file_alone(self):
        b = self.jobs(no_join=True)["b_one"]
        self.assertEqual((b[1], b[3]), (self.k / "b.metal", 0))
        self.assertEqual(self.sweep.JOINED, {})

    def test_text_of_the_host_before_a_file_reaches_the_preprocessor(self):
        d = self.jobs()["d_one"]
        text = self.sweep.preprocess(d[1], d[7], [])
        self.assertIn("x[0] = 8;", text)

    def test_a_join_that_changes_the_entries_before_the_file_is_refused(self):
        # q.metal closes a conditional that r.metal's host text opened: the entries before q differ once it is joined
        (self.k / "q.metal").write_text("#endif\nkernel void q_one(device float* x) { x[0] = 0; }\n")
        (self.root / "host.zig").write_text('pub const s = "#if 0\\nkernel void hidden(device float* x) { x[0] = 0; }\\n#else\\n'
                                            'kernel void shown(device float* x) { x[0] = 0; }\\n" ++ @embedFile("k/q.metal");\n')
        q = self.jobs()["q_one"]
        self.assertEqual((q[1], q[3]), (self.k / "q.metal", 0))


if __name__ == "__main__":
    unittest.main()
