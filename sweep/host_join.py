#!/usr/bin/env python3
"""The sources a Zig host joins into one Metal library.

The TensorFold host builds some libraries from several files:

    pub const source = @embedFile("bf16_proj.metal") ++ @embedFile("bf16_proj_fused.metal");

`bf16_proj_fused.metal` uses types and helpers that `bf16_proj.metal` declares, so it does not compile alone and no
host compiles it alone. `Joins` reads every `++` chain of `@embedFile`s under a root and answers, for one file, which
text the host puts before it.

A chain is read where it stands: as a declaration (`const name = a ++ b;`) or inside any other expression. Its terms
are string literals, `@embedFile(path)`, names of constants in the same file, `module.name` for a constant of a file
the same file imports, and `std.fmt.comptimePrint(format, .{...})` whose arguments are literals or such constants
(`"#define Q4_MOE_TOP {d}\n"` with a number). Any other call is a term whose text is not known: the chain keeps its
files, the join leaves that text out, and the label says so. A chain with any other term is left out.

Conditions are not evaluated. A chain in a branch of an `if` or a `switch` is one the host builds in some
configuration; it is used only for a file that no unconditional chain holds, and the label says so.

Usage: host_join.py ROOT [FILE]...   prints the chain picked for each FILE, or every joined file under ROOT.
"""
import os
import pathlib
import re
import sys

TOKEN = re.compile(r"""
      (?P<comment>//[^\n]*)
    | (?P<mstr>\\\\[^\n]*(?:\n[ \t]*\\\\[^\n]*)*)
    | (?P<str>"(?:[^"\\\n]|\\.)*")
    | (?P<char>'(?:[^'\\\n]|\\.)+')
    | (?P<embed>@embedFile\b)
    | (?P<import>@import\b)
    | (?P<cat>\+\+)
    | (?P<name>@?[A-Za-z_]\w*(?:\s*\.\s*[A-Za-z_]\w*)*)
    | (?P<num>\d\w*)
    | (?P<punct>[^\s])
""", re.X | re.M)

ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}


def unquote(lit):
    def one(m):
        s = m.group(1)
        if s[0] == "x":
            return chr(int(s[1:], 16))
        return ESCAPES.get(s, s)
    return re.sub(r"\\(x[0-9a-fA-F]{2}|.)", one, lit[1:-1])


def tokens(text):
    out = []
    for m in TOKEN.finditer(text):
        kind = m.lastgroup
        if kind == "comment":
            continue
        out.append((kind, m.group(0)))
    return out


class ZigFile:
    """The `++` chains of one Zig file. A value is a list of ("text", str), ("file", Path) and ("call", name) segments, or None."""

    def __init__(self, path, loader):
        self.path = path
        self.loader = loader
        self.toks = tokens(path.read_text(errors="replace"))
        self.decl = {}      # constant name -> index of the first token of its value
        self.imports = {}   # constant name -> Path of the imported file
        self.values = {}    # constant name -> value, None while it is being evaluated
        t = self.toks
        for i in range(len(t) - 2):
            if t[i] != ("name", "const") or t[i + 1][0] != "name":
                continue
            if i and t[i - 1][1] in ("]", "*"):
                continue                # `[]const u8`: a qualifier in a type, not a declaration
            j = i + 2
            depth = 0
            while j < len(t) and not (depth == 0 and t[j][1] in ("=", ";")):   # skip `: type`
                depth += t[j][1] in ("(", "[", "{")
                depth -= t[j][1] in (")", "]", "}")
                j += 1
            if j + 1 >= len(t) or t[j][1] != "=":
                continue
            name = t[i + 1][1]
            if t[j + 1][0] == "import":
                shape = [s for _, s in t[j + 2:j + 6]]
                if len(shape) == 4 and shape[0] == "(" and t[j + 3][0] == "str" and shape[2:] == [")", ";"]:
                    target = (path.parent / unquote(shape[1])).resolve()
                    if target.suffix == ".zig" and target.exists():
                        self.imports[name] = target
                    continue
            self.decl.setdefault(name, j + 1)

    def term(self, i):
        """One term at token i -> (value, index after it); value is None when the term is not one this reads."""
        t = self.toks
        if i >= len(t):
            return None, i
        kind, s = t[i]
        if kind == "str":
            return [("text", unquote(s))], i + 1
        if kind == "mstr":
            # a multiline literal: each line is the text after its `\\`, joined by newlines, none after the last
            lines = [ln.lstrip()[2:] for ln in s.split("\n")]
            return [("text", "\n".join(lines))], i + 1
        if kind == "embed":
            if i + 1 >= len(t) or t[i + 1][1] != "(":
                return None, i + 1
            inner, j = self.chain(i + 2)
            if j >= len(t) or t[j][1] != ")":
                return None, j
            if inner is None or any(k != "text" for k, _ in inner):
                return None, j + 1
            return [("file", (self.path.parent / "".join(v for _, v in inner)).resolve())], j + 1
        if kind == "import":
            # @import("file.zig").name
            shape = [x for _, x in t[i + 1:i + 5]]
            if len(shape) == 4 and shape[0] == "(" and t[i + 2][0] == "str" and shape[2:] == [")", "."] and i + 5 < len(t) and t[i + 5][0] == "name":
                target = (self.path.parent / unquote(shape[1])).resolve()
                name = re.sub(r"\s+", "", t[i + 5][1])
                after = t[i + 6][1] if i + 6 < len(t) else ""
                if target.suffix == ".zig" and target.exists() and "." not in name and after not in ("(", "{", "["):
                    return self.loader(target).constant(name), i + 6
            return None, i + 1
        if kind == "name" and not s.startswith("@"):
            name = re.sub(r"\s+", "", s)
            if i + 1 < len(t) and t[i + 1][1] == "(" and "." in name:
                if name.endswith(".comptimePrint"):
                    printed = self.printed(i + 2)
                    if printed:
                        return printed
                depth, j = 0, i + 1
                while j < len(t):
                    depth += t[j][1] == "("
                    depth -= t[j][1] == ")"
                    j += 1
                    if depth == 0:
                        return [("call", name)], j
                return None, j
            if i + 1 < len(t) and t[i + 1][1] in ("(", "{", "["):
                return None, i + 1      # a plain call, an initializer or an index: not a constant's text
            return self.constant(name), i + 1
        return None, i + 1

    def scalar(self, i):
        """An argument of comptimePrint at token i -> (its text, index after it), or (None, i)."""
        t = self.toks
        if i < len(t) and t[i][0] == "num" and re.fullmatch(r"\d+", t[i][1]):
            return t[i][1], i + 1
        value, j = self.term(i)
        if value is not None and all(k == "text" for k, _ in value):
            return "".join(v for _, v in value), j
        return None, i

    def printed(self, i):
        """The arguments of comptimePrint from token i (after its `(`) -> ([("text", str)], index after its `)`), or None."""
        t = self.toks
        if i + 3 >= len(t) or t[i][0] != "str" or [s for _, s in t[i + 1:i + 4]] != [",", ".", "{"]:
            return None
        fmt = unquote(t[i][1])
        args, j = [], i + 4
        while j < len(t) and t[j][1] != "}":
            arg, j = self.scalar(j)
            if arg is None:
                return None
            args.append(arg)
            if j < len(t) and t[j][1] == ",":
                j += 1
        if j + 1 >= len(t) or t[j + 1][1] != ")":
            return None
        parts = re.split(r"(\{\{|\}\}|\{[ds]?\})", fmt)
        if sum(p in ("{}", "{d}", "{s}") for p in parts) != len(args):
            return None             # a placeholder this does not format (`{d:0>2}`) takes an argument too, so the counts differ
        args.reverse()
        text = "".join(args.pop() if p in ("{}", "{d}", "{s}") else p[0] if p in ("{{", "}}") else p for p in parts)
        return [("text", text)], j + 2

    def chain(self, i):
        """A `++` chain starting at token i -> (value, index after it)."""
        value, i = self.term(i)
        t = self.toks
        while i < len(t) and t[i][0] == "cat":
            more, i = self.term(i + 1)
            value = None if value is None or more is None else value + more
        return value, i

    def constant(self, name):
        head, _, rest = name.partition(".")
        if rest:
            if head not in self.imports or "." in rest:
                return None
            return self.loader(self.imports[head]).constant(rest)
        if name in self.values:
            return self.values[name]    # None while evaluating: a cycle has no value
        if name not in self.decl:
            return None
        self.values[name] = None
        i = self.decl[name]
        t = self.toks
        if t[i][0] == "num" and re.fullmatch(r"\d+", t[i][1]) and i + 1 < len(t) and t[i + 1][1] == ";":
            value, j = [("text", t[i][1])], i + 1   # `const top = 8;`, for comptimePrint
        else:
            value, j = self.chain(i)
        if j >= len(self.toks) or self.toks[j][1] != ";":
            value = None                # the value goes on past the chain
        self.values[name] = value
        return value

    def conditional(self, i):
        """Whether the expression that starts at token i is a branch: after `else`, after `=>`, or after `if (...)`."""
        t = self.toks
        if i == 0:
            return False
        if t[i - 1][1] == "else" or (i > 1 and t[i - 2][1] == "=" and t[i - 1][1] == ">"):
            return True
        if t[i - 1][1] != ")":
            return False
        depth, j = 0, i - 1
        while j >= 0:
            depth += t[j][1] == ")"
            depth -= t[j][1] == "("
            if depth == 0:
                return j > 0 and t[j - 1][1] == "if"
            j -= 1
        return False

    def chains(self):
        """Every chain that embeds a file -> (label, value, in a branch). A chain that is the value of a constant is labelled
        with its name."""
        t = self.toks
        named = {start: name for name, start in self.decl.items()}
        out = []
        i = 0
        while i < len(t):
            if t[i][0] not in ("embed", "import", "str", "mstr", "name") or (i and t[i - 1][0] == "cat"):
                i += 1
                continue
            if t[i][0] == "name" and i and t[i - 1] == ("name", "const"):
                i += 1                  # the name a declaration gives, not a use of it
                continue
            value, j = self.chain(i)
            if value is not None and j - i > 1 and any(k == "file" for k, _ in value):
                # j - i == 1 is one name: a use of a chain, not a chain
                out.append((named.get(i, f"token {i}"), value, self.conditional(i)))
            i = max(j, i + 1)
        return out


class Joins:
    """What the host under `root` puts before each source file."""

    def __init__(self, root):
        self.root = pathlib.Path(root).resolve()
        self.files = {}
        self.before = {}    # Path -> list of (label, segments before the file), one per chain that holds it
        self.alone = set()  # files with nothing before them in some chain: a host compiles them from their first line
        for z in zig_files(self.root):
            try:
                if "@embedFile" not in z.read_text(errors="replace"):
                    continue
            except OSError:
                continue
            zf = self.load(z)
            for label, value, branch in zf.chains():
                led = False     # something is before this point: a file, a call or text that is not blank
                for n, (kind, v) in enumerate(value):
                    if kind == "file":
                        if led:
                            self.before.setdefault(v, []).append((f"{z.relative_to(self.root)}:{label}", value[:n], len(value), branch))
                        else:
                            self.alone.add(v)
                    led = led or kind != "text" or bool(v.strip())

    def load(self, path):
        path = pathlib.Path(path).resolve()
        if path not in self.files:
            self.files[path] = ZigFile(path, self.load)
        return self.files[path]

    def prefix(self, path):
        """The text the host joins before `path` -> (label, text, member files) or None when a host compiles the file from its
        first line (or no chain holds it). Of several chains: one whose text is all known, then one that is not a branch of
        a condition, then the one with the least text before the file, then the shortest chain."""
        path = pathlib.Path(path).resolve()
        if path in self.alone or path not in self.before:
            return None
        best = None
        for label, segs, length, branch in self.before[path]:
            try:
                text = "".join(v if kind == "text" else "" if kind == "call" else v.read_text(errors="replace") for kind, v in segs)
            except OSError:
                continue    # a chain that names a file this checkout lacks
            calls = sorted({v for kind, v in segs if kind == "call"})
            if calls:
                label += " (without the text of " + ", ".join(calls) + ")"
            if branch:
                label += " (a branch of a condition)"
            key = (bool(calls), branch, len(text), length, label)
            if best is None or key < best[0]:
                best = (key, label, text, [v for kind, v in segs if kind == "file"])
        return best[1:] if best else None


def zig_files(root):
    """The .zig files under root, sorted. Hidden directories and Zig's build output are not sources of a host."""
    out = []
    for d, subdirs, names in os.walk(root):
        subdirs[:] = [s for s in subdirs if not s.startswith(".") and s not in ("zig-cache", "zig-out")]
        out += [pathlib.Path(d) / n for n in names if n.endswith(".zig")]
    return sorted(out)


def find_root(path):
    """The checkout that holds `path`: the nearest directory above it with a .git entry, else None."""
    p = pathlib.Path(path).resolve()
    for d in [p, *p.parents]:
        if (d / ".git").exists():
            return d
    return None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    joins = Joins(sys.argv[1])
    # a FILE that is not a path from here is taken as a path from ROOT
    files = [pathlib.Path(a).resolve() if pathlib.Path(a).exists() else (joins.root / a).resolve() for a in sys.argv[2:]] or sorted(joins.before)
    for f in files:
        got = joins.prefix(f)
        if got:
            label, text, members = got
            print(f"{f.relative_to(joins.root)}: {label}: after {', '.join(m.name for m in members) or 'text of the host'} ({len(text)} bytes)")
        elif sys.argv[2:]:
            print(f"{f}: alone")


if __name__ == "__main__":
    main()
