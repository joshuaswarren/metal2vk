#!/usr/bin/env python3
"""metal2vk bulk sweep: every uzu .metal and every TensorFold Zig .metal through the pipeline, one row per entry point.

Stages per entry (a row stops at the first failing stage):
  parse   clang (C++ for OpenCL, through the metal_stdlib shim) accepts the translation unit and the entry
  ir      clang emits LLVM IR (templates instantiated, inlined, address spaces resolved)
  spv     clspv lowers the IR to Vulkan SPIR-V
  val     spirv-val --target-env vulkan1.3 accepts the module
run and ref (a GPU dispatch with synthetic data, a CPU reference for a few kernels) are m2v_sweep_run.py's, on a GPU host.

Sources are preprocessed first (clang -E, the Metal system headers replaced by empty stand-ins generated into a temporary directory) so project includes,
#if blocks and macros are resolved. Host-injected macros (TensorFold's -D constants) that turn out undeclared get a dummy value and the
retry is recorded in the row ("defs"). uzu is preprocessed with -DDSL_ANALYZE, which turns its DSL macros (KERNEL, VARIANTS, SPECIALIZE,
GROUPS, THREADS, AXIS, OPTIONAL) into clang::annotate attributes that the entry analysis reads.
Entry points come in two spellings:
  - attribute style (TensorFold): a [[kernel]] function whose parameters carry [[buffer(n)]] and thread-position attributes; plain, or a
    template with `template [[host_name("n")]] [[kernel]] decltype(f<A, B>) f<A, B>;` instantiations (one row each). The entry becomes a real
    __kernel function (template arguments substituted; threadgroup declarations in nested scopes move to kernel scope, which OpenCL requires;
    in Metal one declaration is one array shared by every iteration of an enclosing loop, and hoisting keeps exactly that array).
  - uzu DSL: `template <typename T> VARIANTS(T, float, half) PUBLIC KERNEL(Name)(...)`. A __kernel wrapper calls the template for the first
    and the last variant of every VARIANTS list; threadgroup declarations in the body move into a struct that lives in the wrapper.
Argument rules: pointers into device/constant memory are buffers; `constant T& x` and by-value structs become __constant T* arguments;
SPECIALIZE (function-constant) bools become uint arguments; threadgroup arrays, pointers and references become __local storage; Metal
thread attributes and GROUPS/THREADS/AXIS/ThreadContext become OpenCL work-item queries.
All the other entry points of a file are dropped from the translation unit of one row, so one row is one kernel.

Joined sources: a Zig host builds some libraries from several files (`@embedFile("a.metal") ++ @embedFile("b.metal")`), and b.metal then
uses what a.metal declares. The sweep reads those chains (host_join.py) from TF_ROOT, or for --dir from the checkout that holds PATH, and
compiles the entries of b.metal from the text the host puts before it plus b.metal. The row keeps b.metal's name and gets a `joined` field
naming the chain; the joined text is in OUTDIR/joined. A file that some host embeds from its first line is compiled alone, as before.
--no-join compiles every file alone.

Struct copies out of `constant` memory: Metal copies `constant Args& a` into a by-value parameter or a local; C++ for OpenCL has no copy
constructor for that. When clang reports such a copy, the generated text is compiled again with the expression wrapped in the shim's
m2v_constant_value() (constant_copy.py). The same for a conditional between two objects of one class in different address spaces.

Usage: m2v_sweep.py OUTDIR [--set uzu|tf|all] [--dir PATH]... [--jobs N] [--limit N] [--only SUBSTR] [--no-spv] [--no-join] [--tag NAME]
env:   UZU_ROOT (uzu checkout), TF_ROOT (TensorFold checkout), CLANG (default clang-19), CLSPV (patched clspv; spv/val skipped if absent),
       OPT (the LLVM opt of CLANG's version), M2V_OPT (clang optimisation flags; default is the typed-GEP route of compile.sh),
       M2V_CONSTANT_GEP_PLUGIN (opt-in LLVM plugin for loop-invariant constant-buffer GEPs),
       M2V_INCLUDE=DIR uses another shim include directory (a baseline run),
       M2V_NATIVE_BUILTINS=fma compiles with clspv --use-native-builtins=fma (default: none, software)
--dir sweeps every *.metal directly in PATH as an extra set named after the directory (include search: PATH itself and its parent), without
any TensorFold root layout. An entry that fails and whose first diagnostic names a Metal 4 tensor op (dextents, tensor<, mpp::) gets a
`refused` row naming the construct instead of a failure: the mpp shim emulates some of these, so only the failing diagnostic decides, and
entries that compile are never touched. report.py counts refused separately, not as failures.
"""
import argparse
import concurrent.futures as cf
import fractions
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import tempfile
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))   # host_join and spv_coherent sit beside this file, whichever way this module was loaded
import constant_copy
import host_join
import packed_gemv_memory
import spv_bitfields
import spv_coherent
import spv_subgroup_vote

INC = pathlib.Path(os.environ.get("M2V_INCLUDE", HERE.parent / "include"))  # another shim, to measure a baseline
CLANG = os.environ.get("CLANG", "clang-19")
CLSPV = os.environ.get("CLSPV", str(pathlib.Path.home() / "scratch/metal2vk/clspv/build/bin/clspv"))
SPIRV_VAL = os.environ.get("SPIRV_VAL", "spirv-val")
CLSPV_TIMEOUT = int(os.environ.get("M2V_CLSPV_TIMEOUT", "90"))  # seconds per module; a loaded build host needs more
M2V_DEFS = os.environ.get("M2V_DEFS", "").split()


NATIVE_FLAGS = {"none": [], "fma": ["--use-native-builtins=fma"]}


def native_builtins_choice(value):
    """Normalise a native-builtins selection to "none" (software, the default) or "fma"; anything else is an error.
    Native device math changes numerical semantics, so expand the set only after a bounded per-builtin qualification."""
    value = value or "none"
    if value not in ("none", "fma"):
        raise ValueError(f"must be 'none' or 'fma', not {value!r}")
    return value


# Default for the sweep; tools/m2v-compile overrides it with --native-builtins, which beats this variable.
M2V_NATIVE_BUILTINS = os.environ.get("M2V_NATIVE_BUILTINS", "")
# Physical-storage-buffer mode, opt-in per case: entries whose tag contains one of these substrings are compiled as
# 64-bit modules (clang --target=spir64, clspv --arch=spir64 --physical-storage-buffers). That is the only way to
# express a buffer of raw device addresses (Metal `device const ExpertPtrs* table`, the kimi/experts kernels). Every
# other entry keeps the 32-bit module, byte for byte. Empty by default.
PSB_CASES = os.environ.get("M2V_PSB_CASES", "").split()


def psb_case(tag):
    return any(p and p in tag for p in PSB_CASES)
OPT = os.environ.get("OPT", "opt")  # the LLVM opt of the same version as CLANG
# Front-end optimisation flags. The default is compile.sh's typed-GEP route: clang -O0 without optnone, then LLVM's inliner and SROA (no
# InstCombine, which rewrites typed GEPs into byte offsets that clspv's pointer passes cannot follow). M2V_OPT overrides it, e.g. the old
# route: M2V_OPT="-O2 -fno-slp-vectorize -fno-vectorize -mllvm -inline-threshold=100000".
FE_OPT = shlex.split(os.environ.get("M2V_OPT", "-O0 -Xclang -disable-O0-optnone"))
# The fallback front-end route (compile.sh's old one): full clang -O2 inlining. Entries whose clspv run crashes on the
# typed-GEP route are retried here - inlined argument uses give clspv's descriptor pass inferable types (uzu Gemm_v1's
# captured global pointers), while the typed-GEP route stays the default because -O2's InstCombine rewrites the GEPs
# several other modules depend on.
ALT_FE_OPT = ["-O2", "-fno-slp-vectorize", "-fno-vectorize", "-mllvm", "-inline-threshold=100000"]

THREAD_ATTRS = {
    "thread_position_in_grid": "get_global_id",
    "thread_position_in_threadgroup": "get_local_id",
    "threadgroup_position_in_grid": "get_group_id",
    "threads_per_threadgroup": "get_local_size",
    "dispatch_threads_per_threadgroup": "get_local_size",
    "threadgroups_per_grid": "get_num_groups",
    "threads_per_grid": "get_global_size",
    "dispatch_threads_per_grid": "get_global_size",
}
SCALAR_ATTRS = {
    "thread_index_in_threadgroup": "(uint)get_local_linear_id()",
    "simdgroup_index_in_threadgroup": "(uint)get_sub_group_id()",
    "thread_index_in_simdgroup": "(uint)get_sub_group_local_id()",
    "threads_per_simdgroup": "(uint)get_sub_group_size()",
    "simdgroups_per_threadgroup": "(uint)get_num_sub_groups()",
}


# Scan ordinary source in the regex engine instead of visiting each character
# in Python. A quote consumes its entire literal (including escaped quotes),
# preventing comment delimiters inside it from matching. Unterminated comments
# and literals consume through EOF just as the original scanner did.
_COMMENT_OR_LITERAL = re.compile(
    r"""//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:[^"\\]|\\.)*(?:"|\\?\Z)|'(?:[^'\\]|\\.)*(?:'|\\?\Z)""",
    re.DOTALL,
)


def _blank_comment_or_keep_literal(match):
    token = match[0]
    if token.startswith("//"):
        return " " * len(token)
    if token.startswith("/*"):
        return "\n".join(" " * len(line) for line in token.split("\n"))
    return token


def blank_comments(src):
    """Blank comments without changing character offsets or line boundaries."""
    return _COMMENT_OR_LITERAL.sub(_blank_comment_or_keep_literal, src)


def balanced(s, i, open_c="(", close_c=")"):
    """s[i] == open_c; return the index of the matching close."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_c:
            depth += 1
        elif s[j] == close_c:
            depth -= 1
            if depth == 0:
                return j
    return -1


def split_top(s, sep=","):
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def attr_end(p, i):
    """p[i:i+2] == '[['; index of the closing ']]' (string literals skipped)."""
    j = i + 2
    q = None
    while j < len(p):
        c = p[j]
        if q:
            if c == "\\":
                j += 1
            elif c == q:
                q = None
        elif c in "\"'":
            q = c
        elif p.startswith("]]", j):
            return j
        j += 1
    return len(p) - 2


ANNOTATE_TAG = {"dsl.groups": "GROUPS", "dsl.threads": "THREADS", "dsl.axis": "AXIS", "dsl.specialize": "SPECIALIZE",
                "dsl.specialize_if": "SPECIALIZE_IF", "dsl.optional": "OPTIONAL", "dsl.constraint": "CONSTRAINT"}


def take_attrs(p):
    """-> (decl without [[...]] attributes, [attribute strings])."""
    attrs = []
    while True:
        i = p.find("[[")
        if i < 0:
            break
        j = attr_end(p, i)
        attrs.append(p[i + 2:j].strip())
        p = p[:i] + " " + p[j + 2:]
    return p.strip(), attrs


def annotate_tags(attrs):
    """clang::annotate("", "dsl.x", args...) attributes (uzu DSL under DSL_ANALYZE) -> ({tag: [arg text]}, remaining attrs)."""
    tags, rest = {}, []
    for a in attrs:
        m = re.match(r'clang::annotate\(\s*""\s*,\s*"(dsl\.\w+)"\s*(?:,(.*))?\)$', a, re.S)
        if m:
            if m.group(1) in ANNOTATE_TAG:
                tags.setdefault(ANNOTATE_TAG[m.group(1)], []).append(" ".join((m.group(2) or "").replace('"', "").split()))
        else:
            rest.append(a)
    return tags, rest


def strip_annotate(text):
    out, i = [], 0
    while True:
        j = text.find("[[clang::annotate", i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        i = attr_end(text, j) + 2


VEC_ALIASES = "".join(f"typedef __generic {t}{n} m2v_V_{t}{n};\n" for t in ("char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "float", "half")
                      for n in (2, 3, 4, 8, 16))
VEC_DECL = re.compile(r"\b(u?char|u?short|u?int|u?long|float|half|bool)([234]|8|16)(\s+)\((\s*[&*])")


def norm_decls(text):
    """`uint4 (&x)[N]` / `uint4 (*p)` declarators collide with the vector constructor macros (uint4(...)): use a typedef alias.
    The alias is __generic-qualified: member arrays of vectors are __generic, and an unqualified or __private alias can
    neither bind a non-const reference to them nor convert const bindings from them."""
    return VEC_DECL.sub(lambda m: f"m2v_V_{m.group(1)}{m.group(2)}{m.group(3)}({m.group(4)}", text)


CONST_MEMBER_DECL = re.compile(r"\bstatic\s+const\s+constant\s+(\w+)\s+(\w+)\s*;")
IDENTITY_DECL = re.compile(r"\bstatic\s+constant\s+constexpr\s+(\w+)\s+identity\s*=\s*(.*?);", re.S)
OP_IDENTITY = re.compile(r"\bOp::identity\b(?!\s*\()")
SHARED_OPERAND = re.compile(r"\? shared\[")


def uzu_compat(text):
    """Accommodate Metal spellings that C++ for OpenCL rejects outright (uzu sources are fixed):
    - a static constant class member declared without an initializer and defined constexpr at namespace scope
      (Logit::LOWEST): OpenCL requires constant-address-space variables to be initialized at the declaration, and the
      in-class declaration of a self-typed member cannot carry one; emitting the value as initialized data also leaves
      a StorageBuffer initializer that spirv-val rejects. Turn the pair into a constexpr static member function: every
      read becomes a compile-time immediate and nothing is stored.
    - constexpr identity members of the reduce helpers (`static constant constexpr T identity = ...`, including
      SimdReduceMaxLogit::identity = Logit::LOWEST): a constant-address-space class object cannot be initialized or
      copied through the implicitly generated, unqualified constructors, and a constant-qualified class lvalue cannot
      be cast to a plain rvalue either. Turn the definitions into constexpr static member functions returning the
      initializer expression; the values still fold to immediates.
    - the reduce ternary `? shared[i] : Op::identity()` for class-element types: class operands in different address
      spaces have no composite type in C++ for OpenCL (builtins take the lvalue-to-rvalue path). Cast the threadgroup
      operand to a plain value_type rvalue; for builtin elements that is the conversion the conditional already made.
    (The softmax sink-seed conditional and construction through aliases of builtin vector types, accommodated here in
    an earlier round, compile as-is on current main and are no longer rewritten.)"""
    m = CONST_MEMBER_DECL.search(text)
    if m:
        typ, name = m.group(1), m.group(2)
        defm = re.search(r"constexpr\s+constant\s+%s\s+%s::%s\s*\{(.*?)\};" % (typ, typ, name), text, re.S)
        if defm:
            text = text.replace(m.group(0), "static constexpr %s %s();" % (typ, name), 1)
            text = text.replace(defm.group(0), "constexpr %s %s::%s() { return {%s}; }" % (typ, typ, name, defm.group(1)), 1)
            text = re.sub(r"\b%s::%s\b(?!\s*\()" % (typ, name), "%s::%s()" % (typ, name), text)
    text = IDENTITY_DECL.sub(lambda m: "static constexpr %s identity() { return %s; }" % (m.group(1), m.group(2)), text)
    text = OP_IDENTITY.sub("Op::identity()", text)
    text = SHARED_OPERAND.sub("? (typename Op::value_type)shared[", text)
    return text


VEC_CTOR_CAST = re.compile(r"\bvec<\s*[A-Za-z_]\w*\s*,\s*\d+\w*\s*>\s*\(")
VEC_ALIAS_DECL = re.compile(r"\busing\s+(\w+)\s*=\s*vec<")
STATIC_VEC_CAST = re.compile(r"\bstatic_cast<((?:float|half|bfloat|char|uchar|short|ushort|int|uint|long|ulong|bool)(?:2|3|4|8|16)|vec<\s*[A-Za-z_]\w*\s*,\s*\d+\w*\s*)>")


def vec_ctor_calls(text):
    """Metal's functional-cast vector construction converts elementwise when the element counts match (float4 <-> a
    bfloat vector narrows round-to-nearest-even); C++ for OpenCL only accepts the same-total-size bitcast and the
    single-scalar splat. Route every vector-typed functional cast, static_cast and vec-alias constructor through the
    shim's m2v::mk (the helper behind the float4(...) macros: splat from a scalar, __builtin_convertvector between
    same-length vectors, element list otherwise), which is exactly Metal's semantics.
    - `vec<T, N>(x)` spellings: rewritten outright (the alias cannot carry constructors).
    - `NAME(x)` for aliases declared as `using NAME = vec<...>` in the same text.
    - `NAME<T>(x, y)` for alias templates (`template <typename T> using frag = vec<T, 8>;`), also behind a namespace
      (`tfp::frag<bfloat>(lo, hi)`): Apple's vec is a class with constructors, this alias names a vector without any.
      Only a call with two arguments or more: `frag<float>(0)` is a cast that clang takes as it is.
    - `static_cast<floatN>(x)` / `static_cast<vec<...> >(x)` / alias static_casts (single argument by construction).
    A `vec<...>(` preceded by the `operator` keyword is a conversion-operator DECLARATION (MLX's complex.h
    `operator vec<T, 2>() const`), not a call; rewriting it would make the declaration ill-formed, so it stays."""
    names = set(VEC_ALIAS_DECL.findall(text))

    def ctor(m):
        return m.group(0) if text[:m.start()].rstrip().endswith("operator") \
            else "m2v::mk<" + m.group(0).rstrip().rstrip("(") + " >("
    text = VEC_CTOR_CAST.sub(ctor, text)
    for n in sorted(names):
        text = re.sub(r"\b%s\(" % n, lambda m, n=n: m.group(0) if text[:m.start()].rstrip().endswith("operator")
                      else "m2v::mk<%s>(" % n, text)
        text = alias_template_ctor_calls(text, n)
    text = STATIC_VEC_CAST.sub(lambda m: "m2v::mk<" + m.group(1) + ">", text)
    return text


def argument_count(args):
    """How many arguments the text between a call's parentheses holds: its commas outside (), [] and {}, plus one. `<` is not read as a
    bracket, since an argument may compare (`(r0 < rows) ? a : b`); so a comma between template arguments counts as well, and
    `f(g<int, 2>())` reads as two. Empty text is no argument."""
    depth = count = 0
    for ch in args:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
    return count + 1 if args.strip() else 0


def alias_template_ctor_calls(text, name):
    """`NAME<args>(x, y)` and `ns::NAME<args>(x, y)` -> `m2v::mk<NAME<args> >(x, y)` for one alias template of a vector. The template
    arguments are read to their closing `>`; a name that is not followed by `<args>(` is a type in a declaration and stays.

    Only a parenthesis that holds two arguments or more is a constructor call. One argument is a cast, which clang takes for a scalar;
    the kernels that compile today have many (`frag<float>(0)`), and their text must not change. One name in parentheses is also what a
    declarator looks like (`thread frag<float> (&acc)[TM][2]`, a parameter of TensorFold's NAX helpers), and none is a conversion
    operator (`operator frag<T>() const`). A call the pass has routed is not read again: `mk<NAME<args> >(` has the `>` in between."""
    out, pos = [], 0
    for m in re.finditer(r"(?:\b[A-Za-z_]\w*\s*::\s*)*\b%s\s*<" % re.escape(name), text):
        if m.start() < pos:
            continue
        gt = balanced(text, m.end() - 1, "<", ">")
        if gt < 0 or re.search(r"[;{}()]", text[m.end():gt]):   # not template arguments: `a < b` with this name on the left
            continue
        paren = re.match(r"\s*\(", text[gt + 1:])
        close = balanced(text, gt + paren.end()) if paren else -1
        if close < 0 or argument_count(text[gt + 1 + paren.end():close]) < 2:
            continue
        out.append(text[pos:m.start()] + "m2v::mk<" + text[m.start():gt + 1] + " >(")
        pos = gt + 1 + paren.end()
    out.append(text[pos:])
    return "".join(out)


IDENTITY_DEDUC = re.compile(r"\bthread (\w+)\s*\*\s*(\w+)\s*,\s*const \1 (\w+)([,)])")


def identity_deduction(text):
    """`thread T* out, const T identity` in one parameter list (uzu's fragment row_reduce): the thread macro is empty,
    so the array argument decays to a private-qualified pointer and deduces T = __private AccumType, while the scalar
    identity (-INFINITY) deduces plain T - no consistent deduction, no matching member function. Wrap the scalar
    parameter in a non-deduced alias: T comes from the pointer alone and the scalar argument converts, as Metal's
    thread-qualified pointer parameter does."""
    return IDENTITY_DEDUC.sub(r"thread \1* \2, const typename metal::no_deduce<\1>::type \3\4", text)


WRAPPED_DEDUC = re.compile(r"(\bdevice \w+<(\w+)>\s*\*\s*\w+\s*,\s*)thread \2\s*\*")


def wrapped_deduction(text):
    """`device mlx_atomic<T>* object, thread T* expected` (MLX's atomic.h): the same conflict as in identity_deduction, but here the first
    parameter gives the plain T, so the thread pointer is the one that must not take part."""
    return WRAPPED_DEDUC.sub(r"\1thread typename metal::no_deduce<\2>::type*", text)


VEC_PAREN_DECL = re.compile(r"(?m)^([ \t]*(?:const )?)((?:bool|u?char|u?short|u?int|u?long|half|bfloat|float)[234]) (\w+)(\((?:[^();]|\([^();]*\))*\));")
# `a * b` could be either; it counts as a product unless `a` is a type OpenCL knows
DECLARED_PARAMETER = re.compile(r"(?:const|thread|device|constant|threadgroup|(?:bool|u?char|u?short|u?int|u?long|half|bfloat|float)\d*)\b(?!\s*\().*|\w+(?:<[\w, ]+>)?\s+\w+.*")


def vec_declarations(text):
    """`short2 offset(a, b);` -> `short2 offset = short2(a, b);`. OpenCL's vectors have no constructor to call, so clang reads the list as
    the initializer of one scalar. A function declaration (`float2 f(float x);`) stays. The same for an alias template of a vector:
    `const tfp::frag<bfloat> b0(lo, hi);` -> `const tfp::frag<bfloat> b0 = tfp::frag<bfloat>(lo, hi);`, which vec_ctor_calls then
    routes through m2v::mk."""
    def rewrite(m):
        args = re.split(r",(?![^()]*\))", m[4][1:-1])
        if not m[4][1:-1].strip() or any(DECLARED_PARAMETER.fullmatch(a.strip()) for a in args):
            return m[0]
        return f"{m[1]}{m[2]} {m[3]} = {m[2]}{m[4]};"
    text = VEC_PAREN_DECL.sub(rewrite, text)
    for n in sorted(set(VEC_ALIAS_DECL.findall(text))):
        decl = re.compile(r"(?m)^([ \t]*(?:const )?)((?:[A-Za-z_]\w*::)*%s<[\w:, ]*>) (\w+)(\((?:[^();]|\([^();]*\))*\));" % re.escape(n))
        # one argument is an initializer that clang takes as it is (`frag<float> s(0.0f);`)
        text = decl.sub(lambda m: rewrite(m) if argument_count(m[4][1:-1]) >= 2 else m[0], text)
    return text


PROGRAM_CONST_CLASS = re.compile(r"(?m)^constant constexpr ([A-Za-z_]\w*) ([A-Za-z_]\w*) = (\{.*?\});")
BUILTIN_TYPES = {"char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "float", "half", "bfloat", "bool",
                 "size_t", "ptrdiff_t"}


FUNCTION_CONSTANT_UNINIT = re.compile(r"\bconstant\s+([\w:]+)\s+(\w+)\s*(\[\[\s*function_constant\s*\([^)]*\)\s*\]\])\s*;")
DOT_DEF = re.compile(r"\b(static\s+inline\s+[\w:\s]+?)\bdot(\s*\()")


def function_constant_defaults(text):
    """Metal lets a `[[function_constant(N)]]` program-scope constant omit the initializer (the type's zero is the
    default; ggml's kernels do); OpenCL requires one. Give the declaration Metal's default, index untouched."""
    zero = {"bool": "false", "float": "0.0f", "half": "0.0h", "bfloat": "0.0h"}
    return FUNCTION_CONSTANT_UNINIT.sub(
        lambda m: "constant %s %s %s = %s;" % (m.group(1), m.group(2), m.group(3), zero.get(m.group(1), "0")),
        text)


def builtin_collisions(text):
    """A source-defined `static inline float dot(float, float)` (Metal has no scalar dot; ggml's common.h defines one)
    redeclares OpenCL's non-static builtin of the same signature, which C++ for OpenCL refuses. Rename the definition
    only: its call sites then bind the builtin, which for scalars is exactly x*y, and vector dot calls are untouched."""
    return DOT_DEF.sub(lambda m: m.group(1) + "m2v_dot" + m.group(2), text)


FLOAT_LITERAL = re.compile(r'"(?:\\.|[^"\\\n])*"|(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|'
                           r"0[xX][0-9a-fA-F]*\.?[0-9a-fA-F]*[pP][+-]?\d+)(?![\w.])")


def float_literals(text):
    """A floating literal without a suffix is a float in Metal, which has no double, and a double in C++ for OpenCL: `x * 0.1`
    would be a double product, rounded to float afterwards. Give it the suffix. Clang's -cl-single-precision-constant is not
    enough: it is an implicit cast, and instantiating a template drops it."""
    return FLOAT_LITERAL.sub(lambda m: m.group(1) + "f" if m.group(1) else m.group(0), text)


BFLOAT_LITERAL = re.compile(r'"(?:\\.|[^"\\\n])*"|(?<![\w.])(?:(\d+)\.(\d*)|\.(\d+)|(\d+)(?=[eE]))(?:[eE]([+-]?\d+))?bf(?![\w.])')


def bfloat_bits(value):
    """The bfloat nearest to a rational number that is not negative, ties to even, as its 16 bits. A bfloat is the upper half of a
    float: 8 exponent bits, 7 fraction bits."""
    if value == 0:
        return 0
    e = value.numerator.bit_length() - value.denominator.bit_length()   # floor(log2(value)), or one more
    if fractions.Fraction(2) ** e > value:
        e -= 1
    scaled = value / fractions.Fraction(2) ** (max(e, -126) - 7)   # in units of the last fraction bit; a subnormal's unit is fixed
    m = round(scaled)   # Python rounds a Fraction half to even
    bits = m if e < -126 else ((e + 127) << 7) + (m - 128)   # m of 256 carries into the exponent, m of 128 is the first normal
    return min(bits, 0x7F80)   # past the largest number: infinity


def bfloat_literals(text):
    """`0.0bf`, Metal's literal of type bfloat. clang has no such suffix. The value is rounded here, once, from the decimal digits: through
    a float literal it would be rounded twice, and `1.0039063bf` would become 1.0 (the float nearest to it is the tie between two
    bfloats). The literal becomes its bits, read by the shim's numeric_limits<bfloat>::from_bits, which is constexpr."""
    def repl(m):
        if m.group(0)[0] == '"':
            return m.group(0)
        whole, frac = (m.group(1), m.group(2)) if m.group(1) is not None else ("0", m.group(3)) if m.group(3) is not None else (m.group(4), "")
        value = fractions.Fraction(int(whole + frac), 10 ** len(frac)) * fractions.Fraction(10) ** int(m.group(5) or 0)
        return "metal::numeric_limits<metal::bfloat>::from_bits(0x%04X)" % bfloat_bits(value)
    return BFLOAT_LITERAL.sub(repl, text)


# `constant` already implies const in Metal; `const constant char*` says it twice and stays as it is.
CONSTANT_CHAR_PTR = re.compile(r"(?<!const )\bconstant\s+char(\s*\*)")
NARROW_CAST = re.compile(r"\bstatic_cast<\s*(bfloat16_t|bfloat|float16_t|half)\s*>\s*\(")
# `template <typename U, typename T> inline U cast_to(T val) { return static_cast<U>(val); }`: the types are not spelled at the cast.
CAST_HELPER = re.compile(r"(\btemplate\s*<\s*typename\s+(\w+)\s*,\s*typename\s+(\w+)\s*>\s*inline\s+\2\s+\w+\s*\(\s*\3\s+(\w+)\s*\)\s*\{"
                         r"\s*return\s+)static_cast<\s*\2\s*>(\s*\(\s*\4\s*\)\s*;\s*\})")
BRACED_LOC = re.compile(r"\b(elem_to_loc(?:_\d_nd)?\s*(?:<[^<>]*>)?\s*\(\s*)\{([^{}]*)\}")


def mlx_elementwise_spellings(text):
    """Three Metal spellings C++ for OpenCL does not accept, all met in MLX's elementwise kernels:
    - a `constant char*` points to const, so it takes a string literal (MLX's os_log constructor and log calls). Clang's
      __constant does not imply const; spell it.
    - half and bfloat convert to each other. Clang refuses the cast in either direction; metal::m2v_to_bfloat and
      m2v_to_half go through float, which holds both exactly, so the value is rounded once.
    - a braced list initializes a vector parameter: elem_to_loc({N * index.x, index.y, index.z}, ...). An OpenCL vector
      parameter takes no list; these helpers' only list-shaped argument is the uint3 position, so name it."""
    text = CONSTANT_CHAR_PTR.sub(r"constant const char\1", text)
    text = BRACED_LOC.sub(r"\1uint3(\2)", text)
    text = CAST_HELPER.sub(r"\1metal::m2v_cast<\2>\5", text)
    return NARROW_CAST.sub(lambda m: "metal::m2v_to_%s(" % ("bfloat" if m.group(1).startswith("bfloat") else "half"), text)


def program_const_values(text):
    """A program-scope `constant constexpr Struct NAME = {...};` (TensorFold's sampling constants) cannot be passed by
    value: the class copy constructor takes an unqualified reference and a __constant lvalue cannot bind to it. Turn
    the declaration into a constexpr-like accessor function and route the name through a macro: every use sees a fresh
    return-value prvalue (a braced-init operand of a conditional would materialize with an explicit address space and
    refuse to unify with the plain class type on the other side). Scalar and vector program constants copy without a
    constructor and stay as they are."""
    def repl(m):
        if m.group(1) in BUILTIN_TYPES:
            return m.group(0)
        return ("inline %s m2v_%s() { return %s %s; }\n#define %s m2v_%s()" %
                (m.group(1), m.group(2), m.group(1), m.group(3), m.group(2), m.group(2)))
    return PROGRAM_CONST_CLASS.sub(repl, text)


def class_conditional_operands(text):
    """A conditional whose first operand is a const class lvalue has no composite type in C++ for OpenCL: the prvalue
    operand carries no address space, and `const __private Mark` vs `Mark` do not unify for class types (builtins take
    the lvalue-to-rvalue path, classes do not). Spell the conversion out - an explicit copy of the lvalue."""
    structs = set(re.findall(r"\b(?:struct|class)\s+(\w+)", text))
    for t, n in sorted(set(re.findall(r"\bconst\s+(\w+)\s+(\w+)\s*=", text))):
        if t in structs and re.search(r"\? %s :" % re.escape(n), text):
            text = re.sub(r"\? %s :" % re.escape(n), "? %s(%s) :" % (t, n), text)
    return text


def split_decl(decl):
    """'const device T* input' -> (type, name, dims)."""
    m = re.match(r"^(.*?)(\w+)\s*((?:\[[^\]]*\]\s*)*)$", decl.strip(), re.S)
    if not m:
        return decl, "", ""
    return m.group(1).strip(), m.group(2), m.group(3).strip()


POD_TYPE = re.compile(r"(?:bool|u?char|u?short|u?int|u?long|half|float|bfloat|size_t|ptrdiff_t|u?int(?:8|16|32|64)_t|"
                      r"(?:u?char|u?short|u?int|u?long|float|half|bfloat)(?:[234]|8|16))")


class Param:
    pass


def classify(raw, tg_counter, grp_counter, thr_counter, ax_counter):
    p = Param()
    decl, attrs = take_attrs(raw)
    atags, attrs = annotate_tags(attrs)
    tags = atags
    # Metal 3.2 `coherent(device)`: part of no OpenCL type, so it leaves the declaration here and comes back as a
    # decoration of the buffer in the module (process_once, spv_coherent.py)
    coherent = re.findall(r"\bcoherent\s*\(\s*(\w+)\s*\)", decl)
    if coherent:
        decl = re.sub(r"\bcoherent\s*\(\s*\w+\s*\)", " ", decl).strip()
        tags = dict(tags, coherent=sorted(set(coherent)))
    p.raw, p.attrs, p.tags = raw, attrs, tags
    p.type, p.name, p.dims = split_decl(decl)
    p.decl = decl
    p.kind = None
    attr_names = [re.match(r"\w+", a).group(0) if re.match(r"\w+", a) else "" for a in attrs]
    p.init = None
    p.alias = None
    p.kernel_decl = None
    p.call = p.name
    p.elems = 0
    t = re.sub(r"\b(const|volatile)\b", "", p.type).strip()
    p.base = t
    if p.type.strip() == "ThreadContext" or p.type.strip().endswith("ThreadContext"):
        p.kind = "builtin"
        p.init = (f"ThreadContext {p.name}; {p.name}.simd_lane_id = get_sub_group_local_id(); "
                  f"{p.name}.simdgroup_index = get_sub_group_id(); {p.name}.simdgroup_size = get_sub_group_size(); "
                  f"{p.name}.simdgroups_per_threadgroup = get_num_sub_groups(); "
                  f"{p.name}.threadgroup_position = uint3(get_group_id(0), get_group_id(1), get_group_id(2)); "
                  f"{p.name}.threadgroup_size = uint3(get_local_size(0), get_local_size(1), get_local_size(2)); "
                  f"{p.name}.threadgroup_count = uint3(get_num_groups(0), get_num_groups(1), get_num_groups(2)); "
                  f"{p.name}.grid_size = uint3(get_global_size(0), get_global_size(1), get_global_size(2));")
        return p
    for a in attr_names:
        if a in THREAD_ATTRS:
            fn = THREAD_ATTRS[a]
            vec = re.match(r"^(u?int|u?short|u?long)(\d)$", t)
            if vec:
                n = int(vec.group(2))
                comps = ", ".join(f"({vec.group(1)}){fn}({k})" for k in range(n))
                p.init = f"{t} {p.name} = {t}({comps});"
            else:
                p.init = f"{t} {p.name} = ({t}){fn}(0);"
            p.kind = "builtin"
            return p
        if a in SCALAR_ATTRS:
            p.init = f"{t} {p.name} = ({t}){SCALAR_ATTRS[a]};"
            p.kind = "builtin"
            return p
    for tag, fn in (("AXIS", "get_global_id"), ("GROUPS", "get_group_id"), ("THREADS", "get_local_id")):
        if tag in tags:
            ctr = {"AXIS": ax_counter, "GROUPS": grp_counter, "THREADS": thr_counter}[tag]
            idx = ctr[0]
            ctr[0] += 1
            p.init = f"{t} {p.name} = ({t}){fn}({min(idx, 2)});"
            p.kind = "builtin"
            return p
    if "threadgroup" in p.type:
        p.kind = "local"
        if p.dims:
            p.init = f"{p.decl};"
        elif "&" in p.type:
            elem = re.sub(r"\bthreadgroup\b|&|\bconst\b", "", p.type).strip()
            p.init = f"threadgroup {elem} {p.name}_m2v_storage; threadgroup {elem}& {p.name} = {p.name}_m2v_storage;"
        else:
            idx = tg_counter[0]
            tg_counter[0] += 1
            elem = re.sub(r"\bthreadgroup\b|\*|\bconst\b", "", p.type).strip() or "float"
            p.init = f"threadgroup {elem} {p.name}_m2v_storage[4096]; threadgroup {elem}* {p.name} = {p.name}_m2v_storage;"
        return p
    if "&" in p.type:
        base = p.type.replace("&", "").strip()
        p.kind = "ref"
        p.kernel_decl = f"{base}* {p.name}_m2v_p"
        p.alias = f"{p.type} {p.name} = *{p.name}_m2v_p;"
        p.call = p.name
        if not re.search(r"\b(device|constant)\b", base):
            p.kernel_decl = f"constant {base}* {p.name}_m2v_p"
        return p
    if "*" in p.type:
        p.kind = "buffer"
        p.kernel_decl = p.decl
        if not re.search(r"\b(device|constant|threadgroup)\b", p.type):
            p.kernel_decl = "device " + p.decl
        return p
    if p.dims:
        p.kind = "buffer"
        base = re.sub(r"\bconst\b", "", p.type).strip()
        p.kernel_decl = (base if re.search(r"\b(device|constant)\b", base) else "constant " + base) + "* " + p.name
        p.call = p.name
        return p
    if re.fullmatch(r"(const\s+)?bool", p.type.strip()):
        p.kind = "pod"
        p.kernel_decl = f"uint {p.name}_m2v_u"
        p.call = p.name
        p.alias = f"const bool {p.name} = ({p.name}_m2v_u != 0u);"
        return p
    p.kind = "pod"
    if not POD_TYPE.fullmatch(re.sub(r"\bconst\b", "", p.type).strip()):
        # a struct (or enum) by value is not a legal kernel argument: pass a pointer to constant memory and copy it in the body
        base = re.sub(r"\bconst\b", "", p.type).strip()
        p.kind = "ref"
        p.kernel_decl = f"constant {base}* {p.name}_m2v_p"
        p.call = p.name
        p.alias = f"{base} {p.name}; __builtin_memcpy(&{p.name}, {p.name}_m2v_p, sizeof({base}));"
        return p
    p.kernel_decl = re.sub(r"\bconst\b", "", p.type).strip() + " " + p.name
    return p


def template_header_before(text, pos):
    """If the text just before pos (whitespace skipped) ends a `template <...>` header, return (start, inner) else None."""
    j = pos - 1
    while j >= 0 and text[j] in " \t\r\n":
        j -= 1
    if j < 0 or text[j] != ">":
        return None
    depth = 0
    k = j
    while k >= 0:
        if text[k] == ">":
            depth += 1
        elif text[k] == "<":
            depth -= 1
            if depth == 0:
                break
        k -= 1
    if k < 0:
        return None
    m = re.search(r"\btemplate\s*$", text[:k])
    if not m:
        return None
    return m.start(), text[k + 1:j]


def tparam_names(inner):
    names = []
    for p in split_top(inner):
        p = re.sub(r"=.*$", "", p.strip())
        m = re.search(r"(\w+)\s*$", p)
        if m:
            names.append(m.group(1))
            continue
        # function-pointer template param (e.g. `void (*dequantize_func)(device const block_q *, short, thread SA_4x4 &)`):
        # the trailing word of the param is the last type identifier, not the declarator. Without the body subst missing
        # the name, ggml's mul_mm / mul_mv_mma / fa_aux instantiations fail on `use of undeclared identifier 'name'`.
        m = re.search(r"\(\s*\*\s*(\w+)\s*\)\s*\(", p)
        names.append(m.group(1) if m else p)
    return names


TPARAM_DEFAULT = re.compile(r"(\S.*?)\s+(\w+)\s*=(?!=)\s*(.+)$", re.DOTALL)


def bind_targs(inner, targs):
    """{template parameter: argument text}. A parameter past the last given argument takes its own default, as in C++, with
    the parameters before it filled in: MLX instantiates `template <..., int N = 1, typename IdxT = int64_t>` kernels with
    three arguments. An unnamed parameter (`typename = void`) binds nothing."""
    args = split_top(targs)
    unnamed = BUILTIN_TYPES | {"typename", "class"}  # tparam_names has nothing better to call these
    vals = {n: a for n, a in zip(tparam_names(inner), args) if n not in unnamed}
    for p in split_top(inner)[len(args):]:
        m = TPARAM_DEFAULT.match(p.strip())
        if not m or m.group(2) in unnamed:
            continue
        value = subst(m.group(3).strip(), vals)
        is_type = re.search(r"\b(typename|class)$", m.group(1))
        if not is_type and re.search(r"[-+*/%|&^?<>=!~]", re.sub(r"<[^<>]*>", "", value)):
            value = f"({value})"  # the text lands inside larger expressions
        vals[m.group(2)] = value
    return vals


HOST_RE = re.compile(r"\btemplate\s*\[\[\s*host_name\s*\(\s*((?:\"[^\"]*\"\s*)+)\)\s*\]\]\s*(?:\[\[\s*kernel\s*\]\]|\bkernel\b)\s*"
                     r"(?:decltype\s*\(\s*(\w+)\s*<|void\s+(\w+)\s*<|(\w+)\s+(\w+)\s*<)")


DSL_KERNEL_RE = re.compile(r'\[\[\s*clang::annotate\(\s*""\s*,\s*"dsl\.kernel"\s*\)\s*\]\]\s*void\s+(\w+)\s*\(')


def attr_run_start(text, pos):
    """Start of the contiguous run of [[...]] attribute groups that ends just before pos."""
    while True:
        j = pos - 1
        while j >= 0 and text[j] in " \t\r\n":
            j -= 1
        if j >= 1 and text[j] == "]" and text[j - 1] == "]":
            k = text.rfind("[[", 0, j)
            if k < 0:
                return pos
            pos = k
        else:
            return pos


def find_entries(text):
    """Entry points of one file (comments blanked): dicts with name, style, params, head, body span, template info, instantiations."""
    entries = []
    pats = [(re.compile(r"(\[\[\s*kernel\b[^\]]*\]\]|\bkernel\b)\s*(?:\[\[[^\]]*\]\]\s*)*void\s+(\w+)\s*\("), "attr", 2),
            (DSL_KERNEL_RE, "dsl", 1)]
    for rx, style, gi in pats:
        for m in rx.finditer(text):
            close = balanced(text, m.end() - 1)
            if close < 0:
                continue
            j = close + 1
            while j < len(text) and (text[j] in " \t\r\n" or text.startswith("const", j)):
                j += 5 if text.startswith("const", j) else 1
            if j >= len(text) or text[j] != "{":
                continue  # a declaration or an explicit instantiation, not a definition
            bend = balanced(text, j, "{", "}")
            run = attr_run_start(text, m.start())
            th = template_header_before(text, run)
            variants = {}
            if style == "dsl":
                for am in re.finditer(r'\[\[\s*clang::annotate\(\s*""\s*,\s*"dsl\.variants"\s*,\s*"([^"]*)"\s*,\s*"((?:[^"\\\\]|\\\\.)*)"\s*\)\s*\]\]', text[run:m.start()]):
                    variants[am.group(1)] = split_top(am.group(2))
            entries.append({"style": style, "name": m.group(gi), "head": (m.start(), close + 1), "params": text[m.end():close],
                            "body": (j, bend), "tmpl": th, "inst": [], "close_paren": close, "variants": variants})
    byname = {}
    for e in entries:
        byname.setdefault(e["name"], []).append(e)
    for m in HOST_RE.finditer(text):
        name = m.group(2) or m.group(3) or m.group(5)
        lt = m.end() - 1
        gt = balanced(text, lt, "<", ">")
        end = text.find(";", gt)
        for e in byname.get(name, []):
            e["inst"].append({"host": "".join(re.findall(r'"([^"]*)"', m.group(1))), "args": text[lt + 1:gt], "span": (m.start(), end + 1)})
    return entries


def variant_sets(entry, text):
    """-> list of (kernel name, template args text or '', error)."""
    th = entry["tmpl"]
    names = tparam_names(th[1]) if th else []
    if entry["style"] == "attr":
        if not names:
            return [(entry["name"], "", None)]
        if not entry["inst"]:
            return [(entry["name"], "", "template kernel without host_name instantiation")]
        return [(i["host"], i["args"], None) for i in entry["inst"]]
    if not names:
        return [(entry["name"], "", None)]
    var = entry["variants"]
    cons = dsl_constraints(text)
    out = []
    for tag, pick in (("v0", 0), ("v1", -1)):
        vals = []
        for n in names:
            vs = var.get(n)
            if not vs:
                return [(entry["name"], "", f"template parameter {n} has no VARIANTS")]
            vals.append(vs[pick])
        if cons:
            vals = repair_vals(names, var, cons, vals, pick)
        out.append((entry["name"] + "_" + tag, ", ".join(vals), None))
    if out[0][1] == out[1][1]:
        out = out[:1]
    return out


# Metal 4 tensor ops (dextents, tensor<, mpp::): the mpp shim emulates some of them, so presence in the source is not a
# refusal: an entry is refused only when it fails and its first diagnostic names one of the constructs (diagnostics name
# the bare type or namespace, source spans the call-like forms).
M4_OPS = (("dextents", r"\bdextents\b"), ("tensor<", r"\btensor\s*<"), ("mpp::", r"\bmpp\s*::"))
M4_ERR_OPS = (("dextents", r"\bdextents\b"), ("tensor", r"\btensor\b"), ("mpp::", r"\bmpp\s*::"))


def m4_construct(blanked, entry):
    """The first Metal 4 tensor-op construct the entry itself uses (template head, parameters, body, instantiations), or None."""
    s = entry["tmpl"][0] if entry["tmpl"] else entry["head"][0]
    e = max([entry["body"][1]] + [i["span"][1] for i in entry["inst"]])
    for name, rx in M4_OPS:
        if re.search(rx, blanked[s:e]):
            return name
    return None


def refused_row(row, construct):
    """A failure reclassified as a refusal: the entry needs a Metal 4 tensor-op lowering this pipeline does not provide, so the row is not a bug."""
    r = dict(row)
    r.update({"parse": "refused", "ir": "", "spv": "", "val": "", "kernel": "", "args": [],
              "error": f"refused: Metal 4 tensor ops ({construct}) are not translatable to G13",
              "features": ["refused:" + construct]})
    r.pop("detail", None)
    r.pop("tag", None)
    r.pop("primary", None)
    return r


def dsl_constraints(text):
    """uzu CONSTRAINT(...) expressions (comments blanked): [[clang::annotate("", "dsl.constraint", EXPR)]]."""
    return [m2.group(1).replace('\\"', '"') for m2 in
            re.finditer(r'\[\[\s*clang::annotate\(\s*""\s*,\s*"dsl\.constraint"\s*,\s*"((?:[^"\\]|\\.)*)"\s*\)\s*\]\]', text)]


def constraint_ok(expr, vals):
    """Evaluate one CONSTRAINT expression against {param: token}; anything unevaluable counts as satisfied."""
    s = " " + expr + " "
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\b(\w+)::(\w+)", r"'\1::\2'", s)
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    for k, v in vals.items():
        s = re.sub(r"\b" + re.escape(k) + r"\b", repr(v), s)

    def unquote(m):
        g = m.group(1)
        return g if g.isdigit() or g in ("True", "False") else "'" + g + "'"

    s = re.sub(r"'(\w+)'", unquote, s)
    try:
        env = {}
        exec("result = " + s, {"__builtins__": {}}, env)
    except Exception:
        return True  # a name outside the VARIANTS lists (a DSL constant): treat the constraint as satisfied
    return bool(env["result"])


def repair_vals(names, var, cons, vals, pick):
    """The first/last VARIANTS picks can violate the file's CONSTRAINT prunings (the real host never instantiates those
    tiles, the wrapper hits the static_asserts). Greedy repair: walk the violated constraints' parameters through their
    candidate values (the pick first, then the list order) until all constraints hold; give up unchanged if none helps."""
    pos = {n: i for i, n in enumerate(names)}
    vals = list(vals)
    pref = {n: [var[n][pick]] + [v for v in var[n] if v != var[n][pick]] for n in names}

    def bad(vs):
        return sum(0 if constraint_ok(c, dict(zip(names, vs))) else 1 for c in cons)

    best = bad(vals)
    for _ in range(4):
        if best == 0:
            break
        improved = False
        for c in cons:
            for n in names:
                if best == 0 or not re.search(r"\b" + re.escape(n) + r"\b", c):
                    continue
                for cand in pref[n]:
                    if cand == vals[pos[n]]:
                        continue
                    trial = list(vals)
                    trial[pos[n]] = cand
                    b = bad(trial)
                    if b < best:
                        vals, best, improved = trial, b, True
                        break
        if not improved:
            break
    return vals


def subst(s, vals):
    for k, v in vals.items():
        s = re.sub(r"\b" + re.escape(k) + r"\b", v, s)
    return s


# A declaration has no parenthesis outside its array bounds (a parameter list has); a bound may hold them: `part[(S - 1) * 8 * 32]`.
TG_DECL = re.compile(r"\bthreadgroup\b((?:[^;{}()=\[\]]|\[[^;{}=\[\]]*\])*?);")


def tg_decls(text):
    """Threadgroup declarations in comment-blanked text -> [(start, end, [(type, name, dims)])]."""
    out = []
    for m in TG_DECL.finditer(text):
        parts = split_top(" ".join(m.group(1).split()))
        t, name, dims = split_decl(parts[0])
        if not name:
            continue
        base = re.sub(r"[\s\*]+$", "", t)
        decls = [(t, name, dims)]
        for extra in parts[1:]:
            mm = re.match(r"^(\w+)\s*((?:\[[^\]]*\]\s*)*)$", extra.strip())
            if mm:
                decls.append((base, mm.group(1), mm.group(2)))
        out.append((m.start(), m.end(), decls))
    return out


def brace_depths(text):
    """Brace nesting depth at every offset of comment-blanked text (string and char literals skipped)."""
    dep = [0] * (len(text) + 1)
    d = i = 0
    while i < len(text):
        dep[i] = d
        c = text[i]
        if c in "\"'":
            q = c
            i += 1
            while i < len(text) and text[i] != q:
                i += 2 if text[i] == "\\" else 1
        elif c == "{":
            d += 1
        elif c == "}":
            d = max(0, d - 1)
        i += 1
    dep[len(text)] = d
    return dep


def hoist_threadgroup(text, entry):
    """Threadgroup declarations in the entry body -> members of a struct living in the wrapper kernel (a non-kernel function cannot
    declare __local variables). Returns (struct members [(type, name, dims)], edits [(start, end, replacement)])."""
    b0, b1 = entry["body"]
    members, edits, seen = [], [], {}
    for s, e, decls in tg_decls(text):
        if not b0 <= s < b1:
            continue
        repl = []
        for (ty, nm, dm) in decls:
            k = seen.get(nm, 0)
            seen[nm] = k + 1
            mem = nm if k == 0 else f"{nm}__{k}"
            members.append((ty, mem, dm))
            repl.append(f"auto& {nm} = m2v_tg.{mem};")
        edits.append((s, e, " ".join(repl)))
    return members, edits


def local_constants_in(dims, before):
    """Array dimensions with the names of `constexpr int n = ...;` locals declared in `before` replaced by their values: the hoisted
    declaration stands above them (MLX's col_reduce_small sizes its threadgroup array this way)."""
    consts = dict(re.findall(r"\bconstexpr (?:const )?(?:u?int|u?short|size_t|uint\d+_t|int\d+_t) (\w+) = ([^;{}]+);", before))
    for _ in range(len(consts)):
        dims, n = re.subn(r"(?<!\.)\b(%s)\b" % "|".join(map(re.escape, consts)), lambda m: f"({consts[m[1]]})", dims)
        if not n:
            break
    return dims


INT_TOKEN = re.compile(r"\s*(?:(\d+)[uU]?(?![\w.])|([-+*()]))")


def literal_product(expr):
    """The value of an expression written in decimal integer literals, `+`, `-`, `*` and parentheses, or None for any other text."""
    toks, pos = [], 0
    while expr[pos:].strip():
        m = INT_TOKEN.match(expr, pos)
        if not m or (m.group(1) and len(m.group(1)) > 1 and m.group(1)[0] == "0"):   # an octal literal is not read
            return None
        toks.append(int(m.group(1)) if m.group(1) else m.group(2))
        pos = m.end()
    toks.reverse()   # pop() takes the next token

    def atom():
        t = toks.pop() if toks else None
        if isinstance(t, int):
            return t
        if t in ("-", "+"):
            v = atom()
            return None if v is None else (-v if t == "-" else v)
        if t == "(":
            v = total()
            return v if v is not None and toks and toks.pop() == ")" else None
        return None

    def product():
        v = atom()
        while v is not None and toks and toks[-1] == "*":
            toks.pop()
            w = atom()
            v = None if w is None else v * w
        return v

    def total():
        v = product()
        while v is not None and toks and toks[-1] in ("+", "-"):
            op = toks.pop()
            w = product()
            v = None if w is None else (v + w if op == "+" else v - w)
        return v

    value = total()
    return None if toks else value


def no_empty_arrays(dims):
    """Array dimensions with a bound of zero made one. Metal accepts `threadgroup float part[(S - 1) * 8 * 32];` for S = 1, in a branch
    that S = 1 never takes; OpenCL has no array of no elements, also not in dead code. No index of the Metal array is valid, so
    nothing a valid kernel does reads or writes the one element. Only a bound that literal_product() reads is changed: a template
    argument is a literal by now, and any other bound is left to the compiler."""
    return re.sub(r"\[([^\[\]]*)\]", lambda m: "[1]" if literal_product(m.group(1)) == 0 else m.group(0), dims)


def hoist_threadgroups_inplace(body, taken):
    """Nested-scope threadgroup declarations in a generated kernel body -> declarations at the top of the kernel scope (OpenCL
    allows __local variables only in the outermost scope of a kernel; Metal allows them in any scope, one declaration being one
    array shared by every iteration of an enclosing loop, and hoisting keeps exactly that array). A name already used at kernel
    scope gets a __N suffix, and the original site keeps the old name through a reference."""
    blanked = blank_comments(body)
    dep = brace_depths(blanked)
    used = set(taken) | {nm for s, _e, ds in tg_decls(blanked) if dep[s] == 0 for _t, nm, _d in ds}
    edits, hoisted = [], []
    for s, e, decls in tg_decls(blanked):
        if dep[s] == 0:
            continue
        repl = []
        for (ty, nm, dm) in decls:
            k, unm = 0, nm
            while unm in used:
                k += 1
                unm = f"{nm}__{k}"
            used.add(unm)
            hoisted.append(f"threadgroup {ty} {unm}{no_empty_arrays(local_constants_in(dm, blanked[:s]))};")
            if unm != nm:
                repl.append(f"auto& {nm} = {unm};")
        edits.append((s, e, " ".join(repl)))
    if not hoisted:
        return body
    out, pos = [], 0
    for s, e, r in edits:
        out.append(body[pos:s])
        out.append(r)
        pos = e
    out.append(body[pos:])
    return "\n".join(hoisted) + "\n" + "".join(out)


def build_source(text0, blanked, entry, kname, targs, others=()):
    """-> (source text for the clang TU, wrapper source, params) or (None, None, params) when unsupported."""
    th = entry["tmpl"]
    names = tparam_names(th[1]) if th else []
    vals = bind_targs(th[1], targs) if th and targs else {}
    if entry["style"] == "attr":
        return build_inplace(text0, blanked, entry, kname, targs, others)
    members, tg_edits = hoist_threadgroup(blanked, entry)
    tgname = "M2V_TG_" + re.sub(r"\W", "_", kname)
    tg_ref = ""
    if members:
        targs_txt = ("<" + ", ".join(names) + ">") if names else ""
        tg_ref = f"__local {tgname}{targs_txt}& m2v_tg"
    tg = [0]
    grp, thr, ax = [0], [0], [0]
    params = [classify(subst(raw, vals), tg, grp, thr, ax) for raw in split_top(entry["params"])]
    for p in params:
        if p.kind == "unsupported":
            return None, None, params
    edits = list(tg_edits)
    for o in others:
        oth = o["tmpl"]
        edits.append((oth[0] if oth else o["head"][0], o["body"][1] + 1, ""))
        for i in o["inst"]:
            edits.append((i["span"][0], i["span"][1], ""))
    if entry["style"] == "attr":
        plist = []
        for raw in split_top(entry["params"]):
            decl, _ = take_attrs(raw)
            plist.append(decl)
        if tg_ref:
            plist.append(tg_ref)
        s, e = entry["head"]
        edits.append((s, e, f"static inline void {entry['name']}__m2v({', '.join(plist)})"))
        for i in entry["inst"]:
            edits.append((i["span"][0], i["span"][1], ""))
    else:
        if tg_ref:
            cp = entry["close_paren"]
            edits.append((cp, cp, ", " + tg_ref))
    if members:
        struct = (f"{th and 'template <' + th[1] + '> ' or ''}struct {tgname} {{\n" +
                  "".join(f"  {ty} {mem}{dm};\n" for ty, mem, dm in members) + "};\n")
        pos = th[0] if th else entry["head"][0]
        if entry["style"] == "dsl":
            pos = th[0] if th else entry["head"][0]
        edits.append((pos, pos, struct))
    out, pos = [], 0
    for s, e, repl in sorted(edits, key=lambda x: (x[0], x[1])):
        out.append(text0[pos:s])
        out.append(repl)
        pos = max(pos, e)
    out.append(text0[pos:])
    src = "".join(out)
    impl = entry["name"] + "__m2v" if entry["style"] == "attr" else entry["name"]
    kargs = [p.kernel_decl for p in params if p.kernel_decl]
    body = [p.alias for p in params if p.alias]
    if members:
        body.append(f"__local {tgname}{('<' + targs + '>') if targs else ''} m2v_tg;")
    body += [p.init for p in params if p.init and p.kind == "local"]
    body += [p.init for p in params if p.init and p.kind == "builtin"]
    call = [p.call for p in params if p.kind in ("buffer", "ref", "pod", "builtin", "local")]
    if members:
        call.append("m2v_tg")
    tpl = f"<{targs}>" if targs else ""
    wrapper = (f"__kernel void {kname}({', '.join(kargs)}) {{\n  " + "\n  ".join(body) + f"\n  {impl}{tpl}({', '.join(call)});\n}}\n")
    return src, wrapper, params


def build_inplace(text0, blanked, entry, kname, targs, others):
    """Attribute-style entry -> a real __kernel function (template arguments substituted textually; nested-scope threadgroup
    declarations move to kernel scope, which OpenCL requires). Returns (source, "", params) or (None, None, params)."""
    th = entry["tmpl"]
    vals = bind_targs(th[1], targs) if th and targs else {}
    tg, grp, thr, ax = [0], [0], [0], [0]
    params = [classify(subst(raw, vals), tg, grp, thr, ax) for raw in split_top(entry["params"])]
    for p in params:
        if p.kind == "unsupported":
            return None, None, params
    pre = [p.alias for p in params if p.alias]
    pre += [p.init for p in params if p.init and p.kind == "local"]
    pre += [p.init for p in params if p.init and p.kind == "builtin"]
    kargs = [p.kernel_decl for p in params if p.kernel_decl]
    b0, b1 = entry["body"]
    body = hoist_threadgroups_inplace(subst(text0[b0 + 1:b1], vals), [p.name for p in params])
    kern = f"__kernel void {kname}({', '.join(kargs)}) {{\n  " + "\n  ".join(pre) + "\n" + body + "}\n"
    own = th[0] if th else attr_run_start(text0, entry["head"][0])
    edits = [(own, b1 + 1, kern)]
    for i in entry["inst"]:
        edits.append((i["span"][0], i["span"][1], ""))
    tmpl_names = {o["name"] for o in others if o["tmpl"]} | ({entry["name"]} if th else set())
    for m in re.finditer(r"\btypedef\s+decltype\s*\(\s*(\w+)\s*<", text0):
        if m.group(1) in tmpl_names:  # the alias only carried the instantiation's kernel type; the
            lt = m.end() - 1          # concrete __kernel has the host name, so the decltype's
            gt = balanced(text0, lt, "<", ">")  # template reference would be undeclared now
            edits.append((m.start(), text0.find(";", gt) + 1, ""))
    for o in others:
        oth = o["tmpl"]
        st = oth[0] if oth else attr_run_start(text0, o["head"][0])
        edits.append((st, o["body"][1] + 1, ""))
        for i in o["inst"]:
            edits.append((i["span"][0], i["span"][1], ""))
    out, pos = [], 0
    for st, en, repl in sorted(edits, key=lambda x: (x[0], x[1])):
        if st < pos:
            continue
        out.append(text0[pos:st])
        out.append(repl)
        pos = en
    out.append(text0[pos:])
    return "".join(out), "", params


_STUB_DIR = tempfile.TemporaryDirectory(prefix="m2v-stubs-")  # empty stand-ins for the Metal system headers, removed at exit
STUB = pathlib.Path(_STUB_DIR.name)
for _n in [f.name for f in INC.iterdir() if f.name.startswith(("metal_", "simd"))] + ["metal_stdlib"]:
    (STUB / _n).write_text("")
(STUB / "MetalPerformancePrimitives").mkdir()
(STUB / "MetalPerformancePrimitives" / "MetalPerformancePrimitives.h").write_text("")
_PRE_CACHE = {}


def preprocess(path, include_dirs, defs):
    """clang -E -P with empty stand-ins for the Metal system headers: project includes and preprocessor conditionals are resolved,
    the Metal text (attributes, address spaces, kernel keywords) is left alone for the entry analysis."""
    key = (str(path), tuple(include_dirs), tuple(defs))
    if key in _PRE_CACHE:
        return _PRE_CACHE[key]
    # M2V_DEFS counts here too: a kernel behind `#if __METAL_VERSION__ >= 400` has no entry point without it
    cmd = [CLANG, "--target=spir", "-x", "cl", "-cl-std=clc++2021", "-E", "-P", "-w", "-cl-no-stdinc", "-I" + str(STUB), *M2V_DEFS, *defs,
           *[f"-I{x}" for x in include_dirs], str(path)]
    text = None
    for _ in range(8):
        rc, out, _t = sh(cmd)
        if rc == 0:
            text = out
            break
        miss = re.search(r"'((?:metal|simd)[\w/]*)(?:\.h)?' file not found", out)
        if not miss:
            break
        stub = STUB / miss.group(1)
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text("")
    if text is None:
        text = path.read_text(errors="replace")
    _PRE_CACHE[key] = text
    return text


def undeclared_macros(errs):
    """ALL_CAPS names the compiler reports as undeclared: host-injected macros (the Zig host passes them as -D). -> {name: kind}"""
    out = {}
    for ln in errs:
        m = re.search(r"use of undeclared identifier '([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)'", ln)
        if m:
            out[m.group(1)] = "value"
        m = re.search(r"unknown type name '([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)'", ln)
        if m:
            out[m.group(1)] = "type"
    return out


MACRO_DEFAULT = "64"


TF_DEFAULTS = {"TF_UNROLL": "4", "TF_COL": "4", "TF_GROUP": "64", "TF_OUT_T": "bfloat", "TF_D": "2048", "TF_TOPK": "8",
               "TF_SIMD_FRAGS": "4", "TF_FLOOR": "0", "TF_E": "64", "TF_BITS": "4", "TF_MAXR": "4", "TF_LOW": "0",
               "TF_GATHER_SCATTER": "0", "TF_GATHER": "0", "TF_SIMD_LAYOUT": "0", "TF_K": "64", "TF_ITERS": "4", "TF_HC_EPS_INT": "1000"}

# Host-injected symbols: the TensorFold host prepends a per-family preamble before the kernel text; the checkout carries the
# same code inline in sibling kernels (glm/kda_rows.metal, flashnext/*.metal, nax.h). When a parse fails because one of these
# symbols is missing, the group is injected before the kernel text and recorded in the row ("host_syms"). Definitions are
# verbatim host code (mma_16x32 stays out behind M2V_NAX_MPP: it needs the mpp tensor-op emulation).
HOST_SYMBOL_TRIGGERS = {
    "tf_frag": ("frag", "frag_home", "frag_get", "frag_get_in", "frag_put", "frag_put_in"),
    "tfq6_store": ("tfq6::store", "tfq6::k_loop6"),
    "tf_math": ("bsig", "bsilu", "fsig", "fsoftplus", "log1p_", "simd_topk", "simd_topk_all"),
    "kda_quad_dot": ("quad_dot",),
    "kda_sigmoid": ("mlx_sigmoid_precise",),
    "kda_sq_acc": ("sq_acc",),
    "fz_tile": ("fz_tile",),
}
HOST_SYMBOL_TEXT = {
    "kda_quad_dot": """
template <int BITS, int PER>
inline float quad_dot(device const bfloat* x, device const uint8_t* wb, float s, float bb);
template <>
inline float quad_dot<4, 32>(device const bfloat* x, device const uint8_t* wb, float s, float bb) {
  constexpr int PER = 32;
  float xt[PER];
  float sum = 0.0f;
  for (int i = 0; i < PER; i += 4) {
    const bfloat a = x[i], b = x[i + 1], c = x[i + 2], e = x[i + 3];
    sum += float(bfloat(float(bfloat(float(bfloat(float(a) + float(b))) + float(c))) + float(e)));
    xt[i] = float(a); xt[i + 1] = float(b) / 16.0f; xt[i + 2] = float(c) / 256.0f; xt[i + 3] = float(e) / 4096.0f;
  }
  device const uint16_t* ws = (device const uint16_t*)wb;
  float accum = 0.0f;
  for (int i = 0; i < PER / 4; i++)
    accum += xt[4 * i] * float(ws[i] & 0x000f) + xt[4 * i + 1] * float(ws[i] & 0x00f0) +
             xt[4 * i + 2] * float(ws[i] & 0x0f00) + xt[4 * i + 3] * float(ws[i] & 0xf000);
  float result = 0.0f;
  result += s * accum + sum * bb;
  return result;
}
template <>
inline float quad_dot<4, 16>(device const bfloat* x, device const uint8_t* wb, float s, float bb) {
  constexpr int PER = 16;
  float xt[PER];
  float sum = 0.0f;
  for (int i = 0; i < PER; i += 4) {
    const bfloat a = x[i], b = x[i + 1], c = x[i + 2], e = x[i + 3];
    sum += float(bfloat(float(bfloat(float(bfloat(float(a) + float(b))) + float(c))) + float(e)));
    xt[i] = float(a); xt[i + 1] = float(b) / 16.0f; xt[i + 2] = float(c) / 256.0f; xt[i + 3] = float(e) / 4096.0f;
  }
  device const uint16_t* ws = (device const uint16_t*)wb;
  float accum = 0.0f;
  for (int i = 0; i < PER / 4; i++)
    accum += xt[4 * i] * float(ws[i] & 0x000f) + xt[4 * i + 1] * float(ws[i] & 0x00f0) +
             xt[4 * i + 2] * float(ws[i] & 0x0f00) + xt[4 * i + 3] * float(ws[i] & 0xf000);
  float result = 0.0f;
  result += s * accum + sum * bb;
  return result;
}
template <>
inline float quad_dot<8, 32>(device const bfloat* x, device const uint8_t* wb, float s, float bb) {
  constexpr int PER = 32;
  float xt[PER];
  float sum = 0.0f;
  for (int i = 0; i < PER; i++) { sum += float(x[i]); xt[i] = float(x[i]); }
  float accum = 0.0f;
  for (int i = 0; i < PER; i++) accum += xt[i] * wb[i];
  float result = 0.0f;
  result += s * accum + sum * bb;
  return result;
}
template <>
inline float quad_dot<8, 16>(device const bfloat* x, device const uint8_t* wb, float s, float bb) {
  constexpr int PER = 16;
  float xt[PER];
  float sum = 0.0f;
  for (int i = 0; i < PER; i++) { sum += float(x[i]); xt[i] = float(x[i]); }
  float accum = 0.0f;
  for (int i = 0; i < PER; i++) accum += xt[i] * wb[i];
  float result = 0.0f;
  result += s * accum + sum * bb;
  return result;
}
""",
    "kda_sigmoid": """
template <typename U>
inline U mlx_sigmoid_precise(U x) {
  U e = static_cast<U>(metal::precise::exp(metal::abs(x)));
  U y = static_cast<U>(1) / (static_cast<U>(1) + e);
  return (x < 0) ? y : (static_cast<U>(1) - y);
}
""",
    "kda_sq_acc": """
#pragma clang fp contract(off)
inline float sq_acc(float acc, float v) {
  return v * v + acc;
}
#pragma clang fp contract(on)
""",
    "tf_math": """
// Elementwise ops as the checkpoint's training framework does them on bf16 tensors: fp32 math, one rounding.
inline float bsig(float x) { return float(bfloat(1.0f / (1.0f + metal::exp(-x)))); }
inline float bsilu(float x) { return float(bfloat(x / (1.0f + metal::exp(-x)))); }
inline float fsig(float x) { return 1.0f / (1.0f + metal::exp(-x)); }
inline float log1p_(float x) {
  const float u = 1.0f + x;
  return u == 1.0f ? x : x * (metal::log(u) / (u - 1.0f));
}
// softplus in fp32 (threshold 20, as torch.nn.functional.softplus)
inline float fsoftplus(float x) { return x > 20.0f ? x : log1p_(metal::exp(x)); }
// Rank-k expert of a row inside one simdgroup: lane l holds logits l, l + 32, ...; rounds of (largest logit,
// lowest id); returns the id picked in round k and, through ``picked``, the logits of rounds 0..k.
template <int NE>
inline int simd_topk(const device float* logits, int k, uint lane, thread float* picked) {
  float v[NE / 32];
  for (int j = 0; j < NE / 32; j++) v[j] = logits[j * 32 + int(lane)];
  int id = 0;
  for (int round = 0; round <= k; round++) {
    float best = -INFINITY;
    int bid = NE;
    for (int j = 0; j < NE / 32; j++) {
      const int e = j * 32 + int(lane);
      if (v[j] > best || (v[j] == best && e < bid)) { best = v[j]; bid = e; }
    }
    for (int off = 16; off > 0; off /= 2) {
      const float ob = simd_shuffle_xor(best, off);
      const int oi = simd_shuffle_xor(bid, off);
      if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
    }
    picked[round] = best;
    id = bid;
    if (int(lane) == bid % 32) v[bid / 32] = -INFINITY;
  }
  return id;
}
// simd_topk's rounds 0 .. TOPK-1 in one pass: ids[k] and logits picked[k] of each round
template <int NE, int TOPK>
inline void simd_topk_all(const device float* logits, uint lane, thread int* ids, thread float* picked) {
  float v[NE / 32];
  for (int j = 0; j < NE / 32; j++) v[j] = logits[j * 32 + int(lane)];
  for (int round = 0; round < TOPK; round++) {
    float best = -INFINITY;
    int bid = NE;
    for (int j = 0; j < NE / 32; j++) {
      const int e = j * 32 + int(lane);
      if (v[j] > best || (v[j] == best && e < bid)) { best = v[j]; bid = e; }
    }
    for (int off = 16; off > 0; off /= 2) {
      const float ob = simd_shuffle_xor(best, off);
      const int oi = simd_shuffle_xor(bid, off);
      if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
    }
    picked[round] = best;
    ids[round] = bid;
    if (int(lane) == bid % 32) v[bid / 32] = -INFINITY;
  }
}
""",
    "tf_frag": """
// mma_16x32 runs on the mpp tensor-op emulation (slice/cov-mpp's shim, in this tree); the shim header is included here,
// outside tfp, because the wrapper may not have prepended it (the source may not name MPP itself). pragma once keeps a
// second include from the wrapper harmless.
#define M2V_NAX_MPP 1
#ifdef M2V_NAX_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
// M5 tensor-unit fragments shared by every NAX kernel (nax.h): layout, loads, stores.
namespace tfp {
using namespace metal;
// Full unroll: register arrays indexed by a loop counter stay in registers only when the loop unrolls.
#define TF_UNROLL _Pragma("clang loop unroll(full)")
// One simdgroup's 16x16 fragment: 8 values a lane.
template <typename T>
using frag = vec<T, 8>;
#ifndef TF_SIMD_FRAGS
// Lane l holds rows home.y and home.y + 8, columns home.x .. home.x + 3 of every fragment (the M5 operand layout).
inline short2 frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}
// The 16x16 block at (r, c) of a row-major matrix with leading dimension ld, in device or threadgroup memory.
// The element type is fixed per overload: metal::vec<T, 8> cannot carry a deducible T (the alias hides it), and the
// ext_vector spelling cannot be formed for bfloat; the bodies are the host's.
template <typename P>
inline void frag_get(thread frag<float>& f, P p, int ld, int r, int c, short2 home) {
  const P q = p + (r + home.y) * ld + (c + home.x);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    f[e] = float(q[(e >> 2) * 8 * ld + (e & 3)]);
  }
}
template <typename P>
inline void frag_get(thread frag<bfloat16_t>& f, P p, int ld, int r, int c, short2 home) {
  const P q = p + (r + home.y) * ld + (c + home.x);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    f[e] = bfloat16_t(q[(e >> 2) * 8 * ld + (e & 3)]);
  }
}
// frag_get with zeros outside rows < nr and columns < nc (both relative to p); nothing outside is read.
template <typename S>
inline void frag_get_in(thread frag<float>& f, const device S* p, int ld, int r, int c, short2 home, int nr, int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const int rr = r + home.y + (e >> 2) * 8, cc = c + home.x + (e & 3);
    f[e] = (rr < nr && cc < nc) ? float(p[rr * ld + cc]) : float(0);
  }
}
template <typename S>
inline void frag_get_in(thread frag<bfloat16_t>& f, const device S* p, int ld, int r, int c, short2 home, int nr, int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const int rr = r + home.y + (e >> 2) * 8, cc = c + home.x + (e & 3);
    f[e] = (rr < nr && cc < nc) ? bfloat16_t(p[rr * ld + cc]) : bfloat16_t(0);
  }
}
template <typename O>
inline void frag_put(thread const frag<float>& f, device O* p, int ld, int r, int c, short2 home) {
  device O* q = p + (r + home.y) * ld + (c + home.x);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    q[(e >> 2) * 8 * ld + (e & 3)] = O(f[e]);
  }
}
template <typename O>
inline void frag_put_in(thread const frag<float>& f, device O* p, int ld, int r, int c, short2 home, int nr, int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const int rr = r + home.y + (e >> 2) * 8, cc = c + home.x + (e & 3);
    if (rr < nr && cc < nc) {
      p[rr * ld + cc] = O(f[e]);
    }
  }
}
// Element e's column past home.x (a plain index: M5 kernels keep their exact text); its row is home.y + (e >> 2) * 8.
#define TF_COL(e) (e & 3)
// A transposed right operand's block (its rows are the op's columns): on M5 it loads like any other.
#define frag_get_t frag_get
#define frag_get_t_in frag_get_in
#else
// TF_SIMD_FRAGS (before M5, 8x8 simdgroup matrices): lane l holds rows home.y, home.y + 8, columns home.x + {0,1,8,9}.
inline short2 frag_home(ushort l) {
  return short2(short(((l & 8) >> 1) | ((l & 1) << 1)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}
#define TF_COL(e) (((e) & 1) + 8 * (((e) >> 1) & 1))
template <typename T, typename P>
inline void frag_get(thread frag<T>& f, P p, int ld, int r, int c, short2 home) {
  const P q = p + (r + home.y) * ld + (c + home.x);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    f[e] = T(q[(e >> 2) * 8 * ld + TF_COL(e)]);
  }
}
template <typename T, typename S>
inline void frag_get_in(thread frag<T>& f, const device S* p, int ld, int r, int c, short2 home, int nr, int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const int rr = r + home.y + (e >> 2) * 8, cc = c + home.x + TF_COL(e);
    f[e] = (rr < nr && cc < nc) ? T(p[rr * ld + cc]) : T(0);
  }
}
// The block at (r, c) as a transposed right operand: its rows on the column pattern, its columns on the row pattern.
template <typename T, typename P>
inline void frag_get_t(thread frag<T>& f, P p, int ld, int r, int c, short2 home) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    f[e] = T(p[(r + home.x + TF_COL(e)) * ld + c + home.y + (e >> 2) * 8]);
  }
}
template <typename T, typename S>
inline void frag_get_t_in(thread frag<T>& f, const device S* p, int ld, int r, int c, short2 home, int nr, int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const int rr = r + home.x + TF_COL(e), cc = c + home.y + (e >> 2) * 8;
    f[e] = (rr < nr && cc < nc) ? T(p[rr * ld + cc]) : T(0);
  }
}
template <typename O>
inline void frag_put(thread const frag<float>& f, device O* p, int ld, int r, int c, short2 home) {
  device O* q = p + (r + home.y) * ld + (c + home.x);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    q[(e >> 2) * 8 * ld + TF_COL(e)] = O(f[e]);
  }
}
template <typename O>
inline void frag_put_in(thread const frag<float>& f, device O* p, int ld, int r, int c, short2 home, int nr, int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const int rr = r + home.y + (e >> 2) * 8, cc = c + home.x + TF_COL(e);
    if (rr < nr && cc < nc) {
      p[rr * ld + cc] = O(f[e]);
    }
  }
}
#endif
// mma_16x32 runs on the mpp tensor-op emulation (slice/cov-mpp's shim, in this tree), so M2V_NAX_MPP is defined and the
// definition is live; the #else forward declaration remains for a tree without the shim. The element types deduce from
// the fragments (the shim's vec alias is directly deducible): C accumulates in float, A/B are bf16 or fp32 (16x32x16).
// M5 packing: the M5-branch layout (frag columns home.x + (e & 3), paired halves at idx e and 8 + e) is what the shim's
// fragment layout expects.
#ifdef M2V_NAX_MPP
template <bool TA, bool TB, typename C, typename A, typename B>
inline void mma_16x32(thread frag<C>& lo, thread frag<C>& hi, thread const frag<A>& a, thread const frag<B>& b0,
                      thread const frag<B>& b1) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, TA, TB, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
  auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, C>();
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}
#else
template <bool TA, bool TB, typename C, typename A, typename B>
inline void mma_16x32(thread frag<C>& lo, thread frag<C>& hi, thread const frag<A>& a, thread const frag<B>& b0,
                      thread const frag<B>& b1);
#endif
}  // namespace tfp
using namespace tfp;
""",
    "tfq6_store": """
// The tfq6 helpers of the qmm6 family (prefill/qmm6_nax.metal; the b-file kernels share the namespace's helpers).
template <typename T, typename O>
inline void dequant6r(uint2 a, uint2 c, uint2 d, T scale, T bias, threadgroup O* out) {
  const float s = float(scale), b = float(bias);
  const ulong lo = ulong(a.x) | (ulong(a.y) << 32), mid = ulong(c.x) | (ulong(c.y) << 32), hi = ulong(d.x) | (ulong(d.y) << 32);
  TF_UNROLL
  for (int i = 0; i < 32; i++) {
    const int bit = 6 * i;
    uint v;
    if (bit + 6 <= 64) v = uint(lo >> bit) & 63u;
    else if (bit < 64) v = (uint(lo >> bit) | uint(mid << (64 - bit))) & 63u;
    else if (bit + 6 <= 128) v = uint(mid >> (bit - 64)) & 63u;
    else if (bit < 128) v = (uint(mid >> (bit - 64)) | uint(hi << (128 - bit))) & 63u;
    else v = uint(hi >> (bit - 128)) & 63u;
    out[i] = O(static_cast<T>(s * float(v) + b));
  }
}
namespace tfq6 {
// A simdgroup's TM x 2 fragments to y (row stride ld): rows below live, columns below nc.
template <typename T, int TM>
inline void store(thread const frag<float> (&acc)[TM][2], device T* y, int ld, int live, int nc, short2 home) {
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    TF_UNROLL
    for (short j = 0; j < 2; j++) {
      if (live == 16 * TM && nc >= 32) {
        frag_put(acc[i][j], y, ld, 16 * i, 16 * j, home);
      } else {
        frag_put_in(acc[i][j], y, ld, 16 * i, 16 * j, home, live, nc);
      }
    }
  }
}
// x (TM 16-row fragments, ld K) times a 6-bit [64 rows, K] block, 64 deep a step; thread t dequantizes row t / 2's group t % 2.
template <typename T, int TM>
inline void k_loop6(thread frag<float> (&acc)[TM][2], const device T* x, int K, int ldx, int live, bool inside,
                    const device uint* wq, const device T* scales, const device T* biases, threadgroup T* tile,
                    int tn, uint t, short2 home) {
  constexpr int PAD = 64 + 16 / sizeof(T);
  threadgroup T* mine = tile + (t / 2) * PAD + 32 * (t % 2);
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    acc[i][0] = frag<float>(0);
    acc[i][1] = frag<float>(0);
  }
  uint2 wa = *(const device uint2*)(wq), wb = *(const device uint2*)(wq + 2), wc = *(const device uint2*)(wq + 4);
  T sc = *scales, bi = *biases;
  for (int k = 0; k < K; k += 64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dequant6r<T>(wa, wb, wc, sc, bi, mine);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k + 64 < K) {
      wq += 12;
      scales += 2;
      biases += 2;
      wa = *(const device uint2*)(wq);
      wb = *(const device uint2*)(wq + 2);
      wc = *(const device uint2*)(wq + 4);
      sc = *scales;
      bi = *biases;
    }
#pragma clang loop unroll(disable)
    for (int kk = 0; kk < 64; kk += 32) {
      if (live > 0) {
        frag<T> a[TM][2], b[2][2];
        TF_UNROLL
        for (short i = 0; i < 2; i++) {
          TF_UNROLL
          for (short j = 0; j < 2; j++) {
            frag_get_t(b[j][i], (const threadgroup T*)tile, PAD, tn + 16 * i, kk + 16 * j, home);
          }
        }
        TF_UNROLL
        for (short i = 0; i < TM; i++) {
          TF_UNROLL
          for (short j = 0; j < 2; j++) {
            if (inside) {
              frag_get(a[i][j], x, ldx, 16 * i, kk + 16 * j, home);
            } else {
              frag_get_in(a[i][j], x, ldx, 16 * i, kk + 16 * j, home, live, kk + 32);
            }
          }
        }
        TF_UNROLL
        for (short m = 0; m < TM; m++) {
          TF_UNROLL
          for (short j = 0; j < 2; j++) {
            mma_16x32<false, true>(acc[m][0], acc[m][1], a[m][j], b[j][0], b[j][1]);
          }
        }
      }
    }
    x += 64;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
}  // namespace tfq6
""",
    "fz_tile": """
// The includer defines fz_tile (a threadgroup's output tile); identity is the host default mapping.
inline int fz_tile(int tgx) { return tgx; }
""",
}


def bool_constant_storage(ir):
    """A constant global of type i1 -> i8, the type its loads have. clang writes the i1 when a lambda uses a `constant bool` (`@align_K.const`
    in MLX's steel NAX kernels); clspv makes the load a bitcast between the two, which is invalid."""
    return re.sub(r"^(@\S+ = [^\n]*\bconstant )i1 (false|true)\b", lambda m: m[1] + ("i8 1" if m[2] == "true" else "i8 0"), ir, flags=re.M)


def calls_itself(ir):
    """Whether a function of the module calls itself, which SPIR-V does not allow (clspv crashes on it). MLX's LoopedElemToLoc::next ends in
    such a call, and LLVM's tailcallelim makes that a loop."""
    return any(re.search(r"\bcall [^\n]*" + re.escape(m[1]) + r"\(", m[2])
               for m in re.finditer(r"(?ms)^define [^\n]*?(@(?:\"[^\"\n]+\"|[\w.$]+))\((.*?)^\}", ir))


def missing_host_symbols(errs):
    """Identifiers the compiler reports as missing that the TensorFold host preambles provide -> group names to inject."""
    seen = set()
    for ln in errs:
        for m in re.finditer(r"(?:use of undeclared identifier|no template named|unknown type name) '([^']+)'", ln):
            seen.add(m.group(1))
        m = re.search(r"no member named '([^']+)' in namespace '([^']+)'", ln)
        if m:
            seen.add(m.group(2) + "::" + m.group(1))
        m = re.search(r"no matching function for call to '([^']+)'", ln)
        if m:
            seen.add(m.group(1))
    # HOST_SYMBOL_TRIGGERS order is the dependency order (tf_frag defines the macros tfq6_store uses).
    return [g for g, ids in HOST_SYMBOL_TRIGGERS.items() if seen.intersection(ids)]


# Macros an injected group defines (TF_UNROLL, TF_COL, frag_get_t, ...): the retry must not also -D them to a dummy value.
HOST_GROUP_MACROS = {g: set(re.findall(r"^\s*#\s*define\s+(\w+)", t, re.M)) for g, t in HOST_SYMBOL_TEXT.items()}


# printed by the metal2vk clspv patches when SimplifyPointerBitcast stops without a fixed point
NONCONVERGED = "did not converge"


def sh(cmd, timeout=300):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return r.returncode, r.stdout + r.stderr, time.time() - t0
    except subprocess.TimeoutExpired:
        return 124, "timeout", time.time() - t0


def norm_msg(msg):
    msg = re.sub(r"^.*? error: ", "", msg)
    msg = re.sub(r"'[^']*'", "'X'", msg)
    msg = re.sub(r"\d+", "N", msg)
    return msg[:100]


def feature_keys(errlines):
    """Missing-feature keys from clang/clspv error text: kind:identifier."""
    keys = set()
    for ln in errlines:
        m = re.search(r"unknown type name '([^']+)'", ln)
        if m:
            keys.add("type:" + re.sub(r"\d+", "N", m.group(1)))
            continue
        m = re.search(r"use of undeclared identifier '([^']+)'", ln)
        if m:
            keys.add("ident:" + m.group(1))
            continue
        m = re.search(r"no member named '([^']+)' in (?:namespace )?'([^']+)'", ln)
        if m:
            keys.add(f"member:{m.group(2)}::{m.group(1)}")
            continue
        m = re.search(r"no matching (?:function|member function|constructor) for (?:call to|initialization of) '?([^'(]+)", ln)
        if m:
            keys.add("overload:" + m.group(1).strip())
            continue
        m = re.search(r"no template named '([^']+)'", ln)
        if m:
            keys.add("template:" + m.group(1))
            continue
        m = re.search(r"unknown namespace '([^']+)'|no namespace named '([^']+)'", ln)
        if m:
            keys.add("namespace:" + (m.group(1) or m.group(2)))
            continue
        m = re.search(r"file not found", ln)
        if m:
            inc = re.search(r"'([^']+)' file not found", ln)
            keys.add("include:" + (inc.group(1) if inc else "?"))
            continue
        if "error:" in ln:
            keys.add("other:" + norm_msg(ln))
    return keys


def process(job):
    (setname, src_path, rel, eidx, kname, targs, outdir, include_dirs, use_spv, defs, syms) = job
    defs = list(defs)
    syms = list(syms)
    row = None
    for _ in range(4):
        row, undecl, missing, m4 = process_once(setname, src_path, rel, eidx, kname, targs, outdir, include_dirs, use_spv, defs, syms)
        new = sorted(n for n in undecl if not any(d.startswith("-D" + n + "=") for d in defs))
        add_syms = [g for g in missing if g not in syms] if setname == "tf" and row["parse"] == "FAIL" else []
        if "tf_frag" in add_syms and "namespace tfp" in src_path.read_text(errors="replace"):
            add_syms.remove("tf_frag")  # the file defines its own tfp (qmm_nax): its frag_* overloads are that slice's gap
        if add_syms:
            skip = set().union(*(HOST_GROUP_MACROS[g] for g in add_syms + syms))
            new = [n for n in new if n not in skip]
        if setname != "tf" or row["parse"] != "FAIL" or (not new and not add_syms):
            break
        defs += [f"-D{n}={TF_DEFAULTS.get(n, 'bfloat' if undecl[n] == 'type' else MACRO_DEFAULT)}" for n in new]
        syms += add_syms
    if re.search(r"crash|pointer-typed data|ConvertPtrToU", row["error"]) and row["val"] != "ok" and FE_OPT != ALT_FE_OPT:
        # clspv died without a diagnostic on the typed-GEP route, or a pointer was still in private memory: retry the same entry
        # through the fully inlining route, whose argument uses the descriptor pass can infer (uzu Gemm_v1). Whichever run gets
        # further wins.
        alt, _, _, _ = process_once(setname, src_path, rel, eidx, kname, targs, outdir, include_dirs, use_spv, defs, syms, ALT_FE_OPT)
        rank = lambda r: (r["val"] == "ok", r["spv"] == "ok", r["ir"] == "ok")
        if rank(alt) > rank(row):
            row = alt
    if row["val"] != "ok" and row["parse"] != "n/a":
        # a failure whose first diagnostic names a Metal 4 tensor op is a refusal, not a bug: the retry has run, so this is final
        first = ((row.get("detail") or row["error"]).splitlines() or [""])[0]
        named = next((n for n, rx in M4_ERR_OPS if re.search(rx, first)), None)
        if named:
            row = refused_row(row, m4 or named)
    if defs:
        row["defs"] = [d[2:] for d in defs]
    if syms:
        row["host_syms"] = syms
    return row


def select_entry(blanked, name=None):
    """One entry of one file by kernel (host) name or entry function name -> (eidx, kname, targs, error).

    Without a name the file must hold exactly one compilable entry. With a name, kernel names (the host_name of a
    template instantiation, else the function name) match first, then entry function names; both must leave one
    instantiation. tools/m2v-compile uses this; the sweep's inventory path does not."""
    cands = []
    for ei, e in enumerate(find_entries(blanked)):
        for kname, targs, err in variant_sets(e, blanked):
            cands.append((ei, kname, targs, err, e["name"]))
    if name is None:
        ok = [c for c in cands if not c[3]]
        if len(ok) != 1:
            hint = "no kernel entry in file" if not cands else f"--name ({len(cands)} entries or instantiations)"
            return -1, "", "", f"file does not hold exactly one entry; pass {hint}"
        ei, kname, targs, _, _en = ok[0]
        return ei, kname, targs, ""
    m = [c for c in cands if c[1] == name] or [c for c in cands if c[4] == name]
    if not m:
        return -1, "", "", f"no kernel entry named {name!r}"
    if len(m) > 1:
        return -1, "", "", f"name {name!r} matches {len(m)} entries or instantiations"
    ei, kname, targs, err, _en = m[0]
    return (-1, "", "", err) if err else (ei, kname, targs, "")


def compile_entry(src_path, name=None, outdir=None, include_dirs=None, setname="tf", use_spv=True, defs=(), syms=()):
    """One entry of one file through the full pipeline -> (row, paths).

    tools/m2v-compile calls this (same stages, retries and refusal classification as the sweep's process()); the
    sweep's inventory and job path is unchanged. paths names the artifacts written under outdir (cl, ll, spv) and is
    empty when the row has no tag (selection failed or nothing was compiled)."""
    src_path = pathlib.Path(src_path)
    outdir = pathlib.Path(outdir)
    include_dirs = [pathlib.Path(x) for x in
                    (include_dirs if include_dirs is not None else [src_path.parent, src_path.parent.parent])]
    blanked = blank_comments(preprocess(src_path, include_dirs, []))
    eidx, kname, targs, err = select_entry(blanked, name)
    if err:
        row = {"set": setname, "file": src_path.name, "entry": name or "(none)", "variant": "-", "parse": "FAIL",
               "ir": "", "spv": "", "val": "", "error": err, "features": ["select: " + err], "kernel": "", "args": []}
        return row, {}
    row = process((setname, src_path, src_path.name, eidx, kname, targs, outdir, include_dirs, use_spv, list(defs), list(syms)))
    tag = row.get("tag")
    paths = {} if not tag else {ext: outdir / sub / (tag + "." + ext)
                                for sub, ext in (("src", "cl"), ("ll", "ll"), ("spv", "spv"))}
    return row, paths


def row_reduce_offsets(match):
    """A dynamically indexed private array of device pointers has no Vulkan SPIR-V type. Keep one base
    pointer and one integer offset per output row, independent of the number of reads per lane."""
    text = match.group()
    text = text.replace(
        "    thread U totals[N_WRITES],\n    const device T* inputs[N_WRITES],\n    int blocks,",
        "    thread U totals[N_WRITES],\n    const device T* in,\n    int64_t inputs[N_WRITES],\n    int blocks,")
    text = text.replace("cast_to<U>(inputs[j][i])", "cast_to<U>(in[inputs[j] + i])")
    text = text.replace("    const constant size_t& reduction_size,", "    const constant size_t& reduction_size, int64_t rows,")
    text = text.replace(
        "  const device T* inputs[N_WRITES];\n  inputs[0] = in + lid_x * N_READS;\n"
        "  for (int i = 1; i < N_READS; i++) {\n    inputs[i] = inputs[i - 1] + reduction_size;\n  }",
        "  int64_t inputs[N_WRITES];\n  inputs[0] = lid_x * N_READS;\n"
        "  for (int i = 1; i < N_WRITES; i++) {\n    inputs[i] = i < rows ? inputs[i - 1] + int64_t(reduction_size) : inputs[0];\n  }")
    text = text.replace(
        "  const device T* inputs[N_WRITES];\n  in += lid_x * N_READS;\n"
        "  for (int i = 0; i < N_READS; i++) {\n    inputs[i] = in + elem_to_loc(row_idx + i, shape, strides, ndim);\n  }",
        "  int64_t inputs[N_WRITES];\n  in += lid_x * N_READS;\n"
        "  for (int i = 0; i < N_WRITES; i++) {\n    inputs[i] = elem_to_loc(row_idx + i, shape, strides, ndim);\n  }")
    return text.replace("totals, inputs, blocks, extra", "totals, in, inputs, blocks, extra")


def row_reduce_offset_arrays(text):
    """Keep a partial simple tile at its own output offset. Backing it up races the preceding tile and
    underflows for fewer than four rows. Unused slots read the first valid row but never store it."""
    if "const device T* inputs[N_WRITES]" not in text:
        return text
    text = re.sub(r"(?ms)^METAL_FUNC void per_thread_row_reduce\(.*?^}", row_reduce_offsets, text)
    # build_inplace binds the kernel's N_WRITES to REDUCE_N_WRITES, but the MLX header uses the parameter.
    for width in ("N_WRITES", "REDUCE_N_WRITES"):
        text = text.replace(
            f"  if (out_idx + {width} > out_size) {{\n    out_idx = out_size - {width};\n  }}",
            "  if (out_idx >= out_size) return;")
        text = text.replace(
            f"    for (int i = 0; i < {width}; i++) {{\n      out[i] = totals[i];",
            f"    for (int i = 0; i < {width} && out_idx + i < out_size; i++) {{\n      out[i] = totals[i];")
    text = text.replace("totals, in, reduction_size, blocks, extra",
                        "totals, in, reduction_size, out_size - out_idx, blocks, extra")
    return re.sub(
        r"    per_thread_row_reduce<([^\n]+, 1)>\(\n        &row_total, &row, blocks, extra, lsize\.x, lid\.x\);",
        r"    int64_t m2v_row_off[1] = {0};\n    per_thread_row_reduce<\1>(\n        &row_total, row, m2v_row_off, blocks, extra, lsize.x, lid.x);",
        text)


def row_reduce_each_lane_bound(text):
    """row_reduce_small's each-lane path writes out[out_idx] for every lane, relying on Metal's dispatch_threads
    to launch no lane past the output. Vulkan launches whole threadgroups, so the tail lanes exist and write
    past the buffer ("the kernel wrote past its output"). Bound the whole lane body by the output's element
    count, the product of the shape the non-reduced dims spell."""
    return re.sub(
        r"(    \w+ out_idx = tid\.x \+ tsize\.x \* \w+\(tid\.y\);)\n"
        r"(    in \+= elem_to_loc<\w+>\(out_idx, shape, strides, ndim\);\n"
        r"    for \(uint r = 0; r < non_row_reductions; r\+\+\) \{\n"
        r"      row = in \+ loop\.location\(\);\n"
        r"      thread_reduce<[^\n]+>\(total_val, row, blocks, extra\);\n"
        r"      loop\.next\(reduce_shape, reduce_strides\);\n"
        r"    \}\n)"
        r"    out\[out_idx\] = total_val;",
        r"\1\n    int64_t m2v_out_elems = 1;\n    for (int d = 0; d < ndim; d++) {\n      m2v_out_elems *= shape[d];\n    }\n"
        r"    if (out_idx < m2v_out_elems) {\n\2      out[out_idx] = total_val;\n    }",
        text)


def rewrite_source(src):
    """The source passes, in the order the driver runs them: the Metal spellings that C++ for OpenCL does not take, respelled. Each pass
    says in its own text what it changes and why."""
    for rewrite in (strip_annotate, norm_decls, bfloat_literals, float_literals, mlx_elementwise_spellings, function_constant_defaults,
                    builtin_collisions, uzu_compat, vec_declarations, vec_ctor_calls, wrapped_deduction, identity_deduction,
                    program_const_values, class_conditional_operands, row_reduce_offset_arrays, row_reduce_each_lane_bound):
        src = rewrite(src)
    return src


def mentions_mpp(path, include_dirs, seen=None):
    """The wrapper must prepend the real MetalPerformancePrimitives header when the source pulls it in, directly or through
    project includes (nax.h, uzu's ops headers) that preprocessing resolves against empty stubs."""
    text = path.read_text(errors="replace")
    if "MetalPerformancePrimitives" in text:
        return True
    seen = seen if seen is not None else {str(path)}
    for m in re.finditer(r'#\s*include\s*"([^"]+)"', text):
        for base in [path.parent, *[pathlib.Path(x) for x in include_dirs]]:
            p = base / m.group(1)
            if p.exists() and str(p) not in seen:
                seen.add(str(p))
                if mentions_mpp(p, include_dirs, seen):
                    return True
    return False


def process_once(setname, src_path, rel, eidx, kname, targs, outdir, include_dirs, use_spv, defs, syms=(), fe_opt=None):
    row = {"set": setname, "file": rel, "entry": kname, "variant": targs[:60] if targs else "-", "parse": "", "ir": "", "spv": "",
           "val": "", "error": "", "features": [], "kernel": "", "args": []}
    text0 = preprocess(src_path, include_dirs, defs + (["-DDSL_ANALYZE"] if setname == "uzu" else []))
    blanked = blank_comments(text0)
    allent = find_entries(blanked)
    if eidx >= len(allent):
        row["parse"] = "FAIL"
        row["error"] = "entry not found after preprocessing"
        row["features"] = [row["error"]]
        return row, {}, [], None
    entry = allent[eidx]
    m4 = m4_construct(blanked, entry)
    src, wsrc, params = build_source(text0, blanked, entry, kname, targs, [o for i, o in enumerate(allent) if i != eidx])
    if src is None:
        row["parse"] = "FAIL"
        row["error"] = "wrapper: " + next((getattr(p, "note", "") for p in params if p.kind == "unsupported"), "unsupported parameter")
        row["features"] = [row["error"]]
        return row, {}, [], m4
    row["kernel"] = kname
    row["args"] = [{"kind": p.kind, "name": p.name, "type": p.type, "dims": p.dims, "tags": {k: v for k, v in p.tags.items()},
                    "attrs": p.attrs} for p in params]
    tag = (re.sub(r"[^\w]", "_", rel)[-40:] + "__" + re.sub(r"[^\w]", "_", kname)[:40] + "_" +
           hashlib.sha1((kname + targs).encode()).hexdigest()[:8])
    row["tag"] = tag
    d = pathlib.Path(outdir)
    cl = d / "src" / (tag + ".cl")
    cl.parent.mkdir(parents=True, exist_ok=True)
    pre = '#include "metal_stdlib"\n'
    pre += "".join(HOST_SYMBOL_TEXT[g] for g in syms)
    if mentions_mpp(src_path, include_dirs):
        pre += '#include "MetalPerformancePrimitives/MetalPerformancePrimitives.h"\n'
    cl.write_text(pre + VEC_ALIASES + rewrite_source(src) + '\n#line 1 "m2v-wrapper"\n' + wsrc)
    ll = d / "ll" / (tag + ".ll")
    ll.parent.mkdir(parents=True, exist_ok=True)
    cmd = [CLANG, "--target=" + ("spir64" if psb_case(tag) else "spir"), "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header",
           "-cl-ext=-__opencl_c_generic_address_space", *(fe_opt if fe_opt is not None else FE_OPT), "-fno-strict-return", "-cl-kernel-arg-info", "-w", "-ferror-limit=100",
           *M2V_DEFS, *defs, f"-I{INC}", *[f"-I{x}" for x in include_dirs], "-S", "-emit-llvm", str(cl), "-o", str(ll)]
    # a struct copied out of `constant` memory compiles once the copies clang reports are wrapped (sweep/constant_copy.py)
    rc, out, _ = constant_copy.compile(cl, lambda flags: sh([*cmd, *flags])[:2])
    errs = [ln for ln in out.splitlines() if " error: " in ln or "fatal error" in ln]
    if rc != 0 or not ll.exists() or ll.stat().st_size == 0:
        row["parse"] = "FAIL"
        row["error"] = norm_msg(errs[0]) if errs else (out.strip().splitlines() or ["?"])[-1][:100]
        row["features"] = sorted(feature_keys(errs))
        row["primary"] = sorted(feature_keys(errs[:1]))[0] if errs else "other:?"
        lines = out.splitlines()
        for i, ln in enumerate(lines):
            if " error: " in ln or "fatal error" in ln:
                row["detail"] = "\n".join(lines[i:i + 3])[:600]
                break
        return row, undeclared_macros(errs), missing_host_symbols(errs), m4
    row["parse"] = "ok"
    txt = ll.read_text()
    if "-O0" in (fe_opt if fe_opt is not None else FE_OPT):
        # clang marks every -O0 function noinline; drop that, then inline and SROA with LLVM's own passes
        ll.write_text(re.sub(r"\bnoinline\b", "", txt))
        passes = "cgscc(inline),function(sroa,early-cse,simplifycfg)"
        if calls_itself(txt):
            passes = "function(sroa,early-cse,simplifycfg,tailcallelim)," + passes  # the call is last only after the first three
        rc, out, _ = sh([OPT, "-passes=" + passes, "-inline-threshold=100000", "-S", str(ll), "-o", str(ll) + ".opt"])
        if rc != 0 or not pathlib.Path(str(ll) + ".opt").exists():
            row["ir"] = "FAIL"
            row["error"] = ([x for x in out.splitlines() if x.strip() and "failed to create target machine" not in x] or [f"opt exit {rc}"])[0][:140]
            row["features"] = ["opt:" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
        pathlib.Path(str(ll) + ".opt").replace(ll)
        txt = ll.read_text()
    if plugin := os.environ.get("M2V_CONSTANT_GEP_PLUGIN"):
        optimized = ll.with_suffix(".gep.ll")
        rc, out, _ = sh([OPT, "-load-pass-plugin", plugin, "-passes=function(m2v-hoist-constant-gep),verify",
                         "-S", str(ll), "-o", str(optimized)])
        if rc != 0 or not optimized.is_file():
            row["ir"] = "FAIL"
            row["error"] = (out.strip().splitlines() or ["constant GEP optimization failed"])[0][:140]
            row["features"] = ["cgep:" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
        optimized.replace(ll)
        txt = ll.read_text()
    row["ir"] = "ok"
    if not use_spv:
        return row, {}, [], m4
    txt = re.sub(r", !(alias\.scope|noalias) ![0-9]+", "", txt)
    txt = re.sub(r"^\s*(?:tail |musttail |notail )?call void @llvm\.experimental\.noalias\.scope\.decl\(.*\)\s*$", "", txt, flags=re.M)
    txt = bool_constant_storage(txt)
    if not os.environ.get("M2V_KEEP_BARRIERS"):
        from coalesce_barriers import rewrite

        txt, removed = rewrite(txt)
        if removed:
            row["barriers_removed"] = removed
    ll.write_text(txt)
    # the shim's bfloat is a real __bf16 on clang 20+; clspv rejects that LLVM type, so retype it to i16 first (no-op otherwise)
    if re.search(r"(?<![\w.])bfloat\b", txt):
        rc, out, _ = sh([sys.executable, str(HERE / "bfloat_to_i16.py"), str(ll)])
        if rc != 0:
            row["ir"] = "FAIL"
            row["error"] = (out.strip().splitlines() or ["bfloat_to_i16 failed"])[-1][:140]
            row["features"] = ["bfp:" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
        txt = ll.read_text()
    # clspv cannot lower dynamic-index GEPs into private alloca arrays of aggregate element type; flatten the
    # single-member vector-wrapper types (the simdgroup_matrix shape) into the member type (no-op otherwise)
    rc, out, _ = sh([sys.executable, str(HERE / "flatten_single_member_structs.py"), str(ll)])
    if rc != 0:
        row["ir"] = "FAIL"
        row["error"] = (out.strip().splitlines() or ["flatten_single_member_structs failed"])[-1][:140]
        row["features"] = ["flat:" + norm_msg(row["error"])]
        row["primary"] = row["features"][0]
        return row, {}, [], m4
    # two shapes clspv turns into a module it cannot finish: an overflow check on a widened product (InstCombine folds it to an
    # intrinsic without a lowering), and a threadgroup array of bfloat vectors that is also addressed by element (no-ops otherwise)
    for tag2, script in (("ovf", "mul_overflow_check.py"), ("tgv", "threadgroup_vectors_to_scalars.py")):
        rc, out, _ = sh([sys.executable, str(HERE / script), str(ll)])
        if rc != 0:
            row["ir"] = "FAIL"
            row["error"] = (out.strip().splitlines() or [script + " failed"])[-1][:140]
            row["features"] = [tag2 + ":" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
    # SimplifyPointerBitcast cycles on loops that carry pointers in phis, and the patched pass then
    # continues with mid-drift GEPs that read the loop-exit tail one block too far (gate_up, PR #47);
    # rewrite strided pointer-phi loops to integer induction plus byte-indexed GEPs first (a module
    # without the shape is a no-op; M2V_KEEP_PTR_PHI=1 skips the pass)
    if not os.environ.get("M2V_KEEP_PTR_PHI"):
        rc, out, _ = sh([sys.executable, str(HERE / "pointer_phi_to_index.py"), str(ll)])
        if rc != 0:
            row["ir"] = "FAIL"
            row["error"] = (out.strip().splitlines() or ["pointer_phi_to_index failed"])[-1][:140]
            row["features"] = ["pphi:" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
    txt = ll.read_text()
    # a memcpy between distinct address spaces (private alloca <- global buffer, left by SROA) aborts
    # clspv's intrinsics pass; expand those to byte load/stores first (no-op otherwise)
    m1 = re.search(r"@llvm\.memcpy\.[\w.]*?p(\d+)[\w.]*?\.p(\d+)", txt)
    if m1 and m1.group(1) != m1.group(2):
        mcp_cmd = [sys.executable, str(HERE / "memcpy_mixed_as.py")]
        if psb_case(tag):
            mcp_cmd.append("--ptr-copies")
        mcp_cmd.append(str(ll))
        rc, out, _ = sh(mcp_cmd)
        if rc != 0:
            row["ir"] = "FAIL"
            row["error"] = (out.strip().splitlines() or ["memcpy_mixed_as failed"])[-1][:140]
            row["features"] = ["mcp:" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
        txt = ll.read_text()
    if psb_case(tag):
        # the expanded row-copy leaves store-only pointer structs behind; a dead-store pass removes
        # them (clspv's own cleanup runs too early), then the surviving pointer arrays are demoted
        # to i64 slot allocas with select chains and every remaining pointer-typed access becomes
        # an i64 access with inttoptr/ptrtoint at the edges: clspv's producer has no codegen for
        # pointer-typed data (getSPIRVType on a pointer type is an unreachable that Release
        # compiles out)
        rc, out, _ = sh([OPT, "-passes=function(dse,dce,sroa,early-cse,simplifycfg)", "-S", str(ll), "-o", str(ll)])
        if rc != 0:
            row["ir"] = "FAIL"
            row["error"] = (out.strip().splitlines() or ["dse failed"])[-1][:140]
            row["features"] = ["dse:" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
        for psb_pass in ("psb_promote_ptr_arrays.py", "psb_ptr_to_int.py"):
            rc, out, _ = sh([sys.executable, str(HERE / psb_pass), str(ll)])
            if rc != 0:
                row["ir"] = "FAIL"
                row["error"] = (out.strip().splitlines() or [psb_pass + " failed"])[-1][:140]
                row["features"] = ["psbpa:" + norm_msg(row["error"])]
                row["primary"] = row["features"][0]
                return row, {}, [], m4
        txt = ll.read_text()
    # a private array of pointers (buffer-select table) cannot be represented by clspv's
    # producer; promote small ones to scalar allocas with select chains (no-op otherwise)
    if "alloca [" in txt and re.search(r"alloca \[\d+ x ptr addrspace\(\d+\)\]", txt):
        rc, out, _ = sh([sys.executable, str(HERE / "promote_ptr_arrays.py"), str(ll)])
        if rc != 0:
            row["ir"] = "FAIL"
            row["error"] = (out.strip().splitlines() or ["promote_ptr_arrays failed"])[-1][:140]
            row["features"] = ["pra:" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
        txt = ll.read_text()
    # a pointer member of a kernel argument struct is inexpressible in a 32-bit
    # Vulkan module (clspv's producer dies with a bare 'ptr addrspace(1)'):
    # hoist loaded members to their own buffer arguments and retype the dead
    # ones to integers, keeping every field offset (no-op otherwise)
    if re.search(r"^%[\w.]+ = type \{[^}]*ptr addrspace", txt, re.M):
        rc, out, _ = sh([sys.executable, str(HERE / "hoist_struct_ptr_args.py"), str(ll)])
        if rc != 0:
            row["ir"] = "FAIL"
            row["error"] = (out.strip().splitlines() or ["hoist_struct_ptr_args failed"])[-1][:140]
            row["features"] = ["hsp:" + norm_msg(row["error"])]
            row["primary"] = row["features"][0]
            return row, {}, [], m4
        txt = ll.read_text()
    # Prove the packed view before strength reduction can replace scaled
    # indices with new induction variables. LICM handles aliasing and loop entry.
    if ("-DM2V_PACKED_GEMV" in (*M2V_DEFS, *defs) and not psb_case(tag)
            and not any(p.tags.get("coherent") for p in params if p.kernel_decl)):
        packed, loads, stores = packed_gemv_memory.coalesce(txt)
        if loads or stores:
            ll.write_text(packed)
            cleaned = ll.with_suffix(".packed.ll")
            rc, out, _ = sh([OPT, "-passes=" + packed_gemv_memory.CLEANUP_PASSES, "-S", str(ll), "-o", str(cleaned)])
            if rc or not cleaned.exists():
                row["ir"] = "FAIL"
                row["error"] = (out.strip().splitlines() or ["packed GEMV LICM failed"])[0][:140]
                row["features"] = ["packed-gemv:" + norm_msg(row["error"])]
                row["primary"] = row["features"][0]
                return row, {}, [], m4
            cleaned.replace(ll)
            row["packed_gemv"] = {"vector_loads": loads, "vector_stores": stores}
    # induction-variable strength reduction + redundant-phi folding: iv*factor muls become
    # one add per iteration and trivial phis collapse — fewer ALU ops in GEMM inner loops
    # for clspv to emit (no-op when the module has no canonical recurrences)
    rc, out, _ = sh([sys.executable, str(HERE / "iv_strength.py"), str(ll)])
    if rc != 0:
        row["ir"] = "FAIL"
        row["error"] = (out.strip().splitlines() or ["iv_strength failed"])[-1][:140]
        row["features"] = ["ivs:" + norm_msg(row["error"])]
        row["primary"] = row["features"][0]
        return row, {}, [], m4
    # dead stack slots and generic-AS cast round trips clang -O0 left behind: dead OpVariable
    # footprint and pointer casts clspv still emits (the pointer passes also walk fewer nodes).
    # Runs last of the text passes so it collects whatever the rewrites above leave (no-op otherwise)
    rc, out, _ = sh([sys.executable, str(HERE / "dead_alloca.py"), str(ll)])
    if rc != 0:
        row["ir"] = "FAIL"
        row["error"] = (out.strip().splitlines() or ["dead_alloca failed"])[-1][:140]
        row["features"] = ["dal:" + norm_msg(row["error"])]
        row["primary"] = row["features"][0]
        return row, {}, [], m4
    spv = d / "spv" / (tag + ".spv")
    spv.parent.mkdir(parents=True, exist_ok=True)
    psb = psb_case(tag)
    psb_flags = ["--arch=spir64", "--physical-storage-buffers"] if psb else []
    if psb:
        row["psb"] = True
    native = native_builtins_choice(M2V_NATIVE_BUILTINS)
    if native != "none":  # like psb: only a non-default row carries it, so a default sweep's rows are unchanged
        row["native_builtins"] = native
    rc, out, _ = sh([CLSPV, "-x", "ir", "--cl-std=CLC++2021", "--fp16", "--inline-entry-points", "--spv-version=1.5", "--long-vector", *NATIVE_FLAGS[native], *psb_flags, str(ll), "-o", str(spv)], CLSPV_TIMEOUT)
    lines = [ln for ln in out.splitlines() if ln.strip() and not ln.startswith("warning: ")]
    if os.environ.get("M2V_KEEP_CLSPV_LOG"):
        logd = d / "clspvlog"
        logd.mkdir(exist_ok=True)
        (logd / (tag + ".log")).write_text(out)
    # A pointer pass that gave up before reaching its fixed point leaves a half rewritten module: clspv continues and emits SPIR-V
    # that reads the wrong addresses (observed on the gate+up shared scalar). Never keep such a module. M2V-GIVEUP marks every
    # remaining give-up/skip path of the pointer-bitcast pass; a module that hit one is not provably correct.
    # The marker check is independent of the exit code: a clspv that prints the marker and still exits
    # nonzero must also leave no .spv behind (w7K boundary review, PR #51).
    gave = NONCONVERGED in out or "M2V-GIVEUP:" in out
    if gave:
        if rc == 0:
            rc = 125
        lines = ["clspv pass gave up on a pointer rewrite; the module would be miscompiled (no SPIR-V kept)"] + lines
        if spv.exists():
            spv.unlink()
    if rc != 0 or not spv.exists() or spv.stat().st_size == 0:
        row["spv"] = "FAIL"
        row["error"] = (lines[0] if lines else (f"clspv exit {rc} without a diagnostic (crash)" if rc != 124 else f"timeout after {CLSPV_TIMEOUT} s (clspv does not finish)"))[:140]
        row["features"] = ["clspv:" + norm_msg(row["error"])]
        row["primary"] = row["features"][0]
        row["detail"] = "\n".join(lines[:6])[:600]
        return row, {}, [], m4
    row["spv"] = "ok"
    if "-DM2V_BITFIELD_EXTRACT" in M2V_DEFS:
        data, combined = spv_bitfields.fold(spv.read_bytes())
        if combined:
            spv.write_bytes(data)
        row["bitfield_extracts"] = combined
    if "-DM2V_PACKED_SUBGROUP_RELAY" in M2V_DEFS:
        from spv_packed_relay import rewrite_file

        row["packed_subgroup_relays"] = rewrite_file(spv)
    if spv_subgroup_vote.FLAG in M2V_DEFS:
        data, folded, coalesced = spv_subgroup_vote.optimize(spv.read_bytes())
        if folded or coalesced:
            spv.write_bytes(data)
            row["subgroup_votes"] = {"count_folds": folded, "coalesced": coalesced}
    kernel_args = [p for p in params if p.kernel_decl]
    device_coherent = [n for n, p in enumerate(kernel_args) if p.tags.get("coherent") == ["device"]]
    system_coherent = [p.name for p in kernel_args if p.tags.get("coherent") == ["system"]]
    if device_coherent:
        # the row says what became of the qualifier: a module that cannot carry it stays a module, and is not called coherent
        row["coherent"] = {"args": [kernel_args[n].name for n in device_coherent]}
        try:
            if os.environ.get("M2V_NO_COHERENT"):   # a baseline: the module as clspv leaves it
                raise spv_coherent.NotCoherent("M2V_NO_COHERENT is set")
            data, _, absent = spv_coherent.decorate(spv.read_bytes(), device_coherent, len(kernel_args))
            spv.write_bytes(data)
            row["coherent"]["module"] = "Coherent"
            if absent:      # clspv drops an argument the kernel never uses: no memory to mark
                row["coherent"]["unused"] = [kernel_args[n].name for n in absent]
        except spv_coherent.NotCoherent as e:
            row["coherent"]["module"] = f"not expressed: {e}"
    if system_coherent:
        # coherent with the CPU as well: a Vulkan module has no scope above the device. Beside device-coherent arguments
        # the row names these apart, so that "Coherent" is never read as covering them.
        note = "not expressed: coherent(system) has no counterpart in a Vulkan module"
        if device_coherent:
            row["coherent"]["system"] = {"args": system_coherent, "module": note}
        else:
            row["coherent"] = {"args": system_coherent, "module": note}
    from spv_vector import rewrite as vector_peepholes

    try:
        data, counts = vector_peepholes(spv.read_bytes())
    except spv_coherent.NotCoherent:
        # a malformed module is spirv-val's call, not the peephole's: fall
        # through so the row records the validator's FAIL like any other
        counts = None
    if counts and counts.instructions_removed:
        spv.write_bytes(data)
        row["vector_peepholes"] = vars(counts)
    if "-DM2V_PACKED_FIELD_INSERT" in M2V_DEFS:
        from spv_insert import rewrite_file

        row["packed_field_joins"] = rewrite_file(spv)
    if "-DM2V_FORWARD_WORKGROUP_READS" in M2V_DEFS:
        from spv_workgroup_reads import rewrite_file

        loads, chains = rewrite_file(spv)
        row["workgroup_read_forwarding"] = {"loads": loads, "chains": chains}
    if "-DM2V_BATCH_WORKGROUP_ATOMICS" in M2V_DEFS:
        from spv_workgroup_atomics import rewrite_file

        row["workgroup_atomic_adds_removed"] = rewrite_file(spv)
    if "-DM2V_PAD_STRIDED_TILE" in M2V_DEFS:
        from spv_strided_tile import rewrite_file

        row["workgroup_tiles_padded"] = rewrite_file(spv)
    if "-DM2V_SUBGROUP_ATOMIC_COALESCE" in M2V_DEFS:
        from spv_subgroup_atomic_coalesce import rewrite_file

        row["subgroup_atomics_coalesced"] = rewrite_file(spv)
    if "-DM2V_FUSE_WORKGROUP_PHASES" in M2V_DEFS:
        from spv_workgroup_phases import rewrite_file

        row["workgroup_phases_fused"] = rewrite_file(spv)
    if "-DM2V_FAST_RUNTIME_DIV" in M2V_DEFS:
        from spv_fast_div import rewrite_file

        row["fast_runtime_divs"] = rewrite_file(spv)
    if "-DM2V_DEAD_WG_VAR" in M2V_DEFS:
        from spv_dead_wg_var import rewrite_file

        row["dead_wg_vars"] = rewrite_file(spv)
    if "-DM2V_FOLD_RADIX_ADDRESSES" in M2V_DEFS:
        from spv_radix import rewrite_file

        folds, removed = rewrite_file(spv)
        row["radix_addresses"] = {"folds": folds, "dead_ops": removed}
    rc, out, _ = sh([SPIRV_VAL, "--target-env", "vulkan1.3", str(spv)])
    if rc != 0:
        row["val"] = "FAIL"
        row["error"] = norm_msg((out.strip().splitlines() or ["?"])[0])
        row["features"] = ["spirv-val:" + row["error"]]
        row["primary"] = row["features"][0]
        row["detail"] = out.strip()[:400]
        return row, {}, [], m4
    row["val"] = "ok"
    return row, {}, [], m4


JOINED = {}     # (set, file) -> the host chain whose text the sweep put before the file


def host_joined(joins, name, f, rel, fincs, defs, outdir):
    """The file as the host compiles it, when the host joins other sources before it (sweep/host_join.py).

    -> (path of the joined text, include dirs, index of the file's first entry in it), or None when the host compiles the
    file from its first line. The joined text is the chain up to and including the file; what the host joins after it is
    left out, so an entry sees exactly the declarations it sees in the host's library."""
    got = joins.prefix(f) if joins else None
    if not got:
        return None
    label, before, members = got
    d = pathlib.Path(outdir) / "joined" / name
    whole = d / rel
    whole.parent.mkdir(parents=True, exist_ok=True)
    head = whole.with_name(whole.name + ".before")
    head.write_text(before)
    whole.write_text(before + f.read_text(errors="replace"))
    incs = fincs + [m.parent for m in members if m.parent not in fincs]
    first = [e["name"] for e in find_entries(blank_comments(preprocess(head, incs, defs)))]
    names = [e["name"] for e in find_entries(blank_comments(preprocess(whole, incs, defs)))]
    if names[:len(first)] != first:
        print(f"warning: {rel}: the entries before the file differ once it is joined ({label}); compiled alone", file=sys.stderr)
        return None
    JOINED[(name, rel)] = label
    return whole, incs, len(first)


def inventory(args):
    jobs, rows = [], []
    sets = []
    if args.set in ("uzu", "all"):
        root = pathlib.Path(os.environ["UZU_ROOT"])
        k = root / "crates/uzu-engine/src/backends/metal/kernel"
        sets.append(("uzu", k, [k, k / "generated", k / "common"], False, None))
    if args.set in ("tf", "all"):
        root = pathlib.Path(os.environ["TF_ROOT"])
        k = root / "zig/kernels/metal"
        sets.append(("tf", k, [k, k.parent, k / "core"], False, root))
    for d in args.dir:
        p = pathlib.Path(d)
        sets.append((p.name, p, [p, p.parent], True, host_join.find_root(p)))
    use_spv = not args.no_spv and pathlib.Path(CLSPV).exists()
    hosts = {}
    for name, base, incs, flat, root in sets:
        files = sorted((base.glob if flat else base.rglob)("*.metal"))
        if not files:
            print(f"warning: {base} has no .metal files", file=sys.stderr)
        if root and not args.no_join and root not in hosts:
            hosts[root] = host_join.Joins(root)
        joins = None if args.no_join else hosts.get(root)
        for f in files:
            rel = str(f.relative_to(base))
            if args.only and args.only not in rel:
                continue
            fincs = incs + [f.parent, f.parent.parent]
            first = 0
            joined = host_joined(joins, name, f, rel, fincs, [], args.out)
            if joined:
                f, fincs, first = joined
            text0 = preprocess(f, fincs, ["-DDSL_ANALYZE"] if name == "uzu" else [])
            blanked = blank_comments(text0)
            ents = find_entries(blanked)[first:]
            defs = []
            if not ents:
                rows.append({"set": name, "file": rel, "entry": "(none)", "variant": "-", "parse": "n/a", "ir": "", "spv": "", "val": "",
                             "error": "no entry point (header/library file)", "features": [], "kernel": "", "args": []})
                continue
            for ei, e in enumerate(ents, first):
                for kname, targs, err in variant_sets(e, blanked):
                    if err:
                        rows.append({"set": name, "file": rel, "entry": kname, "variant": "-", "parse": "FAIL", "ir": "", "spv": "", "val": "",
                                     "error": "wrapper: " + err, "features": ["wrapper:" + err], "kernel": "", "args": []})
                    else:
                        jobs.append((name, f, rel, ei, kname, targs, args.out, fincs, use_spv, defs, []))
    return jobs, rows, [nm for nm, _b, _i, _f, _r in sets]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--set", default=None, help="uzu, tf or all (default: all, or none when --dir is given)")
    ap.add_argument("--dir", action="append", default=[], metavar="PATH",
                    help="sweep every *.metal directly in PATH as an extra set named after the directory (repeatable; includes are PATH itself and its parent)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-spv", action="store_true")
    ap.add_argument("--no-join", action="store_true", help="compile every file alone, also one the host joins after other sources")
    ap.add_argument("--tag", default="")
    ap.add_argument("--retry-timeouts", metavar="RESULT.json", help="rerun only the entries whose clspv run timed out in RESULT.json and merge")
    args = ap.parse_args()
    try:
        native_builtins_choice(M2V_NATIVE_BUILTINS)
    except ValueError as e:
        ap.error(f"M2V_NATIVE_BUILTINS {e}")
    if args.set is None:
        args.set = "" if args.dir else "all"
    os.makedirs(args.out, exist_ok=True)
    jobs, rows, setnames = inventory(args)
    kept = []
    if args.retry_timeouts:
        old_rows = json.load(open(args.retry_timeouts))
        redo = {(r["file"], r["entry"]) for r in old_rows if r.get("spv") == "FAIL" and r["error"].startswith("timeout")}
        jobs = [j for j in jobs if (j[2], j[4]) in redo]
        kept = [r for r in old_rows if (r["file"], r["entry"]) not in redo]
        rows = []
    if args.limit:
        jobs = jobs[:args.limit]
    t0 = time.time()
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        for i, r in enumerate(ex.map(process, jobs)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)} entries, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    rows = kept + rows
    for r in rows:
        if (r["set"], r["file"]) in JOINED:
            r["joined"] = JOINED[(r["set"], r["file"])]
    name = args.tag or "sweep"
    json.dump(rows, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
    for s in setnames:
        rs = [r for r in rows if r["set"] == s and r["parse"] != "n/a"]
        if not rs:
            continue
        ref = sum(r["parse"] == "refused" for r in rs)
        rs = [r for r in rs if r["parse"] != "refused"]
        n = len(rs)
        if not n:
            print(f"{s}: entries 0 refused {ref}")
            continue
        ir, sp, va = (sum(r[k] == "ok" for r in rs) for k in ("ir", "spv", "val"))
        print(f"{s}: entries {n} ir_ok {ir} ({100 * ir / n:.1f}%) spv_ok {sp} val_ok {va} ({100 * va / n:.1f}%)"
              + (f" refused {ref}" if ref else ""))
    print(f"{len(rows)} rows, {time.time() - t0:.0f} s wall")


if __name__ == "__main__":
    main()
