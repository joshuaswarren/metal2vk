#!/usr/bin/env python3
"""Remove stack slots nothing reads, and the generic-address-space round trips they feed.

The typed-GEP route keeps clang's -O0 output nearly as emitted: `this` pointers, closure
captures and wrapper temporaries each get a private alloca plus an addrspacecast into
generic(4) for the member-call convention and a cast back. The inline+SROA step rewrites most
of that out, but what it leaves lands in clspv's input as dead OpVariable slots and pointer
casts the backend still emits — instruction count and private-space footprint the Apple driver
pays in registers, and extra nodes for clspv's pointer passes to churn on.

Three rewrites, applied to a fixpoint inside each function:

  * `%q = addrspacecast ptr addrspace(4) %r to ptr addrspace(A)` where
    `%r = addrspacecast ptr addrspace(A) %x to ptr addrspace(4)` folds to %x: a trip into the
    generic space and straight back is the SPIR round trip that returns the same pointer
    (OpPtrCastToGeneric / OpGenericCastToPtr rules). A round trip through any other space is
    left alone — a non-generic cast may translate bits.
  * an alloca whose use cone holds only pointer adapters (bitcast, getelementptr,
    addrspacecast, freeze), stores/memset/memcpy INTO it, and lifetime/dbg markers is deleted
    with the whole cone. A load, an atomic, a volatile access, a stored/compared/selected/
    cast-to-int value, or an opaque call keeps it.
  * afterwards every side-effect-free instruction with no uses — the folded cast, a dead
    store's operand chain — is removed, and lifetime/dbg markers of a removed name go with it.
    Loads and calls are never removed: a dead load can still fault, a call is opaque.

One carve-out: dead text that mentions the generic space stays (see GENERIC_AS). Removing
those lines is provably safe IR-wise, but it changes the access-granule choices the -O2 step
makes for surviving storage — on uzu's Gemm_v1 that re-granulation produced a GEP(GEP) pair
SimplifyPointerBitcastPass cannot re-base, and the sweep drops the module on its
gepfromgep-skip marker. clspv's own passes clean generic material they can fold; the dead
generic text costs nothing the marker is worth.

A module without the shapes is a no-op. Runs as a text pass between the front end and clspv,
after the other rewrites so it also collects what they leave.

Usage: dead_alloca.py FILE.ll
"""
import pathlib
import re
import sys

NAME = r'%(?:"[^"]*"|[\w.$-]+)'
TOKEN = re.compile(NAME)
DEF = re.compile(r'^\s*(' + NAME + r')\s*=\s*(.*\S)\s*$')
DEFINE = re.compile(r'^define\b')
FN_END = re.compile(r'^\}')
ASCAST = re.compile(r'^addrspacecast ptr(?: addrspace\((\d+)\))?\s+(' + NAME +
                    r'|null|undef|poison)\s+to ptr(?: addrspace\((\d+)\))?')
CALLEE = re.compile(r'(@(?:"[^"]*"|[\w.$-]+)|%(?:"[^"]*"|[\w.$-]+))\s*\(')
GHOST = re.compile(r'@llvm\.(?:lifetime\.|dbg\.)')
MEM_WRITE = re.compile(r'@llvm\.mem(?:set|cpy|move)\b')

# Instructions removable when nothing uses the result: no memory read, no side effect, no
# control flow. Loads stay (a dead load can still fault), calls stay (opaque), stores,
# atomics, fences and terminators stay (side effects).
PURE = frozenset(
    'alloca bitcast addrspacecast getelementptr ptrtoint inttoptr '
    'trunc zext sext fptrunc fpext fptoui fptosi uitofp sitofp '
    'icmp fcmp select freeze extractelement insertelement shufflevector '
    'extractvalue insertvalue phi '
    'add fadd sub fsub mul fmul udiv sdiv fdiv urem srem frem '
    'shl lshr ashr and or xor fneg'.split())

# Pointer adapters a dead slot's uses may pass through; anything else that mentions the name
# makes the slot observable and keeps it (and the cone around it) alive.
ADAPTER = frozenset('bitcast getelementptr addrspacecast freeze'.split())

# Lines that ever mention the generic space: casts into it, generic-typed memcpy halves,
# generic views of private slots. clspv rewrites that material itself — its presence or
# absence steers the type choices the backend makes around it (observed: removing every
# generic-view sroa cone let the -O2 step re-granulate the surviving byte accesses to i16,
# which left a GEP(GEP) pair SimplifyPointerBitcastPass cannot re-base; the sweep's
# gepfromgep-skip marker then drops the module). Dead text of this class stays — except a
# bare addrspacecast def, which is the fold's own job to remove.
GENERIC_AS = re.compile(r'addrspace\(4\)')


def die(msg):
    sys.exit('dead_alloca: ' + msg)


def strip_comment(line):
    """The code of one line; a semicolon inside a quoted name does not open a comment."""
    out, quoted = [], False
    for ch in line:
        if ch == '"':
            quoted = not quoted
        elif ch == ';' and not quoted:
            break
        out.append(ch)
    return ''.join(out)


def top_args(text):
    """Comma-separated operand parts, honouring nested delimiters and quoted names."""
    parts, cur, quoted, stack = [], [], False, []
    closers = {'[': ']', '{': '}', '(': ')'}
    for ch in text:
        if ch == '"':
            quoted = not quoted
            cur.append(ch)
        elif not quoted and ch in closers:
            stack.append(closers[ch])
            cur.append(ch)
        elif not quoted and stack and ch == stack[-1]:
            stack.pop()
            cur.append(ch)
        elif ch == ',' and not quoted and not stack:
            parts.append(''.join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append(''.join(cur))
    return parts


def opcode_of(rhs):
    """The mnemonic of an instruction's right-hand side (or of a void instruction line)."""
    toks = rhs.split(None, 1)
    if not toks:
        return ''
    if toks[0] in ('tail', 'musttail', 'notail'):
        return toks[1].split(None, 1)[0] if len(toks) > 1 else ''
    return toks[0]


def function_spans(lines):
    """(lo, hi) index ranges of each define body — the lines between the header and its '}'."""
    spans, i = [], 0
    while i < len(lines):
        if DEFINE.match(lines[i] or ''):
            j = i
            while j < len(lines) and (lines[j] is None or '{' not in lines[j]):
                j += 1
            k = j + 1
            while k < len(lines) and not FN_END.match(lines[k] or ''):
                k += 1
            spans.append((j + 1, k))
            i = k + 1
        else:
            i += 1
    return spans


def analyze(lines, lo, hi):
    """Per-line parse of one function body.

    -> defs (ssa name -> line), name_at (line -> defined name), op (line -> mnemonic),
    rhs (line -> operand text), refs (ssa name -> lines using it, markers included),
    ghost (lines that are lifetime/dbg markers)."""
    defs, name_at, op, rhs, refs, ghost = {}, {}, {}, {}, {}, set()
    for i in range(lo, hi):
        ln = lines[i]
        if ln is None:
            continue
        code = strip_comment(ln)
        if not code.strip():
            continue
        m = DEF.match(code)
        if m:
            defs[m.group(1)] = i
            name_at[i] = m.group(1)
            rhs[i] = m.group(2)
            scan = m.group(2)
        else:
            rhs[i] = code.strip()
            scan = code
        op[i] = opcode_of(scan)
        if GHOST.search(scan):
            ghost.add(i)
        for t in TOKEN.finditer(scan):
            refs.setdefault(t.group(), []).append(i)
    return defs, name_at, op, rhs, refs, ghost


def subst_token(line, name, repl):
    """Replace exact %name tokens, never inside a quoted string (a c"..%q.." literal is text)."""
    parts = line.split('"')
    for i in range(0, len(parts), 2):
        parts[i] = TOKEN.sub(lambda t: repl if t.group() == name else t.group(), parts[i])
    return '"'.join(parts)


def fold_roundtrips(lines, lo, hi, defs, op, rhs, protected):
    """addrspacecast A -> generic(4) -> A is the identity: rewrite uses of the outer cast to
    the original pointer and drop its def. Only generic middles fold — see the docstring."""
    casts = {}
    for name, i in defs.items():
        if op[i] == 'addrspacecast':
            m = ASCAST.match(rhs[i])
            if m:
                casts[name] = (m.group(1) or '0', m.group(2), m.group(3) or '0')
    subst = {}
    for q, (q_src, q_op, q_dst) in casts.items():
        # a quoted name can hold '"' — subst_token's quote segmentation would not find its
        # uses, leaving a dangling operand under the removed def.
        if q_src != '4' or '"' in q or q_op not in casts or q in protected:
            continue
        r_src, r_op, r_dst = casts[q_op]
        if r_dst == '4' and r_src == q_dst:
            subst[q] = r_op
    for q in subst:   # a folded operand can itself fold away; resolve through the chain
        while subst[q] in subst:
            subst[q] = subst[subst[q]]
    for q in list(subst):
        x_def = defs.get(subst[q])
        if x_def is not None and op.get(x_def) == 'getelementptr':
            # A gep behind the folded name re-forms gep-of-gep pairs at every use the cast
            # pair masked. clspv's gepfromgep then has to merge offsets it can find
            # unrepresentable (M2V-GIVEUP: gepfromgep-skip on uzu's Tile128x128x256 GEMM) —
            # keep the casts as the barrier they were.
            del subst[q]
    # One pass applies every rename: the chain resolution above leaves terminal names, so
    # no replacement is itself renamed. O(lines) rather than O(subst x lines) — the uzu
    # GEMM modules carry thousands of round trips, and the per-name scan blew the 300 s
    # sh() budget in the sweep (dal:timeout on Gemm_v0 Tile8x32x32_Simdgroups1x).
    for i in range(lo, hi):
        ln = lines[i]
        if ln is None or '%' not in ln:
            continue
        parts = ln.split('"')
        for k in range(0, len(parts), 2):
            parts[k] = TOKEN.sub(lambda t: subst.get(t.group(), t.group()), parts[k])
        lines[i] = '"'.join(parts)
    for q in subst:
        lines[defs[q]] = None
    return bool(subst)


def dead_cone(root, defs, name_at, op, rhs, refs, generic):
    """The lines a dead alloca owns: its def plus adapter/store/mem-write/marker uses only.
    None when anything else touches the slot — it is observable and stays, or when the
    cone reaches generic-space material (see GENERIC_AS)."""
    cone = {defs[root]}
    work, seen = [root], set()
    while work:
        name = work.pop()
        if name in seen:
            continue
        seen.add(name)
        for i in refs.get(name, ()):
            # A write already seen through its destination can also use a derived name as input.
            o = op.get(i, '')
            if o in ADAPTER:
                cone.add(i)
                work.append(name_at[i])
            elif o == 'store':
                args = top_args(rhs[i][len('store'):])
                if args and args[0].split(None, 1)[0] in ('volatile', 'atomic'):
                    return None      # a volatile/atomic store is observable
                if args and name in TOKEN.findall(args[0]):
                    return None      # stored as a value: the pointer escapes
                cone.add(i)          # a write into a never-read slot
            elif o == 'call':
                m = CALLEE.search(rhs[i])
                callee = m.group(1) if m else ''
                if name in TOKEN.findall(callee):
                    return None      # the slot is the call target: escapes
                if GHOST.search(callee):
                    cone.add(i)      # lifetime/dbg marker
                elif MEM_WRITE.search(callee):
                    args = top_args(rhs[i][m.end():])
                    if any(name in TOKEN.findall(a) for a in args[1:]):
                        return None  # a memcpy source (or its length) reads it
                    if args and 'true' in args[-1]:
                        return None  # volatile memory intrinsic
                    cone.add(i)      # memset/memcpy/memmove destination
                else:
                    return None      # an opaque call may read or write it
            else:
                return None          # load, atomic, icmp, phi, select, ptrtoint, ...
    if cone & generic:
        return None                  # generic-space material steers the backend (GENERIC_AS)
    return cone


def live_lines(defs, op, rhs, ghost, protected, generic):
    """Lines that must stay: every instruction that is not a pure def or a marker, plus — by
    reverse reachability — whatever feeds them, plus the defs a module-scope directive (a
    uselistorder or a blockaddress) can still name. Generic-space material stays too
    (GENERIC_AS): it seeds the worklist so what feeds it is counted live. The rest is dead
    text."""
    deletable = (set(ghost) | {i for n, i in defs.items() if op[i] in PURE}) - generic
    alive, work = set(), [i for i in rhs if i not in deletable]
    work += [defs[n] for n in protected if n in defs]
    while work:
        i = work.pop()
        if i in alive:
            continue
        alive.add(i)
        for t in TOKEN.finditer(rhs[i]):
            d = defs.get(t.group())
            if d is not None:
                work.append(d)
    # A marker that names a removed value must not survive it (a dangling operand is invalid
    # IR); a marker of a live value stays — the scope info is wanted.
    for i in ghost:
        if not any(t.group() in defs and defs[t.group()] not in alive
                   for t in TOKEN.finditer(rhs[i])):
            alive.add(i)
    return alive


def process(txt):
    lines = txt.splitlines(keepends=True)
    spans = function_spans(lines)
    in_fn = set()
    for lo, hi in spans:
        in_fn.update(range(lo, hi))
    # An ssa name a module-scope directive mentions (uselistorder keeps operand order for
    # named registers, blockaddress names blocks) is invisible to the per-function analysis:
    # never remove it.
    protected = set()
    for i, ln in enumerate(lines):
        if i in in_fn or ln is None:
            continue
        for t in TOKEN.finditer(strip_comment(ln)):
            protected.add(t.group())
    changed = False
    for lo, hi in spans:
        # A round's removals are each fail-closed, so an unconverged stop still leaves
        # valid IR — the bound just keeps a pathological module inside the sh() budget.
        for _ in range(min(len(lines) + 1, 64)):
            defs, name_at, op, rhs, refs, ghost = analyze(lines, lo, hi)
            if fold_roundtrips(lines, lo, hi, defs, op, rhs, protected):
                changed = True
                continue
            generic = {i for i in rhs
                       if GENERIC_AS.search(rhs[i]) and op[i] != 'addrspacecast'}
            rm = set()
            for name, i in defs.items():
                if op[i] == 'alloca' and name not in protected:
                    cone = dead_cone(name, defs, name_at, op, rhs, refs, generic)
                    if cone is not None:
                        rm |= cone
            alive = live_lines(defs, op, rhs, ghost, protected, generic)
            rm |= set(rhs) - alive
            if not rm:
                break
            changed = True
            for i in rm:
                lines[i] = None
    return ''.join(l for l in lines if l is not None), changed


def main():
    if len(sys.argv) != 2:
        die('usage: dead_alloca.py FILE.ll')
    p = pathlib.Path(sys.argv[1])
    out, changed = process(p.read_text())
    if changed:
        p.write_text(out)


if __name__ == '__main__':
    main()
