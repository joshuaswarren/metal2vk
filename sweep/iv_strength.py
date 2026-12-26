#!/usr/bin/env python3
"""Strength-reduce induction-variable multiplies in loops, and fold redundant phis.

The typed-GEP route carries clang's -O0 loops nearly verbatim into clspv: GEMM address math
like `mul i32 %i, %stride` sits in the inner body, so every iteration pays an integer
multiply — a full-rate ALU op the Apple GPU would rather spend on the data. LLVM's indvars
turns `iv * stride` into one add per iteration (a second induction variable stepped by
stride*step); this pass does that rewrite on the text IR clspv sees.

Two rewrites, applied to a fixpoint inside each function:

  * `%m = mul iN %iv, %factor` where %iv is the canonical recurrence
    `%iv = phi iN [ %init, %pre ], [ %i.next, %latch ]` / `%i.next = add|sub iN %iv, %step`
    and %factor / %step are loop-invariant (they strictly dominate the header): introduce
    `%sr = phi iN [ %init*%factor, %pre ], [ %sr.next, %latch ]` and
    `%sr.next = add|sub iN %sr, %step*%factor` in the latch, then rewrite %m's uses to %sr.
    Constant products fold in place (a literal stride costs zero new instructions); a
    non-constant product is hoisted to the preheader — the loop keeps one add where it paid
    one mul. Any instruction using %iv is dominated by the header, so %sr — which equals
    %iv*%factor at every header arrival — is a correct value wherever %m was.
  * redundant phis fold: identical incoming values collapse to the value; an incoming set
    of {value, self} collapses to the value; phis in one block with identical incoming
    pairs merge; a single-incoming exit phi collapses.
  * afterwards, defs with no uses and no side effects — the replaced muls, collapsed phis,
    their operand chains — are removed. Loads and calls are never removed (a dead load can
    still fault, a call is opaque).

Exactness: integer mul distributes over add under wraparound, so %sr equals %iv*%factor
bit-for-bit. The new ops carry no nsw/nuw flags, which only makes them more defined where
the originals were poison — a valid refinement. Float phis are skipped: the identity is not
value-exact in floating point. Hoisted products are named %.ivsr.* and are never themselves
strength-reduced, so each round strictly decreases the count of plain muls and the
fixpoint ends.

Usage: iv_strength.py FILE.ll
"""
import pathlib
import re
import sys

NAME = r'%(?:"[^"]*"|[\w.$-]+)'
TOKEN = re.compile(NAME)
DEF = re.compile(r'^\s*(' + NAME + r')\s*=\s*(.*\S)\s*$')
DEFINE = re.compile(r'^define\b')
FN_END = re.compile(r'^\}')
LABEL = re.compile(r'^\s*"?([-\w.$]+)"?\s*:')
BR_TARGET = re.compile(r'\blabel\s+(' + NAME + r')')
PHI = re.compile(r'^phi\s+(.+?)\s+(\[.*\S)\s*$')
INCOMING = re.compile(r'\[\s*(.*?)\s*,\s*(' + NAME + r')\s*\]')
MUL = re.compile(r'^mul(?:\s+(?:nsw|nuw))*\s+(i\d+)\s+(' + NAME + r'|-?\d+)\s*,\s*(' + NAME + r'|-?\d+)')
ADDSUB = re.compile(r'^(add|sub)(?:\s+(?:nsw|nuw))*\s+(i\d+)\s+(' + NAME + r'|-?\d+)\s*,\s*(' + NAME + r'|-?\d+)')
INT = re.compile(r'^-?\d+$')
GHOST = re.compile(r'@llvm\.(?:lifetime\.|dbg\.)')
GEN = '%.ivsr.'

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


def die(msg):
    sys.exit('iv_strength: ' + msg)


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


def analyze(body):
    """Per-line parse of a function body (a list of lines, Nones for gaps).

    -> defs (ssa name -> line), name_at (line -> defined name), op (line -> mnemonic),
    rhs (line -> operand text), refs (ssa name -> lines using it, markers included),
    ghost (lines that are lifetime/dbg markers)."""
    defs, name_at, op, rhs, refs, ghost = {}, {}, {}, {}, {}, set()
    for i, ln in enumerate(body):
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


def blocks_of(body):
    """Ordered basic blocks of the body: (name, first_line, last_line), name with '%'."""
    heads = []
    for i, ln in enumerate(body):
        if ln is not None:
            m = LABEL.match(ln)
            if m:
                heads.append((i, '%' + m.group(1).strip('"')))
    blocks = []
    if not heads:
        return [('', 0, len(body) - 1)]
    if heads[0][0] > 0:
        blocks.append(('', 0, heads[0][0] - 1))
    for k, (i, name) in enumerate(heads):
        end = heads[k + 1][0] - 1 if k + 1 < len(heads) else len(body) - 1
        blocks.append((name, i, end))
    return blocks


def succs_of(body, first, last):
    """The block's successor labels — every `label %x` in it. Only terminators (br, switch,
    invoke, indirectbr) spell 'label'; a multi-line switch's cases all count."""
    out = []
    for i in range(first, last + 1):
        ln = body[i]
        if ln is not None:
            out += BR_TARGET.findall(strip_comment(ln))
    return out


def dominators(blocks, succs):
    """Iterative dominator sets: dom[b] = every block on all paths from entry to b."""
    names = [b[0] for b in blocks]
    preds = {n: [] for n in names}
    for n in names:
        for s in succs.get(n, ()):
            if s in preds:
                preds[s].append(n)
    dom = {n: set(names) for n in names}
    dom[names[0]] = {names[0]}
    for _ in range(len(names) + 2):
        dirty = False
        for n in names[1:]:
            ps = [p for p in preds[n] if p in dom]
            new = {n} | (set.intersection(*(dom[p] for p in ps)) if ps else set())
            if new != dom[n]:
                dom[n] = new
                dirty = True
        if not dirty:
            break
    return dom


def transform_body(body, protected):
    """One function body's lines -> (lines, changed). A fixpoint over three rewrites."""
    fresh_i = [0]
    used = set()
    for ln in body:
        if ln is not None:
            used.update(t.group() for t in TOKEN.finditer(strip_comment(ln)))
    used |= protected

    def fresh():
        while True:
            n = GEN + str(fresh_i[0])
            fresh_i[0] += 1
            if n not in used:
                used.add(n)
                return n

    changed = False
    for _ in range(len(body) + 65):
        defs, name_at, op, rhs, refs, ghost = analyze(body)
        blocks = blocks_of(body)
        line_blk = {}
        for bi, (_, a, b) in enumerate(blocks):
            for i in range(a, b + 1):
                line_blk[i] = bi
        blk_name = [n for n, _, _ in blocks]
        blk_of_name = {n: bi for bi, (n, _, _) in enumerate(blocks)}
        succs = {n: succs_of(body, a, b) for n, a, b in blocks}
        dom = dominators(blocks, succs)

        def strict_dom(def_line, use_blk):
            """The def strictly dominates use_blk's head (usable at the block's top edge)."""
            db = line_blk[def_line]
            return db != use_blk and blk_name[db] in dom[blk_name[use_blk]]

        def scalar(x):
            return INT.match(x) is not None or not x.strip().startswith('%')

        def invariant(x, hdr_bi):
            """x keeps one value across the loop: literal, arg, or defined strictly above
            the header (a def inside the header block re-evaluates every iteration)."""
            if scalar(x):
                return True
            d = defs.get(x)
            if d is None:
                return True          # an argument
            return strict_dom(d, hdr_bi)

        def term_line(first, last):
            for i in range(last, first - 1, -1):
                if body[i] is not None and strip_comment(body[i]).strip():
                    return i
            return last

        def phi_pos(first, last):
            """First line after the block's phi run — where a new phi may join."""
            i = first + 1 if LABEL.match(body[first] or '') else first
            while i <= last:
                ln = body[i]
                code = strip_comment(ln) if ln is not None else ''
                m = DEF.match(code)
                if m and PHI.match(m.group(2)):
                    i += 1
                else:
                    break
            return i

        subst, drop, insert = {}, set(), {}

        # ---- redundant phis: identical/self incomings collapse, duplicate pairs merge.
        phi_pairs = {}
        for name, i in defs.items():
            if op[i] != 'phi':
                continue
            pm = PHI.match(rhs[i])
            if not pm:
                continue
            phi_pairs[name] = (i, pm.group(1), frozenset(
                (v.strip(), l) for v, l in INCOMING.findall(pm.group(2))))
        for name, (i, ty, pairs) in phi_pairs.items():
            if name in protected or '"' in name:
                continue
            others = [v for v, _ in pairs if v != name]
            if pairs and others and len(set(others)) <= 1:
                rep = others[0]
                if scalar(rep) or rep not in defs or strict_dom(defs[rep], line_blk[i]):
                    subst[name] = rep
                    drop.add(i)
                continue
            for other, (j, other_ty, qs) in phi_pairs.items():
                if j < i and line_blk[j] == line_blk[i] and (other_ty, qs) == (ty, pairs):
                    subst[name] = other
                    drop.add(i)
                    break

        # ---- strength reduction: iv * factor -> a second induction variable.
        for name, i in defs.items():
            if op[i] != 'phi' or name in subst:
                continue
            pm = PHI.match(rhs[i])
            if not pm or re.fullmatch(r'i\d+', pm.group(1)) is None:
                continue
            ty = pm.group(1)
            pairs = [(v.strip(), l) for v, l in INCOMING.findall(pm.group(2))]
            if len(pairs) != 2:
                continue
            hdr = line_blk[i]
            iv = None
            for (init, pre_lbl), (nxt, latch_lbl) in (pairs, pairs[::-1]):
                d = defs.get(nxt)
                am = ADDSUB.match(rhs[d]) if d is not None else None
                if am is None or am.group(2) != ty:
                    continue
                if am.group(1) == 'add':
                    if am.group(3) == name:
                        step = am.group(4)
                    elif am.group(4) == name:
                        step = am.group(3)
                    else:
                        continue
                else:
                    if am.group(3) != name:
                        continue
                    step = am.group(4)
                if pre_lbl == latch_lbl or pre_lbl == blk_name[hdr] or \
                        pre_lbl not in blk_of_name or latch_lbl not in blk_of_name:
                    continue
                if blk_name[hdr] not in dom[latch_lbl]:
                    continue           # not a back edge: latch is not inside this header
                if not invariant(step, hdr):
                    continue
                iv = (init, pre_lbl, latch_lbl, am.group(1), step)
                break
            if iv is None:
                continue
            init, pre_lbl, latch_lbl, bop, step = iv
            bits = int(ty[1:])
            by_factor = {}
            for j, mul_name in name_at.items():
                # subst_token leaves quoted names untouched, so keep their definitions.
                if j in drop or mul_name.startswith(GEN) or '"' in mul_name:
                    continue
                mm = MUL.match(rhs[j])
                if not mm or mm.group(1) != ty:
                    continue
                a, b = mm.group(2), mm.group(3)
                factor = b if a == name and b != name else a if b == name else None
                if factor is None or not invariant(factor, hdr):
                    continue
                by_factor.setdefault(factor, []).append(mul_name)
            for factor, mul_names in by_factor.items():
                sr, sr_next = fresh(), fresh()

                def product(x, y):
                    if x == '0' or y == '0':
                        return '0'
                    if x == '1':
                        return y
                    if y == '1':
                        return x
                    if INT.match(x) and INT.match(y):
                        v = (int(x) * int(y)) % (1 << bits)
                        return str(v - (1 << bits) if v >= (1 << (bits - 1)) else v)
                    n = fresh()
                    _, _, last = blocks[blk_of_name[pre_lbl]]
                    insert.setdefault(term_line(blocks[blk_of_name[pre_lbl]][1], last), []) \
                        .append('  %s = mul %s %s, %s\n' % (n, ty, x, y))
                    return n

                init_v = product(init, factor)
                step_v = product(step, factor)
                insert.setdefault(phi_pos(*blocks[hdr][1:3]), []).append(
                    '  %s = phi %s [ %s, %s ], [ %s, %s ]\n'
                    % (sr, ty, init_v, pre_lbl, sr_next, latch_lbl))
                _, l_first, l_last = blocks[blk_of_name[latch_lbl]]
                insert.setdefault(term_line(l_first, l_last), []).append(
                    '  %s = %s %s %s, %s\n' % (sr_next, bop, ty, sr, step_v))
                for m_name in mul_names:
                    subst[m_name] = sr
                    drop.add(defs[m_name])

        # ---- dead text the rewrites leave behind. Only a def whose death this pass
        # caused goes out: a pure def joins the kill set when every use of it is already
        # deleted and at least one of those uses died this round. A def that was dead
        # before the pass — no uses, or only uses that stay — is left byte for byte.
        # A def that is a substitution target is not dead: the renamed uses land on it.
        keep = {defs[v] for v in subst.values() if v in defs}
        insert_refs = {t.group() for lines in insert.values() for t_line in lines
                       for t in TOKEN.finditer(t_line)}
        kill = set(drop)
        moved = True
        while moved:
            moved = False
            for n, i in defs.items():
                if (i in kill or i in keep or op[i] not in PURE
                        or n in protected or n in insert_refs):
                    continue
                uses = [u for u in refs.get(n, ()) if u != i and u not in ghost]
                if uses and all(u in kill for u in uses):
                    kill.add(i)
                    moved = True
        # A marker that names a removed value must not survive it (a dangling operand is
        # invalid IR); a marker of a kept value stays.
        for i in ghost:
            if i in kill:
                continue
            for t in TOKEN.finditer(rhs[i]):
                d = defs.get(t.group())
                if d is not None and d in kill:
                    kill.add(i)
                    break
        dead = kill - drop
        if not subst and not dead:
            break
        # Chains are acyclic: a phi's replacement is a non-phi, an arg, or strictly
        # dominates the phi's block (dedup points to an earlier phi in the same block), so
        # every walk descends the dominator relation or the line order.
        for k in list(subst):
            while subst[k] in subst:
                subst[k] = subst[subst[k]]
        kill = drop | dead
        out = []
        for i in range(len(body)):
            for t in insert.get(i, ()):
                for s, r in subst.items():
                    t = subst_token(t, s, r)
                out.append(t)
            ln = body[i]
            if ln is None or i in kill:
                continue
            for s, r in subst.items():
                ln = subst_token(ln, s, r)
            out.append(ln)
        body = out
        changed = True
    return body, changed


def process(txt):
    lines = txt.splitlines(keepends=True)
    spans = function_spans(lines)
    in_fn = set()
    for lo, hi in spans:
        in_fn.update(range(lo, hi))
    # An ssa name a module-scope directive mentions (uselistorder keeps operand order for
    # named registers, blockaddress names blocks) is invisible to the per-function analysis:
    # never remove or rename it.
    protected = set()
    for i, ln in enumerate(lines):
        if i in in_fn or ln is None:
            continue
        for t in TOKEN.finditer(strip_comment(ln)):
            protected.add(t.group())
    changed = False
    # later bodies first: a splice never moves the span of a body not yet processed
    for lo, hi in reversed(spans):
        body, ch = transform_body(lines[lo:hi], protected)
        if ch:
            lines[lo:hi] = body
            changed = True
    return ''.join(l for l in lines if l is not None), changed


def main():
    if len(sys.argv) != 2:
        die('usage: iv_strength.py FILE.ll')
    p = pathlib.Path(sys.argv[1])
    out, changed = process(p.read_text())
    if changed:
        p.write_text(out)


if __name__ == '__main__':
    main()
