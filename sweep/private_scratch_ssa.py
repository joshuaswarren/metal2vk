#!/usr/bin/env python3
"""Expose dynamic indexing of small private arrays to LLVM's mem2reg.

A 2/4-element nonescaping alloca becomes a vector slot. Loads extract a
lane; stores update one lane. The compiler then promotes the vector slot,
including loop-carried state, so no Function storage remains for the array.
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

NAME = r"%[-a-zA-Z0-9_.$]+"
SCALAR = r"(?:float|half|i32)"
FUNC = re.compile(r"^define\b[^\n]*\{\n.*?^}", re.M | re.S)
IDENT = re.compile(NAME)
COMMENT = re.compile(r'"[^"\n]*"|;[^\n]*')
LABEL = re.compile(r'^\s*(?:[-a-zA-Z0-9_.$]+|"[^"\n]*"):\s*$')
ALLOCA = re.compile(rf"\s*({NAME}) = alloca \[([24]) x ({SCALAR})\](?:, align \d+)?")
GEP = re.compile(rf"\s*({NAME}) = getelementptr inbounds (?:nuw |nusw )*"
                 rf"\[([24]) x ({SCALAR})\], ptr ({NAME}), i(?:32|64) 0, i32 ({NAME}|-?\d+)")
LOAD = re.compile(rf"\s*({NAME}) = load ({SCALAR}), ptr ({NAME})(?:, align \d+)?")
STORE = re.compile(rf"\s*store ({SCALAR}) ([^,\n]+), ptr ({NAME})(?:, align \d+)?")
LIFETIME = re.compile(rf"\s*(?:tail )?call void @llvm\.lifetime\.(?:start|end)\.p0"
                      rf"\((?:i64 (?:-1|\d+), )?ptr (?:noundef )?({NAME})\)")
MEMSET = re.compile(rf"\s*(?:tail )?call void @llvm\.memset\.p0\.i(?:32|64)"
                    rf"\(ptr (?:noundef )?(?:align \d+ )?({NAME}), i8 0, i(?:32|64) (\d+), i1 false\)")
ZERO_STORE = re.compile(rf"\s*store (\[([24]) x ({SCALAR})\]|<([24]) x ({SCALAR})>)"
                        rf" zeroinitializer, ptr ({NAME})(?:, align \d+)?")
PREFIX = 'm2v.scratch.'


def _promote_fn(body):
    # LLVM permits using %"bare" for a definition spelled %bare.
    if '%"' in body:
        return body, 0
    lines = body.splitlines(keepends=True)
    roots, geps, uses, matches = {}, {}, defaultdict(list), {}
    saw_entry, saw_instruction, in_entry = False, False, True
    for i, line in enumerate(lines):
        # An inline-asm string can contain ';' before a real pointer use.
        # Do not confuse that with the start of an LLVM printer comment.
        bare = COMMENT.sub(lambda m: '' if m[0].startswith(';') else m[0], line).rstrip()
        for ident, n in Counter(IDENT.findall(bare)).items():
            uses[ident].append((i, n))
        if i == 0 or not bare or bare == '}':
            continue
        if LABEL.fullmatch(bare):
            if saw_entry or saw_instruction:
                in_entry = False
            saw_entry = True
            continue
        saw_instruction = True
        if in_entry and (m := ALLOCA.fullmatch(bare)):
            root, lanes, elem = m.groups()
            roots[root] = (i, lanes, elem)
        elif m := GEP.fullmatch(bare):
            child, lanes, elem, root, idx = m.groups()
            geps[child] = (i, root, lanes, elem, idx)
        else:
            for kind, pattern in (('load', LOAD), ('store', STORE), ('life', LIFETIME),
                                  ('zero', MEMSET), ('zero_store', ZERO_STORE)):
                if m := pattern.fullmatch(bare):
                    matches[i] = kind, m.groups()
                    break

    new, count = {}, 0
    for root, (decl, lanes, elem) in roots.items():
        # An out-of-range constant cannot become a static SPIR-V composite
        # index. Leave its GEP unclassified, which refuses the whole root.
        children = {name: (idx_line, idx) for name, (idx_line, base, n, ty, idx) in geps.items()
                    if (base, n, ty) == (root, lanes, elem)
                    and (idx.startswith('%') or 0 <= int(idx) < int(lanes))}
        if not any(idx.startswith('%') for _, idx in children.values()):
            continue  # SROA already serves constant-index arrays.
        # Every use must be an exact access, a matched GEP or a recognized
        # whole-object initializer/lifetime marker. No escaping aliases.
        accesses = {}
        safe = True
        children_lines = {i for i, _ in children.values()}
        for ptr, (defline, idx) in {root: (decl, '0'), **children}.items():
            for i, occurrences in uses[ptr]:
                if occurrences == 1 and (i == defline or (ptr == root and i in children_lines)):
                    continue
                kind, ops = matches.get(i, (None, ()))
                if occurrences != 1:
                    safe = False
                elif kind == 'load' and ops[1:] == (elem, ptr):
                    accesses[i] = kind, idx, ops[0]
                elif kind == 'store' and (ops[0], ops[2]) == (elem, ptr):
                    accesses[i] = kind, idx, ops[1]
                elif kind == 'life' and ptr == root and ops == (root,):
                    accesses[i] = kind, idx, None
                elif kind == 'zero' and ptr == root and ops == (root, str(int(lanes) * (2 if elem == 'half' else 4))):
                    accesses[i] = kind, idx, None
                elif kind == 'zero_store' and ptr == root and ops[5] == root and (ops[1:3] == (lanes, elem)
                                                                                or ops[3:5] == (lanes, elem)):
                    accesses[i] = 'zero', idx, None
                else:
                    safe = False
        kinds = {kind for kind, _, _ in accesses.values()}
        if not safe or 'load' not in kinds or not kinds & {'store', 'zero'}:
            continue

        count += 1
        vec = f'<{lanes} x {elem}>'
        slot = f'%{PREFIX}{decl}.slot'
        new[decl] = f'  {slot} = alloca {vec}\n' + lines[decl]
        for i, (kind, idx, value) in accesses.items():
            prior, updated = f'%{PREFIX}{i}.prior', f'%{PREFIX}{i}.next'
            get = f'  {prior} = load {vec}, ptr {slot}\n'
            if kind == 'load':
                new[i] = get + f'  {value} = extractelement {vec} {prior}, i32 {idx}\n'
            elif kind == 'store':
                new[i] = (get + f'  {updated} = insertelement {vec} {prior}, {elem} {value}, i32 {idx}\n'
                          f'  store {vec} {updated}, ptr {slot}\n')
            elif kind == 'zero':
                new[i] = f'  store {vec} zeroinitializer, ptr {slot}\n'
            else:
                new[i] = ''
        # Keep old numbered GEP/alloca definitions until LLVM DCE; LLVM
        # will renumber all unnamed instructions and basic blocks itself.
    return ''.join(new.get(i, line) for i, line in enumerate(lines)), count


def promote(text):
    if 'alloca [' not in text or PREFIX in text:
        return text, 0
    # Pointer indices are i32 and element sizes are natural in these SPIR
    # layouts. Refuse unfamiliar layouts before interpreting zero memsets.
    target = re.search(r'^target triple = "spir(?:64)?(?:-[^"]*)?"', text, re.M)
    layout = re.search(r'^target datalayout = "([^"]+)"', text, re.M)
    if not target or not layout:
        return text, 0
    for field in layout[1].split('-'):
        parts = field.split(':')
        if parts[0] in ('p', 'p0') and int(parts[-1] if len(parts) == 5 else parts[1]) < 32:
            return text, 0
        if parts[0] in ('i32', 'f32', 'f16') and int(parts[1]) != int(parts[0][1:]):
            return text, 0
    count = 0

    def fn(match):
        nonlocal count
        body, n = _promote_fn(match[0])
        count += n
        return body

    return FUNC.sub(fn, text), count


if __name__ == '__main__':
    path = Path(sys.argv[1])
    output, count = promote(path.read_text())
    if count:
        path.write_text(output)
    print(count)
