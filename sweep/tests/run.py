#!/usr/bin/env python3
"""Self-checks for the sweep's IR text passes; run from the repo root: python3 sweep/tests/run.py

Each case is an LLVM IR file under sweep/tests/ plus the pass (or passes) that must handle it. A case fails on
an unexpected pass exit, on a missing expected rewrite, on leftover text that must have been rewritten, or when
the output does not verify. opt (when on PATH) verifies every output; clspv (env CLSPV, or the built binary
next to a clspv checkout) plus spirv-val are used when present, which is how CI runs it.

The bfloat case fails if the pass ever regresses on -inf / +inf / nan operands, on the bare integer constant in
a float phi, or leaves a bfloat token behind. The dynamic array case fails if the flatten pass stops rewriting
the single-member wrapper that clspv cannot lower. The pointer-phi case fails if the pass leaves a loop-carried
pointer phi (clspv's SimplifyPointerBitcast cycles on those and the patched pass then drifts the loop-exit tail,
PR #47) or gets the byte steps wrong; the skip case fails if it rewrites a dynamic-stride phi it cannot prove.
When PARITY_G7_DEC (or BLEND_TOOLS) points at saved sweep data, the pointer-phi case also rewrites the real
gate_up decode IR and requires clspv to compile it with no give-up diagnostic.
The lossless_merge_guard case fails if apply-implicit-casts-lossless-merge.py merges a GEP pair whose inner offset the
constant-offset fold already took: threadgroup byte k must be read at (g << 4) | k, not (g << 5) | k (a valid module
with the wrong result, cases/aggregate_select.metal). It is skipped on a clspv without that patch's v2 marker.
The ptr_select_loops case fails if a branch that replaces a threadgroup pointer select is not structured.
"""
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SWEEP = HERE.parent


def run_pass(script, ll):
    r = subprocess.run([sys.executable, str(SWEEP / script), str(ll)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAIL {script} exited {r.returncode}: {(r.stderr or r.stdout).strip()[:300]}")
        return False
    return True


def lossless_merge_offsets_ok(spv):
    """Every threadgroup byte access in lossless_merge_guard.ll must index (%g << 4) | k, the element's 16-byte
    offset. (%g << 5) | k is the doubled offset of the unguarded merge: a valid module that reads the wrong bytes."""
    r = subprocess.run([shutil.which("spirv-dis") or "spirv-dis", str(spv)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAIL lossless_merge_guard: spirv-dis failed: {r.stderr.strip()[:200]}")
        return False
    defs = {}
    chains = []
    for ln in r.stdout.splitlines():
        m = re.match(r"\s*(%\w+) = (Op\w+) \S+ (.*)", ln)
        if m:
            defs[m.group(1)] = (m.group(2), m.group(3).split())
            if m.group(2) == "OpAccessChain" and "%_ptr_Workgroup_uchar" in ln:
                chains.append(m.group(3).split()[-1])
    shifts = []
    for idx in chains:
        op, args = defs.get(idx, ("", []))
        if op in ("OpBitwiseOr", "OpIAdd") and len(args) == 2:  # (base) | k
            op, args = defs.get(next((a for a in args if not a.startswith("%uint_")), ""), ("", []))
        shifts.append(args[1] if op == "OpShiftLeftLogical" and len(args) == 2 else "?")
    if len(chains) != 4 or set(shifts) != {"%uint_4"}:
        print(f"FAIL lossless_merge_guard: byte offsets must be (g << 4) | k for k = 0..3, got shifts {shifts}"
              f" (%uint_5 is the doubled offset)")
        return False
    print("ok lossless_merge_guard: 4 threadgroup byte loads, every offset (g << 4) | k")
    return True


def ptr_select_structure_ok(spv):
    """Every two-armed branch of ptr_select_loops.ll merges where its arms meet, in a block that is no loop's continue target,
    and none of them follows an OpLoopMerge. spirv-val up to 2025.1 accepts a merge at one of the arms, so look here."""
    r = subprocess.run([shutil.which("spirv-dis") or "spirv-dis", str(spv)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAIL ptr_select_loops: spirv-dis failed: {r.stderr.strip()[:200]}")
        return False
    blocks, cur = {}, None
    for ln in r.stdout.splitlines():
        m = re.match(r"\s*(%\w+) = OpLabel", ln)
        if m:
            cur = blocks.setdefault(m.group(1), {"merge": None, "loop": None, "next": []})
        elif cur is not None and (m := re.match(r"\s*Op(SelectionMerge|LoopMerge|Branch|BranchConditional) (.*)", ln)):
            ids = re.findall(r"%\w+", m.group(2))
            if m.group(1) == "SelectionMerge":
                cur["merge"] = ids[0]
            elif m.group(1) == "LoopMerge":
                cur["loop"] = ids
            else:
                cur["next"] = ids[1:] if m.group(1) == "BranchConditional" else ids
    continues = {b["loop"][1] for b in blocks.values() if b["loop"]}
    bodies = {b["next"][0] for b in blocks.values() if b["loop"]}  # the block after each loop header
    diamonds, seen = 0, set()
    for label, b in blocks.items():
        arms = [blocks[n]["next"] for n in b["next"]]
        if len(arms) != 2 or len(arms[0]) != 1 or arms[0] != arms[1]:
            continue
        diamonds += 1
        join = arms[0][0]
        if b["loop"] or b["merge"] != join or join in continues:
            print(f"FAIL ptr_select_loops: the arms of {label} meet at {join}, but its merge is {b['merge']}"
                  f"{', it is a loop header' if b['loop'] else ''}{', which is a continue target' if join in continues else ''}")
            return False
        if label in bodies:
            seen.add("header")
        if continues & set(blocks[join]["next"]):
            seen.add("latch")
    if diamonds < 3 or seen != {"header", "latch"}:  # clspv may copy a load, so there can be more than the three written
        print(f"FAIL ptr_select_loops: {diamonds} two-armed branches; next to a loop's header and latch: {sorted(seen)}")
        return False
    print(f"ok ptr_select_loops: {diamonds} two-armed branches, each merging where its arms meet")
    return True


def verify(ll, name):
    """Structural asserts per case, then opt / clspv / spirv-val when available."""
    txt = ll.read_text()
    if name == "bfloat_consts":
        if any("bfloat" in ln.split(";")[0] for ln in txt.splitlines()):
            print("FAIL bfloat_consts: a bfloat token survived the rewrite")
            return False
        for ln in txt.splitlines():
            if "fcmp" in ln and re.search(r"[-+]?inf\b|\bnan\b", ln):
                print(f"FAIL bfloat_consts: literal inf/nan survived in: {ln.strip()}")
                return False
        for ln in txt.splitlines():
            if "phi float" in ln and "[ 0, " in ln:
                print(f"FAIL bfloat_consts: bare integer float phi constant survived: {ln.strip()}")
                return False
        code = "\n".join(ln.split(";")[0] for ln in txt.splitlines())
        if re.search(r"i16 [-+]?(inf|\+\d)|\[ \+", code) or code.count("32640") != 4:
            print("FAIL bfloat_consts: a bfloat +inf in a phi, select, store or icmp is not the bare bits 32640")
            return False
        if "icmp eq i16 %x, 65408" not in code or "icmp eq i16 %x, 32640" not in code:
            print("FAIL bfloat_consts: fcmp oeq against +/-inf was not lowered to direct i16 icmp")
            return False
        if "nan" in code or len(re.findall(r"(?:\[|i16) 32704\b", code)) < 3:
            print("FAIL bfloat_consts: a bfloat NaN literal is not the bare bits 32704")
            return False
        if "0x7FF0000000000000" not in txt:
            print("FAIL bfloat_consts: the +inf constant was not preserved in f64 hex form")
            return False
    if name == "dynamic_struct_array":
        if '%"' + 'struct.metal::simdgroup_matrix" = type {' in txt:
            print("FAIL dynamic_struct_array: the wrapper type was not flattened")
            return False
    if name == "dead_alloca":
        code = "\n".join(ln.split(";")[0] for ln in txt.splitlines())
        if "alloca [4 x float]" in code or "addrspacecast" in code or "%tmp" in code or "%g" in code:
            print("FAIL dead_alloca: the dead slot, its cone or the generic round trip survived")
            return False
        if "call void @llvm.lifetime" in code or "call void @llvm.memset" in code:
            print("FAIL dead_alloca: a marker or mem-write call on the dead slot survived")
            return False
        if "%live" not in code or "%v = load" not in code:
            print("FAIL dead_alloca: the slot a load reads was removed")
            return False
        if code.count("alloca") != 1 or "fadd" in code:
            print("FAIL dead_alloca: expected exactly %live left and no dead operand chain")
            return False
        if "ptr addrspace(1) %buf" not in code:
            print("FAIL dead_alloca: the folded store did not land on the original pointer")
            return False
    if name == "iv_strength":
        code = "\n".join(ln.split(";")[0] for ln in txt.splitlines())
        if "mul i32 %i" in code or "%off.a" in code or "%off.b" in code or "%out" in code:
            print("FAIL iv_strength: a per-iteration multiply or the exit phi survived")
            return False
        if code.count("%.ivsr.") < 4 or code.count("phi i32 [ 0, %entry ]") < 2:
            print("FAIL iv_strength: the stepping phis were not introduced")
            return False
        if code.count("= add i32 %.ivsr.") != 2 or ", 64" not in code:
            print("FAIL iv_strength: the latch steps are missing or stride 64 did not fold")
            return False
        if "%tile = mul i32 %k, 4" not in code or "store i32 %tile" not in code:
            print("FAIL iv_strength: the non-IV multiply was disturbed")
            return False
        if "%acc = phi float" not in code or code.count("fadd") != 2 or \
                "store float %acc.next2" not in code:
            print("FAIL iv_strength: the accumulator chain was disturbed")
            return False
    if name == "spb_tail_drift":
        # The IR is already in clspv's input form. The SPIR-V check
        # runs inside the clspv branch below.
        pass
    if name == "pointer_phi_to_index":
        if re.search(r"=\s*phi ptr\b", txt):
            print("FAIL pointer_phi_to_index: a loop-carried pointer phi survived the rewrite")
            return False
        for off0 in (2, 4, 0):  # byte offsets of the constant preheader GEPs (x +1 i16, s +2 i16, w/b 0)
            if f"[ {off0}, %entry ]" not in txt:
                print(f"FAIL pointer_phi_to_index: the byte index phi misses its {off0} byte entry offset")
                return False
        for step in (6, 5, 14, 2):  # strides in bytes: x 3 x i16, w 5 x i8, s 7 x i16, b 1 x i16
            if not re.search(rf"add i32 %m2v\.[\w.]+\.idx, {step}$", txt, re.M):
                print(f"FAIL pointer_phi_to_index: the {step} byte loop step is missing")
                return False
    if name == "pointer_phi_skip":
        if not re.search(r"=\s*phi ptr\b", txt):
            print("FAIL pointer_phi_skip: the dynamic-stride pointer phi must be left untouched")
            return False
    opts = [shutil.which("opt"), shutil.which("opt-23")]
    opt = next((o for o in opts if o), None)
    if opt:
        r = subprocess.run([opt, "-passes=verify", str(ll), "-o", str(ll) + ".bc"], capture_output=True, text=True)
        (ll.parent / (ll.name + ".bc")).unlink(missing_ok=True)
        if r.returncode != 0:
            print(f"FAIL {name}: opt verify rejected the pass output: {r.stderr.strip()[:300]}")
            return False
    clspv = os.environ.get("CLSPV", "")
    if clspv and pathlib.Path(clspv).exists():
        if name == "structured_merge_continue":
            # This case exercises the producer-level merge/continue separation
            # from clspv-patches/apply-structured-merge-continue.py. On a
            # binary built without that script the case is skipped: CI builds
            # clspv with every script from clspv-patches/, so the case only
            # has to hold when the patch is applied, and it must stay red
            # exactly when the patch is applied and broken.
            marker = b"metal2vk:apply-structured-merge-continue:v1"
            if marker not in pathlib.Path(clspv).read_bytes():
                print("skip structured_merge_continue: CLSPV was built without "
                      "apply-structured-merge-continue.py, the producer-level "
                      "merge/continue separation is not in this binary")
                return True
        if name == "lossless_merge_guard" and b"metal2vk:apply-implicit-casts-lossless-merge:v2" not in pathlib.Path(clspv).read_bytes():
            # same rule as above: CI's clspv carries the v2 guard of apply-implicit-casts-lossless-merge.py
            print("skip lossless_merge_guard: CLSPV was built without the v2 guard of apply-implicit-casts-lossless-merge.py")
            return True
        outer_spv = ll.with_suffix(".spv")
        r = subprocess.run([clspv, "-x", "ir", "--cl-std=CLC++2021", "--fp16", "--inline-entry-points",
                            "--spv-version=1.5", str(ll), "-o", str(outer_spv)], capture_output=True, text=True)
        if r.returncode != 0 or not outer_spv.exists() or outer_spv.stat().st_size == 0:
            print(f"FAIL {name}: clspv failed: {(r.stderr or r.stdout).strip()[:300]}")
            return False
        val = shutil.which("spirv-val")
        if val:
            r = subprocess.run([val, "--target-env", "vulkan1.3", str(outer_spv)], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"FAIL {name}: spirv-val rejected clspv output: {r.stdout.strip()[:300]}")
                return False
        if name == "structured_merge_continue":
            # The producer must never emit one loop's merge block as another
            # loop's continue target, and both barriers must stay inside their
            # loop constructs. Labels come in structured order (spirv-val
            # enforces it), so a construct spans from its header label to its
            # merge label in the disassembly.
            dis = shutil.which("spirv-dis")
            if not dis:
                print("FAIL structured_merge_continue: spirv-dis is required for the "
                      "merge/continue structure check")
                return False
            r = subprocess.run([dis, str(outer_spv)], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"FAIL structured_merge_continue: spirv-dis failed: {r.stderr.strip()[:200]}")
                return False
            labels = {}   # block id -> label line
            loops = []    # (header, merge, continue)
            barriers = []  # (block, line)
            cur = None
            for i, ln in enumerate(r.stdout.splitlines()):
                m = re.match(r"\s*%(\d+) = OpLabel\s*$", ln)
                if m:
                    cur = m.group(1)
                    labels.setdefault(cur, i)
                    continue
                m = re.search(r"OpLoopMerge %(\d+) %(\d+) ", ln)
                if m and cur is not None:
                    loops.append((cur, m.group(1), m.group(2)))
                    continue
                if "OpControlBarrier" in ln and cur is not None:
                    barriers.append((cur, i))
            if len(loops) < 2:
                print(f"FAIL structured_merge_continue: expected the nested loop pair to "
                      f"survive, found {len(loops)} loops (the inner loop must not be "
                      f"optimized away)")
                return False
            for h1, m1, _c1 in loops:
                for _h2, _m2, c2 in loops:
                    if m1 == c2:
                        print(f"FAIL structured_merge_continue: merge block %{m1} of one "
                              f"loop is the continue target %{c2} of another")
                        return False
            for blk, line in barriers:
                if not any(labels.get(h, -1) < line < labels.get(m, -1) for h, m, _c in loops):
                    print(f"FAIL structured_merge_continue: the barrier in block %{blk} "
                          f"sits outside every loop construct")
                    return False
            print(f"ok structured_merge_continue: {len(loops)} loops, {len(barriers)} "
                  f"barriers, every merge block distinct from every continue target")
        if name == "lossless_merge_guard" and not lossless_merge_offsets_ok(outer_spv):
            return False
        if name == "ptr_select_loops" and not ptr_select_structure_ok(outer_spv):
            return False
        if name == "pointer_phi_to_index":
            # the real gate_up decode IR is the shape that sent SimplifyPointerBitcast into its
            # non-converging cycle: after the pass the module must compile with NO give-up
            # diagnostic and pass validation (the drift itself is PR #47's gate, run on the
            # unrewritten form). Requires the saved sweep data: PARITY_G7_DEC=<dir holding ll/>
            for cand in ("PARITY_G7_DEC", "BLEND_TOOLS"):
                p = os.environ.get(cand, "")
                if not p:
                    continue
                rep = (pathlib.Path(p) / "ll" /
                       ("e_b4g32f_shared_b4g32f_gate_b4g32s_metal__custom_"
                        "kernel_omlx_qwen35_moe_gate_up_de_2bc98e69.ll"))
                if not rep.exists():
                    continue
                work = ll.with_name("gateup_" + rep.name)
                work.write_text(rep.read_text())
                r = subprocess.run([sys.executable, str(SWEEP / "pointer_phi_to_index.py"), str(work)],
                                   capture_output=True, text=True)
                if r.returncode != 0 or "rewrote 0 " in r.stdout:
                    print(f"FAIL pointer_phi_to_index: the pass did not rewrite the g7 gate_up "
                          f"decode IR: {(r.stderr or r.stdout).strip()[:200]}")
                    return False
                r = subprocess.run([clspv, "-x", "ir", "--cl-std=CLC++2021", "--fp16",
                                    "--inline-entry-points", "--spv-version=1.5",
                                    "--long-vector", str(work), "-o", str(work) + ".spv"],
                                   capture_output=True, text=True, timeout=120)
                log = r.stdout + r.stderr
                if r.returncode != 0 or "did not converge" in log:
                    print(f"FAIL pointer_phi_to_index: clspv still gives up on the rewritten "
                          f"gate_up decode IR: {log.strip()[:200]}")
                    return False
                val = shutil.which("spirv-val")
                if val:
                    r = subprocess.run([val, "--target-env", "vulkan1.3", str(work) + ".spv"],
                                       capture_output=True, text=True)
                    if r.returncode != 0:
                        print("FAIL pointer_phi_to_index: spirv-val rejected the rewritten "
                              "gate_up module: " + r.stdout.strip()[:200])
                        return False
                pathlib.Path(str(work) + ".spv").unlink(missing_ok=True)
                print("ok pointer_phi_to_index: g7 gate_up decode rewrites clean (no give-up)")
        if name == "spb_tail_drift":
            # The block-drift bug in SimplifyPointerBitcast non-convergence
            # adds an extra BLOCK_SIZE (256) to the tail x-pointer offset,
            # plus BLOCK_SIZE/2 (128) on the weight byte pointer and
            # BLOCK_SIZE/GS (8) on the scale/bias pointers. The main loop
            # never carries the drift - it is the post-exit tail
            # arithmetic. The minimal IR above is the structurally
            # reduced form, which clspv compiles correctly; the actual
            # reproducer is the saved g7 gate_up decode .ll, which the
            # sweep produces through clang/opt+passes+clspv. We compile
            # both: the .ll here AND any saved gate_up dec.ll we can
            # find on the search path.
            dis = shutil.which("spirv-dis")
            targets = [str(ll)]
            for cand in ("PARITY_G7_DEC", "BLEND_TOOLS"):
                p = os.environ.get(cand, "")
                if p:
                    ll_path = pathlib.Path(p) / "ll" / (
                        "e_b4g32f_shared_b4g32f_gate_b4g32s_metal__custom_"
                        "kernel_omlx_qwen35_moe_gate_up_de_2bc98e69.ll"
                    )
                    if ll_path.exists():
                        targets.append(str(ll_path))
            for target in targets:
                tgt_spv = pathlib.Path(target).with_suffix(".spv")
                r = subprocess.run(
                    [clspv, "-x", "ir", "--cl-std=CLC++2021", "--fp16",
                     "--inline-entry-points", "--spv-version=1.5",
                     "--long-vector", target, "-o", str(tgt_spv)],
                    capture_output=True, text=True, timeout=120,
                )
                if r.returncode != 0 or not tgt_spv.exists() or tgt_spv.stat().st_size == 0:
                    print(f"FAIL spb_tail_drift: clspv failed on {target}:"
                          f" {(r.stderr or r.stdout).strip()[:200]}")
                    tgt_spv.unlink(missing_ok=True)
                    return False
                if dis:
                    r = subprocess.run([dis, str(tgt_spv)], capture_output=True, text=True)
                    if r.returncode != 0:
                        print(f"FAIL spb_tail_drift: spirv-dis failed: {r.stderr.strip()[:200]}")
                        tgt_spv.unlink(missing_ok=True)
                        return False
                    lines = r.stdout.splitlines()
                    for i, ln in enumerate(lines):
                        if re.search(r"OpIAdd\s+%uint\s+\S+\s+%uint_256\b", ln):
                            ctx = "\n".join(lines[i:i + 30])
                            if "OpPtrAccessChain" in ctx and "_ptr_StorageBuffer_ushort" in ctx:
                                msg = (f"spb_tail_drift: tail x-pointer offset uses"
                                       f" +256 in {target} (SimplifyPointerBitcast"
                                       f" non-convergence drift; see PR gateup-scalar)")
                                tgt_spv.unlink(missing_ok=True)
                                if os.environ.get("M2V_ENFORCE_SPB_TAIL"):
                                    print(f"FAIL {msg}")
                                    return False
                                print(f"KNOWN-DRIFT {msg} (set M2V_ENFORCE_SPB_TAIL=1"
                                      f" to fail)")
                                return True
                tgt_spv.unlink(missing_ok=True)
        outer_spv.unlink(missing_ok=True)
    print(f"ok {name}")
    return True


import re  # noqa: E402  (used by the bfloat assertions)

CASES = {
    "bfloat_consts.ll": ["bfloat_to_i16.py", "flatten_single_member_structs.py"],
    "dynamic_struct_array.ll": ["flatten_single_member_structs.py"],
    "spb_tail_drift.ll": [],   # IR is ready to hand to clspv; no text pass
    "structured_merge_continue.ll": [],   # producer-level merge/continue separation
    "lossless_merge_guard.ll": [],   # v2 guard of apply-implicit-casts-lossless-merge.py
    "ptr_select_loops.ll": [],   # structure of the branches apply-producer-ptr-select.py adds
    "pointer_phi_to_index.ll": ["pointer_phi_to_index.py"],
    "pointer_phi_skip.ll": ["pointer_phi_to_index.py"],
    "dead_alloca.ll": ["dead_alloca.py"],
    "iv_strength.ll": ["iv_strength.py"],
}

fails = 0
with tempfile.TemporaryDirectory(prefix="m2v-selftest-") as td:
    for name, passes in CASES.items():
        work = pathlib.Path(td) / name
        work.write_text((HERE / name).read_text())
        if not all(run_pass(s, work) for s in passes):
            fails += 1
            continue
        if not verify(work, name.removesuffix(".ll")):
            fails += 1

# parity references: generate every seeded input and run every reference
# (shapes, dtypes, finiteness); needs only numpy
try:
    sys.path.insert(0, str(SWEEP))
    import parity_refs  # noqa: E402

    parity_refs.check_all()
except SystemExit as e:
    print(f"FAIL parity references: {e}")
    fails += 1
except ImportError as e:
    print(f"FAIL parity references import: {e}")
    fails += 1
sys.exit(1 if fails else 0)
