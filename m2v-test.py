#!/usr/bin/env python3
"""metal2vk hardware test driver. Run on the GPU host, under its GPU lock if it has one.
Usage: m2v-test.py OUTDIR RUNNER SPVDIR [case ...]   (default cases: activation softmax tilematmul)
OUTDIR must be new or empty: results never mix with an earlier run. RUNNER is a built m2v-run. SPVDIR holds the
modules: compile.sh output for the stock cases, m2v-compile output (NAME.spv + NAME.json) for the cases/*.metal ones.
precise_rsqrt_*: SPVDIR is the output of cases/precise_rsqrt/lower.sh; see docs/precise-rsqrt.md for the five cases.
Their own verdicts map onto the typed status: pass -> ok, fail -> mismatch, incomplete: ... -> incomplete, a runner
outcome (timeout, device_lost, unsupported: reason) -> that status, anything else (rejected: ..., a bare unsupported)
-> error. The case's own record is kept under data.

Prints one line per result (PASS, FAIL, ERROR, SKIP, TIMEOUT, LOST, INCOMPLETE) and a summary. Exit 0 when every
result passed, 1 on any failure, 2 on a usage error, 3 when nothing failed but something was skipped (unsupported).
OUTDIR/results.json is {"run": identity of device, driver, loaded libraries and settings, "results": {name: result}};
every result has the same keys (see RESULT_KEYS) and a typed status:
  ok           matched its CPU reference exactly or within the tolerance fixed in this file
  mismatch     ran, and the numbers differ
  unsupported  the device or runner cannot express the case (a missing feature; a CPU/software Vulkan device)
  timeout      the runner's fence wait or this driver's deadline expired
  device_lost  VK_ERROR_DEVICE_LOST
  incomplete   no verdict: the runner could not be reaped, or an earlier timeout/device loss stopped device work
  error        anything else that is not a numerical result: a refused artifact (hash, stale source, reflection,
               recipe, missing identity), an out-of-domain input, a validation-layer error, a runner failure
After a timeout, device loss or unreaped runner, no further device work runs in this invocation.

Environment: M2V_VALIDATION=0 turns off the validation layer for correctness runs (default on; the layer must be
findable through VK_LAYER_PATH). M2V_RUN_INJECT=timeout|device_lost|hang is passed to the runner to exercise the
failure paths without hanging the GPU. M2V_STDERR_FILE appends each entry's first runner stderr there.
CPU references are numpy float64 (stock cases), exact integer/rational arithmetic (cases/*.metal), or frozen native
bits (precise_rsqrt_*)."""
import hashlib, json, os, signal, struct, subprocess, sys, time
import numpy as np
import m2v_ref

RSQRT_CASES = ("precise_rsqrt_fp32_boundaries", "precise_rsqrt_fp32_old_fail_new_pass", "precise_rsqrt_fp32_special_values",
               "precise_rsqrt_fp32_rounding_boundaries", "precise_rsqrt_scoped_math_unchanged")
ALL = ["activation", "softmax", "gemm", "tilematmul_rt", "tilematmul_h", "tilematmul", "packed_uint3", "aggregate_select",
       "fma_domain", "fma_general", "empty_submit", "warm_dispatch", "waw_repeat", "raw_chain", "controls", *RSQRT_CASES]
if len(sys.argv) < 4:
    print(__doc__.split("\n\n")[0], file=sys.stderr)
    sys.exit(2)
out, runner, spvdir = sys.argv[1:4]
cases = sys.argv[4:] or ["activation", "softmax", "tilematmul"]
T0 = time.time()
rng = np.random.default_rng(7)
res = {}
VALIDATION = os.environ.get("M2V_VALIDATION", "1") != "0"
RESULT_KEYS = ("status", "ok", "metric", "value", "detail", "next", "artifacts", "validation_errors", "timing", "runs", "data")
RUN = {"argv": sys.argv, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": " ".join(os.uname()),
       "runner_sha256": None, "device": None, "float_controls": None, "libraries": {},
       "icd_env": {k: os.environ.get(k) for k in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_LAYER_PATH", "VK_INSTANCE_LAYERS")},
       "validation": VALIDATION, "inject": os.environ.get("M2V_RUN_INJECT"), "stopped": None, "seconds": None}
CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases")  # the sources, to refuse stale modules
FENCE_MS, MARGIN_S = 2000, 10.0   # cases/*.metal fixtures: fence limit per submit, plus the driver's startup allowance


class CaseFail(Exception):
    """A typed non-ok result, raised anywhere inside a case and turned into its result record."""
    def __init__(self, status, detail, next_step=""):
        super().__init__(detail)
        self.status, self.detail, self.next = status, detail, next_step


CUR = {}  # the running case's evidence: artifacts used, validation errors seen, one receipt per runner call


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def supervise(cmd, deadline_s):
    """Run cmd in its own session. Past the deadline, SIGKILL its process group and reap with a second bound.
    -> (exit code or None, stdout, stderr, None | 'timeout' | 'incomplete')."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        so, se = p.communicate(timeout=deadline_s)
        return p.returncode, so, se, None
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            so, se = p.communicate(timeout=5.0)
            return None, so or "", se or "", "timeout"
        except subprocess.TimeoutExpired:  # stuck in the kernel (an uninterruptible driver call): leave it, report it
            return None, "", "", "incomplete"


RUN["runner_sha256"] = sha256(runner) if os.path.isfile(runner) else None
_SEEN = set()
LOCAL = {"select_": "32 1 1", "activation": "256 1 1", "softmax": "256 1 1", "tile_matmul": "32 1 1", "gemm_f32_t8x": "32 1 1",
         "gemm_f32_t32x": "32 2 2", "gemm_f32_t64x": "32 2 2", "packed_uint3_stride12": "64 1 1", "rsqrt_": "64 1 1"}


def run(spv, entry, grid, bufs, push=None, iters=1, dump=None, local=None, warmup=0, timing=False, timestamps=True,
        fence_ms=15000, deadline=60.0):
    """One supervised m2v-run. A correctness run (timing=False) enables the validation layer unless M2V_VALIDATION=0;
    a timing run must not have the layer loaded. timestamps=False records no timestamp queries. Returns the runner's
    JSON result plus 'us' (per-dispatch GPU time, None without timestamps); raises CaseFail on anything but ok."""
    if RUN["stopped"]:
        raise CaseFail("incomplete", f"not run: device work stopped after {RUN['stopped']}")
    loc = (local or next((v for k, v in LOCAL.items() if entry.startswith(k)), None) or "").split()
    cmd = [runner, spv, entry, *map(str, grid), "--iters", str(iters), "--warmup", str(warmup), "--timeout-ms", str(fence_ms)]
    cmd += ["--local", *loc] if loc else []
    cmd += ([] if timestamps else ["--no-timestamps"]) + ([] if timing or not VALIDATION else ["--validation"])
    if push is not None:
        pf = os.path.join(out, entry + ".push")
        open(pf, "wb").write(push)
        cmd += ["--push", pf]
    for b in bufs:
        cmd += ["--buf", b]
    for d in ([dump] if isinstance(dump, str) else dump or []):  # one "INDEX:PATH" or a list of them
        target = d.split(":", 1)[1]
        if os.path.exists(target):
            os.remove(target)  # a failed run must not leave an earlier result to compare
        cmd += ["--dump", d]
    code, so, se, cut = supervise(cmd, deadline)
    receipt = {"argv": cmd[1:], "deadline_s": deadline, "status": cut, "exit": code}
    CUR.setdefault("runs", []).append(receipt)
    if os.environ.get("M2V_STDERR_FILE") and entry not in _SEEN:
        _SEEN.add(entry)
        with open(os.environ["M2V_STDERR_FILE"], "a") as f:
            f.write(f"=== {entry} grid={grid}\n{se}\n")
    if cut:
        RUN["stopped"] = f"{entry}: runner {'killed at' if cut == 'timeout' else 'not reaped after'} the {deadline:.0f} s deadline"
        raise CaseFail(cut, RUN["stopped"], "check the GPU host (dmesg) before running more device work")
    lines = [l for l in so.splitlines() if l.startswith('{"m2v_run"')]
    if not lines:
        last = (se.strip().splitlines() or ["no output"])[-1]
        raise CaseFail("error", f"{spv}: runner exit {code} without a result line: {last}", "rebuild m2v-run from this checkout")
    r = json.loads(lines[-1])
    receipt.update(status=r["status"], required_features=r["required_features"], validation_errors=r["validation"]["errors"],
                   validation_layer_loaded=r["validation"]["layer_loaded"], wall_us=r["timing"]["wall_us"], gpu_us=r["timing"]["gpu_us"])
    identify(r)
    if r["status"] != "ok":
        if r["status"] in ("timeout", "device_lost"):
            RUN["stopped"] = f"{entry}: {r['status']}" + (" (injected)" if r["inject"] else "")
        hint = {"unsupported": "the device or ICD lacks what the module needs", "timeout": "check the GPU host (dmesg)",
                "device_lost": "check the GPU host (dmesg); keep the evidence"}.get(r["status"], "")
        if r["exit"] == 8:
            hint = "the reflection does not describe this module: recompile both with m2v-compile"
        raise CaseFail(r["status"], f"{os.path.basename(spv)}: {r['detail']}" + (" (injected)" if r["inject"] else ""), hint)
    if timing and r["validation"]["layer_loaded"]:
        raise CaseFail("error", "the validation layer is loaded in a timing run", "unset VK_INSTANCE_LAYERS for timing")
    if not timing and VALIDATION:
        CUR["validation_errors"] = (CUR.get("validation_errors") or 0) + r["validation"]["errors"]
        if r["validation"]["errors"]:
            first = next((l for l in se.splitlines() if l.startswith("validation:")), "")
            raise CaseFail("error", f"{r['validation']['errors']} validation errors in {entry}: {first[:200]}")
    legacy = [l for l in so.splitlines() if l.startswith("iters=")]
    r["us"] = float(legacy[0].split("per_dispatch_us=")[1].split()[0]) if legacy else None
    r["stderr"] = se.strip()
    return r


def identify(r):
    """Bind the run to one device and driver: the first result sets RUN, every later one must match it."""
    if RUN["device"] is None and r["device"]:
        RUN["device"], RUN["float_controls"] = r["device"], r["float_controls"]
        RUN["libraries"] = {p: sha256(p) if os.path.isfile(p) else None for p in r["libraries"]}
    if r["device"] and (r["device"]["name"], r["device"]["driver_info"]) != (RUN["device"]["name"], RUN["device"]["driver_info"]):
        raise CaseFail("error", f"device changed mid-run: {r['device']['name']} {r['device']['driver_info']}")
    if r["device"] and r["device"]["type"] == "cpu":
        raise CaseFail("unsupported", f"{r['device']['name']} is a software Vulkan device; a physical GPU check needs a GPU",
                       "select the GPU with M2V_DEV or VK_DRIVER_FILES")
    if r["device"] and not [p for p in r["libraries"] if "VkLayer" not in p and "libvulkan.so" not in p]:
        raise CaseFail("error", "the loaded ICD library is not identifiable from the runner's memory map",
                       "a physical check needs the runner on Linux, where it reads /proc/self/maps")


def timed(spv, entry, grid, bufs, push=None):
    """Stock cases: pilot with 1 dispatch, then size the batch so the submit stays near 2 s (well under the 15 s fence)."""
    p1 = run(spv, entry, grid, bufs, push, 1, timing=True)
    wall1 = p1["timing"]["wall_us"]  # one-dispatch wall clock includes launch latency, so it over-estimates the cost
    iters = int(max(1, min(500, 2e6 / max(wall1, 1.0))))
    t = run(spv, entry, grid, bufs, push, iters, timing=True)
    ts_per, wall_per = t["us"], t["timing"]["wall_us"] / iters
    # GPU timestamps can under-read (seen on the fork ICD); the wall clock of the whole submit is the conservative figure.
    per = max(ts_per, wall_per) if iters < 50 else wall_per
    return per, (f"iters={iters} est_submit_s={iters * wall1 / 1e6:.2f} actual_submit_s={t['timing']['wall_us'] / 1e6:.2f} "
                 f"ts_per_us={ts_per:.2f} wall_per_us={wall_per:.2f}")


def w(name, arr):
    p = os.path.join(out, name)
    arr.tofile(p)
    return p


def silu(x):
    return x / (1.0 + np.exp(-x))


# ---- precise_rsqrt_* (cases/precise_rsqrt) -------------------------------------------------------------------------

# Frozen Irvine M1 capture (macOS 27.0.1 26A434, Metal 3.0 safe math): sha256 of the whole 8,448-word file. These bits are
# the expected output of the compatibility verdict; any other native file is refused, not scored.
RSQRT_IRVINE_SHA256 = "104d7c9bdd0881ee6e47d401d7defaa35e6d9d5b5506eab14b92fd2958547e4c"
RSQRT_IRVINE_PATH = os.path.join("docs", "repro", "precise-rsqrt", "native-irvine", "native.safe_msl30.out.u32le.bin")


def rsqrt_special_rule(b):
    """Frozen special-value predicate for one non-positive-normal input (docs/precise-rsqrt.md, "Frozen verdict rules").
    Returns (rule, check) or None when the input is only characterized. Positive normals use the exact-bits rule instead.
    NaN payload and sign are never required: neither Metal nor Vulkan specifies them."""
    sign, exp, man = b >> 31, (b >> 23) & 0xFF, b & 0x7FFFFF
    def quiet_nan(o):
        return (o >> 23) & 0xFF == 0xFF and o & 0x400000 != 0
    if exp == 0xFF and man:
        return "nan -> quiet nan", quiet_nan
    if exp == 0xFF:
        return ("-inf -> quiet nan", quiet_nan) if sign else ("+inf -> +0", lambda o: o == 0x00000000)
    if exp == 0 and man == 0:
        return ("-0 -> -inf", lambda o: o == 0xFF800000) if sign else ("+0 -> +inf", lambda o: o == 0x7F800000)
    if exp == 0:
        return None if sign else ("+subnormal -> +inf (flushed)", lambda o: o == 0x7F800000)
    return ("negative -> quiet nan", quiet_nan) if sign else None


def rsqrt_verdict(inputs, primary, got, expected):
    """Compatibility verdict against the frozen Irvine bits: every primary output bit-exact (no tolerance, no allowed ULP)
    and every required special predicate true. Mathematical error is reported elsewhere and never enters this verdict."""
    finite = [i for i in range(primary) if int(got[i]) != int(expected[i])]
    failed, characterized = [], {}
    for i in range(primary, len(inputs)):
        rule = rsqrt_special_rule(inputs[i])
        if rule is None:
            characterized[f"{inputs[i]:08x}"] = f"{int(got[i]):08x}"
        elif not rule[1](int(got[i])):
            failed.append({"input_bits": f"{inputs[i]:08x}", "rule": rule[0], "got": f"{int(got[i]):08x}"})
    first = None if not finite else {"input_bits": f"{inputs[finite[0]]:08x}", "got": f"{int(got[finite[0]]):08x}",
                                     "expected": f"{int(expected[finite[0]]):08x}"}
    return {"verdict": "pass" if not finite and not failed else "fail", "finite_mismatches": len(finite), "first_finite_mismatch": first,
            "special_failures": failed, "characterized_only": characterized}


# SHA256 of the recorded old-control module rebuilt by cases/precise_rsqrt/lower.sh into base/a_shim/rsqrt_precise.spv.
# The old half of precise_rsqrt_fp32_old_fail_new_pass runs only this module; generated SPIR-V is not checked in.
RSQRT_OLD_SHIM_SHA256 = "272624f568ed8f01e95c6e2a5d09d57df4998850d4a356e173df47534b6dec6f"
# Half-propagation fixture: xorshift32 seed and the sha256 of its padded s, xw and expected words, frozen at first build.
RSQRT_HALF_SEED = 0x124F16
RSQRT_HALF_SHA256 = "54d7f4c27808faeea5c909d7b558bd2f713af8c838fee1e45f827512a6893297"
RSQRT_SENTINEL = 0xA5A5A5A5
_RSQRT = {}  # corpus, native bits and one device result per module, shared by the precise_rsqrt cases


def rsqrt_common():
    """Frozen corpus, padded device input, frozen Irvine bits and exact references, or an "incomplete: ..." string.
    The corpus must match its generator byte for byte and the expected bits must be the frozen Irvine file."""
    if "common" in _RSQRT:
        return _RSQRT["common"]
    import hashlib
    import m2v_rsqrt_corpus as corpus
    here = os.path.dirname(os.path.abspath(__file__))
    fixture = os.path.join(here, "cases", "precise_rsqrt")
    bad = corpus.check(fixture)
    if bad:
        _RSQRT["common"] = "incomplete: frozen corpus mismatch " + ", ".join(bad)
        return _RSQRT["common"]
    inputs = corpus.load_inputs(fixture)
    manifest = json.load(open(os.path.join(fixture, "manifest.json")))
    n, primary = len(inputs), manifest["counts"]["primary"]
    padded = np.array(corpus.padded(inputs), np.uint32)
    native = os.environ.get("M2V_RSQRT_NATIVE") or os.path.join(here, RSQRT_IRVINE_PATH)
    raw = open(native, "rb").read() if os.path.exists(native) else None
    if raw is None or hashlib.sha256(raw).hexdigest() != RSQRT_IRVINE_SHA256:
        _RSQRT["common"] = "incomplete: " + ("missing" if raw is None else "refused: not the frozen Irvine capture") + " " + native
        return _RSQRT["common"]
    nat = np.frombuffer(raw, np.uint32)[:n]
    if rsqrt_verdict(inputs, primary, nat, nat)["special_failures"]:
        _RSQRT["common"] = "incomplete: frozen predicates disagree with the frozen native bits"
        return _RSQRT["common"]
    refs = np.array([corpus.exact_rsqrt_bits(int(b)) for b in inputs[:primary]], np.int64)
    d = nat[:primary].astype(np.int64) - refs
    info = {"path": native, "output_sha256": hashlib.sha256(nat.tobytes()).hexdigest(), "required_predicates_hold": True,
            "distance_from_exact_nearest_even": {str(v): int(k) for v, k in zip(*np.unique(d, return_counts=True))}}
    _RSQRT["common"] = {"inputs": inputs, "manifest": manifest, "n": n, "primary": primary, "padded": padded,
                        "in_path": w("rsqrt_in.u32le.bin", padded), "native": nat, "native_info": info, "refs": refs,
                        "inputs_sha256": hashlib.sha256(padded[:n].tobytes()).hexdigest()}
    return _RSQRT["common"]


def spv_shape(dis):
    """Static facts about a module: the defining op of the InverseSqrt operand (None if there is none), whether a word
    loaded from the binding-0 buffer is used by any instruction (a constant-folded result uses none), and the defining
    op and type of every stored value."""
    import re
    def definer(v):
        d = re.search(r"^\s*" + re.escape(v) + r" = (Op\w+)(?: (%\w+))?", dis, re.M)
        return None if not d else (d.group(1) if d.group(1) != "OpSelect" else d.group(1) + " " + d.group(2))
    m = re.search(r"InverseSqrt (%\w+)", dis)
    var = re.search(r"OpDecorate (%\w+) Binding 0\b", dis)
    chains = set(re.findall(r"^\s*(%\w+) = OpAccessChain %\w+ " + re.escape(var.group(1)) + r"\b", dis, re.M)) if var else set()
    loads = [v for v, src in re.findall(r"^\s*(%\w+) = OpLoad %\w+ (%\w+)", dis, re.M) if src in chains]
    return {"inverse_sqrt_operand_defined_by": definer(m.group(1)) if m else None,
            "loads_input": any(len(re.findall(re.escape(v) + r"\b", dis)) > 1 for v in loads),
            "store_defined_by": sorted({definer(v) for v in re.findall(r"OpStore %\w+ (%\w+)", dis)})}


def rsqrt_dispatch(spv, entry, ins, n_out, n):
    """One dispatch of spv over input files ins (bindings 0..) plus n_out sentinel-filled outputs. Returns the record and
    the first n words of each output, or None when the run failed or custody broke (an input changed, or a scored lane
    still holds the sentinel): such bits cannot be attributed to the frozen inputs. Cached per module."""
    import hashlib
    if (spv, entry) in _RSQRT:
        return _RSQRT[(spv, entry)]
    rec, bits = {"spv": spv}, None
    if not os.path.exists(spv):
        rec["status"] = "incomplete: module not built"
        _RSQRT[(spv, entry)] = rec, None
        return rec, None
    stem = spv[:-4]
    refl = json.load(open(stem + ".json"))
    regions = refl.get("push_constant_regions", {})
    push = bytes(max([r["offset"] + r["size"] for r in regions.values()], default=0)) or None
    rec.update(spv_sha256=hashlib.sha256(open(spv, "rb").read()).hexdigest(), **spv_shape(open(stem + ".dis").read()))
    tag = "rsqrt_" + os.path.relpath(stem, spvdir).replace(os.sep, "_").replace(".", "_")
    words = len(np.fromfile(ins[0], np.uint32))
    outs = [os.path.join(out, f"{tag}.out{k}.u32le.bin") for k in range(n_out)]
    backs = [os.path.join(out, f"{tag}.in{k}_after.u32le.bin") for k in range(len(ins))]
    sent = [w(f"{tag}.sentinel{k}.bin", np.full(words, RSQRT_SENTINEL, np.uint32)) for k in range(n_out)]
    dumps = [f"{len(ins) + k}:{o}" for k, o in enumerate(outs)] + [f"{k}:{b}" for k, b in enumerate(backs)]
    try:
        r = run(spv, entry, (words // 64, 1, 1), list(ins) + sent, push, 1, dump=dumps)
    except CaseFail as e:  # the supervised runner's typed outcome, kept as the record's status prefix
        rec["status"] = ("incomplete: runner failed: " if e.status == "error" else e.status + ": ") + e.detail
        r = None
    if r is not None:
        got = [np.fromfile(o, np.uint32) for o in outs]
        kept = all(np.array_equal(np.fromfile(b, np.uint32), np.fromfile(i, np.uint32)) for b, i in zip(backs, ins))
        unwritten = sum(int(np.sum(g[:n] == RSQRT_SENTINEL)) for g in got)
        rec.update(runner_stderr=r["stderr"], input_buffers_unchanged=kept, unwritten_lanes=unwritten,
                   output_sha256=[hashlib.sha256(g[:n].tobytes()).hexdigest() for g in got])
        rec["per_dispatch_us"], rec["wall_us"] = r["us"], r["timing"]["wall_us"]  # m2v-run's own figures; not a separate timer
        if not kept or unwritten:
            rec["status"] = "incomplete: buffer custody (input changed or unwritten lanes)"
        else:
            rec["status"], bits = "ran", [g[:n] for g in got]
    _RSQRT[(spv, entry)] = rec, bits
    return rec, bits


def rsqrt_layer(c, stem, entry, strict):
    """Run one scalar rsqrt module over the corpus and score it against the frozen Irvine bits. strict keeps the Phase 0
    shape rule for the uncorrected reductions (the InverseSqrt operand is a runtime OpBitcast load); otherwise the module
    only has to use a word loaded from the input buffer, which is how a corrected shader without InverseSqrt is admitted."""
    rec, bits = rsqrt_dispatch(os.path.join(spvdir, stem + ".spv"), entry, [c["in_path"]], 1, c["n"])
    rec = dict(rec)
    if bits is not None and (rec["inverse_sqrt_operand_defined_by"] != "OpBitcast" if strict else not rec["loads_input"]):
        rec["status"] = "rejected: " + ("InverseSqrt operand is not a runtime-loaded value" if strict else
                                        "no word loaded from the input buffer is used")
        bits = None
    if bits is not None:
        b, primary = bits[0], c["primary"]
        d = b[:primary].astype(np.int64) - c["refs"]  # exact-result distance in binary32 steps; every primary result is positive normal
        rec["distance_from_exact_nearest_even"] = {str(v): int(k) for v, k in zip(*np.unique(d, return_counts=True))}
        rec["vs_native"] = rsqrt_diff(c, b, c["native"])
        rec["compatibility"] = rsqrt_verdict(c["inputs"], primary, b, c["native"])
        bits = b
    return rec, bits


def rsqrt_diff(c, a, b):
    idx = np.nonzero(a != b)[0]
    first = None if not len(idx) else {"index": int(idx[0]), "input_bits": f"{c['inputs'][idx[0]]:08x}", "a": f"{a[idx[0]]:08x}", "b": f"{b[idx[0]]:08x}"}
    p = c["primary"]
    return {"differ_primary": int(np.sum(a[:p] != b[:p])), "differ_specials": int(np.sum(a[p:] != b[p:])), "first": first}


def verdict_of(rec):
    return rec["compatibility"]["verdict"] if "compatibility" in rec else rec["status"]


def precise_rsqrt_fp32_boundaries():
    """Scalar FP32 rsqrt through the lowering layers on one device, scored by the frozen verdict rules. The case verdict
    is the shim_precise layer's (the translated Metal path). direct_opencl and glsl_inversesqrt are the uncorrected
    reductions and are reported only. clspv PR 1682 is not dispatched; its failure receipt stays under phase1/."""
    c = rsqrt_common()
    if isinstance(c, str):
        return {"status": c}
    result = {"inputs": c["n"], "primary": c["primary"], "inputs_sha256": c["inputs_sha256"], "native": c["native_info"], "layers": {}}
    bits = {}
    for name, stem, entry, strict in (("shim_precise", "a_shim/rsqrt_precise", "rsqrt_precise", False),
                                      ("direct_opencl", "b_direct/rsqrt_direct", "rsqrt_direct", True),
                                      ("glsl_inversesqrt", "c_glsl/rsqrt_inversesqrt", "rsqrt_inversesqrt", True)):
        result["layers"][name], b = rsqrt_layer(c, stem, entry, strict)
        if b is not None:
            bits[name] = b
    names = list(bits)
    result["layer_pairs"] = {f"{a}__{b}": rsqrt_diff(c, bits[a], bits[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    result["status"] = verdict_of(result["layers"]["shim_precise"])
    return result


def rsqrt_half_fixture(c):
    """Public half-propagation lanes: s is a primary corpus input whose frozen Irvine inverse inv lies in [2^-6, 2^6];
    x is a positive normal half for which half(x * inv) != half(x * nextup(inv)), chosen by xorshift32; w is a half in
    [0.5, 2). Expected n = half(x * inv) and y = half(w * n) are host IEEE float32 and round-to-nearest-even half
    arithmetic on the Irvine inverse. Lanes whose n or y is not a finite normal half are skipped. No model data."""
    import hashlib
    import m2v_rsqrt_corpus as corpus
    halves = np.arange(0x0400, 0x7C00, dtype=np.uint16).view(np.float16).astype(np.float32)
    state, s, xw, exp = RSQRT_HALF_SEED, [], [], []
    for i in range(c["primary"]):
        inv = np.uint32(c["native"][i]).view(np.float32)
        if not 2.0 ** -6 <= inv <= 2.0 ** 6:
            continue
        with np.errstate(over="ignore"):  # products past 65504 become inf halves and are never chosen
            n0, n1 = (halves * inv).astype(np.float16), (halves * np.nextafter(inv, np.float32(np.inf))).astype(np.float16)
        ok = np.nonzero((n0 != n1) & (n0 >= 2.0 ** -14) & np.isfinite(n0))[0]
        if not len(ok):
            continue
        state = corpus.xorshift32(state)
        x = np.float16(halves[ok[state % len(ok)]])
        state = corpus.xorshift32(state)
        wt = np.uint16(0x3800 + state % 0x800).view(np.float16)
        n = np.float16(np.float32(x) * inv)
        y = np.float16(np.float32(wt) * np.float32(n))
        if not (np.isfinite(y) and y >= 2.0 ** -14):
            continue
        s.append(c["inputs"][i])
        xw.append(int(x.view(np.uint16)) | int(wt.view(np.uint16)) << 16)
        exp.append(int(n.view(np.uint16)) | int(y.view(np.uint16)) << 16)
    rows = len(s)
    pad = -(-rows // 64) * 64 - rows
    s, xw, exp = (np.array(a + [v] * pad, np.uint32) for a, v in ((s, 0x3F800000), (xw, 0x3C003C00), (exp, 0x3C003C00)))
    digest = hashlib.sha256(s.tobytes() + xw.tobytes() + exp.tobytes()).hexdigest()
    return rows, s, xw, exp, digest


def rsqrt_half(c):
    """The half-propagation fixture through the base-shim and corrected-shim modules."""
    rows, s, xw, exp, digest = rsqrt_half_fixture(c)
    res = {"rows": rows, "seed": RSQRT_HALF_SEED, "fixture_sha256": digest}
    if RSQRT_HALF_SHA256 and digest != RSQRT_HALF_SHA256:
        res["status"] = "incomplete: half fixture differs from its frozen digest"
        return res
    ins = [w("rsqrt_half_s.u32le.bin", s), w("rsqrt_half_xw.u32le.bin", xw)]
    for name, stem in (("old", "base/f_half/rsqrt_half_prop"), ("new", "f_half/rsqrt_half_prop")):
        rec, bits = rsqrt_dispatch(os.path.join(spvdir, stem + ".spv"), "rsqrt_half_prop", ins, 1, rows)
        rec = {k: rec[k] for k in ("spv", "status", "spv_sha256", "per_dispatch_us", "wall_us") if k in rec}
        if bits is not None:
            got = bits[0]
            bad = np.nonzero(got != exp[:rows])[0]
            rec.update(mismatches=int(len(bad)), pre_weight_mismatches=int(np.sum((got ^ exp[:rows]) & 0xFFFF != 0)),
                       first=None if not len(bad) else {"s_bits": f"{s[bad[0]]:08x}", "xw": f"{xw[bad[0]]:08x}",
                                                        "got": f"{got[bad[0]]:08x}", "expected": f"{exp[bad[0]]:08x}"})
        res[name] = rec
    return res


def precise_rsqrt_fp32_old_fail_new_pass():
    """The frozen Phase 0 module (base shim) must still fail with finite mismatches, the corrected shim must pass the
    same frozen contract, and the uncorrected reductions must still fail. FP32 bits come first; only then the
    half-propagation fixture, where the old module must differ and the corrected one must match."""
    c = rsqrt_common()
    if isinstance(c, str):
        return {"status": c}
    old, _ = rsqrt_layer(c, "base/a_shim/rsqrt_precise", "rsqrt_precise", False)
    new, _ = rsqrt_layer(c, "a_shim/rsqrt_precise", "rsqrt_precise", False)
    red = {n: rsqrt_layer(c, st, e, True)[0] for n, st, e in (("direct_opencl", "b_direct/rsqrt_direct", "rsqrt_direct"),
                                                             ("glsl_inversesqrt", "c_glsl/rsqrt_inversesqrt", "rsqrt_inversesqrt"))}
    layers = {"old_shim": old, "new_shim": new, **red}
    checks = {"old_module_is_phase0": old.get("spv_sha256") == RSQRT_OLD_SHIM_SHA256,
              "old_fails": verdict_of(old) == "fail" and old["compatibility"]["finite_mismatches"] > 0,
              "new_passes": verdict_of(new) == "pass",
              "reductions_still_fail": all(verdict_of(r) == "fail" for r in red.values())}
    result = {"layers": {k: {f: v[f] for f in ("spv_sha256", "status", "compatibility", "distance_from_exact_nearest_even",
                                               "per_dispatch_us", "wall_us") if f in v}
                         for k, v in layers.items()}, "checks": checks}
    missing = [k for k, v in layers.items() if "compatibility" not in v]
    if missing:
        result["status"] = "incomplete: " + ", ".join(f"{k} {layers[k]['status']}" for k in missing)
        return result
    if not all(checks.values()):
        result["half"], result["status"] = "not run: FP32 checks failed first", "fail"
        return result
    half = result["half"] = rsqrt_half(c)
    if "mismatches" not in half.get("old", {}) or "mismatches" not in half.get("new", {}):
        result["status"] = "incomplete: half fixture " + half.get("status", "did not run on both modules")
        return result
    checks["half_old_differs"] = half["old"]["mismatches"] > 0
    checks["half_new_exact"] = half["new"]["mismatches"] == 0
    result["status"] = "pass" if all(checks.values()) else "fail"
    return result


def precise_rsqrt_fp32_special_values():
    """Required special-value predicates on the corrected shim, and the structural reason they hold: the stored value
    is an integer OpSelect on the input bits, so no special result comes from an InverseSqrt whose specials are undefined
    without float controls. Negative subnormals are characterized only."""
    c = rsqrt_common()
    if isinstance(c, str):
        return {"status": c}
    rec, bits = rsqrt_layer(c, "a_shim/rsqrt_precise", "rsqrt_precise", False)
    if bits is None:
        return {"status": rec["status"]}
    comp, p = rec["compatibility"], c["primary"]
    lanes = {f"{c['inputs'][i]:08x}": f"{int(bits[i]):08x}" for i in range(p, c["n"])}
    required = sum(rsqrt_special_rule(b) is not None for b in c["inputs"][p:])
    checks = {"required_predicates_hold": not comp["special_failures"], "store_is_integer_select": rec["store_defined_by"] == ["OpSelect %uint"]}
    return {"required": required, "special_failures": comp["special_failures"], "characterized_only": comp["characterized_only"],
            "outputs": lanes, "store_defined_by": rec["store_defined_by"], "checks": checks,
            "status": "pass" if all(checks.values()) else "fail"}


def precise_rsqrt_fp32_rounding_boundaries():
    """Exact Irvine bits on the midpoint-neighbor inputs: for each of the 504 manifest rows, the nearest-even preimage of
    an output rounding midpoint and two neighbors each side. The base shim on the same lanes is reported only."""
    c = rsqrt_common()
    if isinstance(c, str):
        return {"status": c}
    where = {b: i for i, b in enumerate(c["inputs"][:c["primary"]])}
    want = sorted({r["nearest_even_input_bits"] + d for r in c["manifest"]["midpoints"] for d in range(-2, 3)})
    idx = np.array([where[b] for b in want if b in where], np.int64)
    res = {"rows": len(c["manifest"]["midpoints"]), "inputs": len(want), "found": len(idx)}
    for name, stem in (("new_shim", "a_shim/rsqrt_precise"), ("old_shim", "base/a_shim/rsqrt_precise")):
        rec, bits = rsqrt_layer(c, stem, "rsqrt_precise", False)
        if bits is None:
            res[name] = {"status": rec["status"]}
            continue
        bad = idx[bits[idx] != c["native"][idx]]
        d = bits[idx].astype(np.int64) - c["refs"][idx]
        res[name] = {"mismatches": int(len(bad)), "first": None if not len(bad) else f"{c['inputs'][bad[0]]:08x}",
                     "distance_from_exact_nearest_even": {str(v): int(k) for v, k in zip(*np.unique(d, return_counts=True))}}
    if "mismatches" not in res["new_shim"]:
        res["status"] = res["new_shim"]["status"]
    else:
        res["status"] = "pass" if len(idx) == len(want) and res["new_shim"]["mismatches"] == 0 else "fail"
    return res


def precise_rsqrt_scoped_math_unchanged():
    """Unqualified rsqrt (scalar and float4), fast::rsqrt, and fma (scalar and float4) must stay byte-identical
    between the base shim and the current shim under default clspv fma and under --use-native-builtins=fma.
    The case records whether that selection is observable. precise::rsqrt compiled as a_shim/rsqrt_precise.nativefma
    is a separate claim: missing the frozen Irvine bits is status unsupported, not a failure hidden inside this pass.
    The parent passes only when the selection probe passes and that status is exactly unsupported. A match against
    Irvine fails the parent, because the rejection disappeared and the contract changed."""
    c = rsqrt_common()
    if isinstance(c, str):
        return {"status": c}
    names = ("rsqrt", "rsqrt_float4", "fast_rsqrt", "fma", "fma_float4")
    res, ok, bits = {"selections": {}}, True, {}
    for sel, suffix in (("default", ""), ("native_fma", ".nativefma")):
        r = res["selections"][sel] = {}
        for side, stem in (("base", "base/e_scope/rsqrt_scope"), ("current", "e_scope/rsqrt_scope")):
            rec, b = rsqrt_dispatch(os.path.join(spvdir, stem + suffix + ".spv"), "rsqrt_scope", [c["in_path"]], 5, c["n"])
            r[side] = {k: rec[k] for k in ("spv_sha256", "status", "output_sha256") if k in rec}
            bits[(sel, side)] = b
        r["same_module"] = r["base"].get("spv_sha256") is not None and r["base"].get("spv_sha256") == r["current"].get("spv_sha256")
        if bits[(sel, "base")] is None or bits[(sel, "current")] is None:
            res["status"] = "incomplete: " + "; ".join(f"{sel} {s} {r[s]['status']}" for s in ("base", "current"))
            return res
        r["outputs_equal"] = {nm: bool(np.array_equal(x, y)) for nm, x, y in zip(names, bits[(sel, "base")], bits[(sel, "current")])}
        ok = ok and r["same_module"] and all(r["outputs_equal"].values())
    res["fma_selection_observable"] = {nm: int(np.sum(x != y)) for nm, x, y in
                                       zip(names, bits[("default", "current")], bits[("native_fma", "current")])}
    rec, _ = rsqrt_layer(c, "a_shim/rsqrt_precise.nativefma", "rsqrt_precise", False)
    claim = {k: rec[k] for k in ("spv_sha256", "status", "compatibility") if k in rec}
    comp = rec.get("compatibility")
    if comp is None:
        claim["status"] = rec.get("status", "incomplete")
    elif comp["verdict"] == "pass":
        claim["status"] = "pass"
    else:
        claim["status"] = "unsupported"  # misses Irvine: unsupported contract, not a parent pass over a nested fail
    res["precise_under_native_fma"] = claim
    if comp is None:
        res["status"] = claim["status"]
    elif ok and claim["status"] == "unsupported":
        res["status"] = "pass"
    else:
        res["status"] = "fail"
    return res


def rsqrt_result(rec):
    """A precise_rsqrt_* case record as a typed result (see the module docstring); the record itself goes under data."""
    s = str(rec.get("status"))
    word, _, why = s.partition(":")
    status = {"pass": "ok", "fail": "mismatch", "incomplete": "incomplete", "timeout": "timeout",
              "device_lost": "device_lost"}.get(word)
    if word == "unsupported" and why:  # the runner or device could not run a module, not a nested contract status
        status = "unsupported"
    return {"status": status or "error", "metric": "verdict", "value": s, "data": rec,
            "detail": "" if status == "ok" else s, "next": "" if status == "ok" else "see docs/precise-rsqrt.md"}


# ---- m2v-compile artifacts (cases/*.metal) -------------------------------------------------------------------------

COMPILE = {"fma_native": "--msl cases/fma_boundaries.metal --name fma_native --native-builtins fma",
           "fma_software": "--msl cases/fma_boundaries.metal --name fma_software",
           "waw_affine": "--msl cases/dispatch_attribution.metal --name waw_affine",
           "raw_lcg": "--msl cases/dispatch_attribution.metal --name raw_lcg",
           "packed_uint3_stride12": "--msl cases/packed_uint3_stride12.metal"}


def artifact(name, recipe="none", directory=None):
    """SPVDIR/NAME.spv with its m2v-compile reflection NAME.json, refused unless the pair identifies itself: the
    module's sha256 equals the reflection's module_sha256, the entry and native-builtins recipe are the expected
    ones, and the compiler identity is present. -> (spv path, reflection)."""
    d = directory or spvdir
    spv, js = os.path.join(d, name + ".spv"), os.path.join(d, name + ".json")
    how = f"python3 tools/m2v-compile {COMPILE.get(name, '--msl cases/... --name ' + name)} --out {d}"
    if not (os.path.isfile(spv) and os.path.isfile(js)):
        raise CaseFail("error", f"{spv} or its .json is missing", how)
    try:
        doc = json.load(open(js))
        tc = doc["toolchain"]
        ident = {"module": name + ".spv", "sha256": doc["module_sha256"], "json_sha256": sha256(js),
                 "native_builtins": tc["native_builtins"], "clspv_sha256": tc["clspv_sha256"],
                 "clspv_markers": tc["clspv_markers"], "kernel": doc["kernel"]["name"], "source": doc["source"]}
    except (ValueError, KeyError, TypeError) as e:
        raise CaseFail("error", f"{js} lacks required identity ({e}); compiled by an older m2v-compile?", how)
    got = sha256(spv)
    if got != ident["sha256"]:
        raise CaseFail("error", f"{name}.spv sha256 {got[:12]} differs from its reflection's module_sha256 "
                                f"{ident['sha256'][:12]}: corrupted or stale artifact", how)
    case_src = os.path.join(CASES, ident["source"]["file"])
    if os.path.isfile(case_src) and sha256(case_src) != ident["source"]["sha256"]:
        raise CaseFail("error", f"{name} is stale: cases/{ident['source']['file']} changed since it was compiled", how)
    if ident["kernel"] != name:
        raise CaseFail("error", f"{js} describes kernel {ident['kernel']!r}, not {name!r}", how)
    if ident["native_builtins"] != recipe:
        raise CaseFail("error", f"{name} was compiled with native_builtins={ident['native_builtins']}, the case needs {recipe}", how)
    CUR.setdefault("artifacts", []).append(ident)
    return spv, doc


def bind(doc, bufs, pods):
    """Buffers in binding order and the push block, both from the reflection. bufs: {metal_name: path};
    pods: {metal_name: bytes}. m2v-run binds set 0, 0..n-1, and sets the workgroup size through spec ids 0, 1, 2.
    -> (buffer paths in binding order, push bytes, {metal_name: --buf index} for --dump)."""
    args = doc["kernel"]["args"]
    sb = sorted((a for a in args if a["kind"] == "storage_buffer"), key=lambda a: a["binding"])
    pc = [a for a in args if a["kind"] == "pod_push_constant"]
    have = sorted((a.get("metal_name", "?"), a["kind"]) for a in args)
    want = sorted([(n, "storage_buffer") for n in bufs] + [(n, "pod_push_constant") for n in pods])
    if have != want:
        raise CaseFail("error", f"reflection args {have} differ from the case's {want}", "recompile the module and its reflection together")
    if [a["set"] for a in sb] != [0] * len(sb) or [a["binding"] for a in sb] != list(range(len(sb))):
        raise CaseFail("unsupported", "storage buffers are not set 0, bindings 0..n-1, which m2v-run requires")
    if doc.get("workgroup_size_spec_constant_ids") != [0, 1, 2]:
        raise CaseFail("unsupported", "workgroup size is not spec constants 0, 1, 2, which m2v-run --local requires")
    ends = [r["offset"] + r["size"] for r in doc.get("push_constant_regions", {}).values()] + [a["offset"] + a["size"] for a in pc]
    push = bytearray(max(ends, default=0))  # clspv's own regions stay zero: a dispatch at offset 0
    for a in pc:
        v = pods[a["metal_name"]]
        if len(v) != a["size"]:
            raise CaseFail("error", f"push value {a['metal_name']} is {len(v)} bytes, reflection says {a['size']}")
        push[a["offset"]:a["offset"] + a["size"]] = v
    return [bufs[a["metal_name"]] for a in sb], bytes(push), {a["metal_name"]: i for i, a in enumerate(sb)}


def gemm_bind(kern, regions, pods):
    """The gemm case's argument walk checked against the reflection, where bind() cannot describe the 15-argument
    uzu signature. A module that does not match the contract gets a typed refusal instead of a StopIteration, a
    KeyError or a misplaced push write. -> (args by binding, --buf index of the output, push block size)."""
    binds = sorted((a for a in kern["args"] if a["kind"] in ("storage_buffer", "uniform_buffer")), key=lambda a: a["binding"])
    c_index = next((i for i, a in enumerate(binds) if a["ordinal"] == 2), None)
    if c_index is None:
        raise CaseFail("error", "gemm's reflection has no buffer argument at ordinal 2 (the output d)")
    pods_ref = [a for a in kern["args"] if a["kind"] == "pod_push_constant"]
    for a in pods_ref:
        if a["ordinal"] not in pods or a["size"] != 4:
            raise CaseFail("error", f"gemm's POD argument at ordinal {a.get('ordinal')} is {a.get('size')} bytes; "
                                    f"the case pushes one u32 each for ordinals {sorted(pods)}")
    ends = [r["offset"] + r["size"] for r in regions.values()] + [a["offset"] + a["size"] for a in pods_ref]
    return binds, c_index, max(ends, default=0)


def same(got, ref):
    """Bitwise equality, element by element (no tolerance). -> (True, None) or (False, where the first difference is)."""
    got, ref = np.asarray(got), np.asarray(ref)
    if got.dtype != ref.dtype or got.shape != ref.shape:
        return False, f"{got.size} {got.dtype} values, expected {ref.size} {ref.dtype}"
    differ = np.flatnonzero((got.view(np.uint8).reshape(got.size, -1) != ref.view(np.uint8).reshape(ref.size, -1)).any(1))
    if differ.size == 0:
        return True, None
    i = int(differ[0])
    return False, f"index {i}: expected {ref.ravel()[i]} got {got.ravel()[i]} ({differ.size} of {got.size} differ)"


# ---- FMA: both recipes against m2v_ref.fma_ref -----------------------------------------------------------------------

def fma_case(case, triples):
    """Run fma_software (default recipe) and fma_native (--native-builtins fma) on the triples; every result must
    equal the exact CPU oracle bit for bit. fma_domain refuses any triple outside in_half_domain first."""
    if case == "fma_domain":
        bad = [i for i, t in enumerate(triples) if not m2v_ref.in_half_domain(*t)]
        if bad:
            raise CaseFail("error", f"triple {bad[0]} {triples[bad[0]]} is outside the finite-half domain", "fix the input list")
    data = np.array(triples, np.float32).ravel()
    if not np.array_equal(data.astype(np.float64), np.array(triples, np.float64).ravel()):
        raise CaseFail("error", "an input is not exactly representable in binary32")
    n = len(triples)
    cpu = np.array([m2v_ref.fma_ref(*map(float, data[3 * i:3 * i + 3])) for i in range(n)], np.float32)
    got = {}
    for entry, recipe in (("fma_software", "none"), ("fma_native", "fma")):
        spv, doc = artifact(entry, recipe)
        resf = os.path.join(out, f"{case}_{entry}.bin")
        bufs, push, slot = bind(doc, {"in": w(f"{case}_in.bin", data), "out": w(f"{case}_{entry}_init.bin", np.zeros(n, np.float32))},
                                {"count": struct.pack("<I", n)})
        run(spv, entry, ((n + 63) // 64, 1, 1), bufs, push, dump=f"{slot['out']}:{resf}", local="64 1 1", fence_ms=FENCE_MS, deadline=FENCE_MS / 1e3 + MARGIN_S)
        got[entry] = np.fromfile(resf, np.float32)
    bits = {k: v.view(np.uint32) for k, v in (("cpu", cpu), ("software", got["fma_software"]), ("native", got["fma_native"]))}
    rows = [{"i": i, "a": float(data[3 * i]), "b": float(data[3 * i + 1]), "c": float(data[3 * i + 2]),
             **{k: f"0x{int(v[i]):08x}" for k, v in bits.items()}} for i in range(n)]
    counts = {"native_vs_cpu": int(np.sum(bits["native"] != bits["cpu"])), "software_vs_cpu": int(np.sum(bits["software"] != bits["cpu"])),
              "native_vs_software": int(np.sum(bits["native"] != bits["software"]))}
    fc = RUN["float_controls"] or {}
    detail = (f"native!=cpu {counts['native_vs_cpu']}/{n}, software!=cpu {counts['software_vs_cpu']}/{n}, "
              f"native!=software {counts['native_vs_software']}/{n}; device FP32 denormals: preserve "
              f"{'yes' if fc.get('denorm_preserve_f32') else 'no'}, flush-to-zero {'yes' if fc.get('denorm_flush_f32') else 'no'}, "
              f"RTE {'yes' if fc.get('rte_f32') else 'no'}")
    ok = not any(counts.values())
    return {"status": "ok" if ok else "mismatch", "metric": "bit_diffs", "value": sum(counts.values()),
            "detail": "" if ok else detail, "next": "" if ok else f"per-triple bits: {case}.data.rows in results.json",
            "data": {"triples": n, **counts, "float_controls": fc, "rows": rows}}


# ---- dispatch attribution ------------------------------------------------------------------------------------------

N_ATTR, ITERS, WARMUP, REPS = 1 << 20, 32, 1, 3


def lcg(x, steps):
    a, c = m2v_ref.lcg_coeffs(steps)
    return ((x.astype(np.uint64) * a + c) % 2 ** 32).astype(np.uint32)


ATTR = {  # case: (entry, dispatches per submit, label, what the final buffer must equal)
    "empty_submit": ("waw_affine", 0, "no dispatch", lambda x, k: np.zeros_like(x)),
    "warm_dispatch": ("waw_affine", 1, "one independent dispatch", lambda x, k: lcg(x, 1)),
    "waw_repeat": ("waw_affine", ITERS, "WAW: same output written each dispatch", lambda x, k: lcg(x, 1)),
    "raw_chain": ("raw_lcg", ITERS, "RAW chain: each dispatch reads the previous result", lambda x, k: lcg(x, k)),
}


def attribution(case):
    """One validated correctness run, then REPS timing runs (no validation layer, no timestamp queries) on the same
    input files; every run's final buffer is checked. Host wall time covers vkQueueSubmit to the fence wait returning
    for one submit of N dispatches, each followed by a compute-to-compute barrier, after WARMUP untimed submits."""
    entry, iters, label, expect = ATTR[case]
    spv, doc = artifact(entry)
    x0 = rng.integers(0, 1 << 32, N_ATTR, dtype=np.uint32)
    if entry == "waw_affine":
        bufs, push, slot = bind(doc, {"in": w(f"{case}_in.bin", x0), "out": w(f"{case}_out.bin", np.zeros(N_ATTR, np.uint32))},
                                {"count": struct.pack("<I", N_ATTR)})
    else:
        bufs, push, slot = bind(doc, {"x": w(f"{case}_x.bin", x0)}, {"count": struct.pack("<I", N_ATTR)})
    want = expect(x0, iters * (1 + WARMUP))  # warm-up submits run the same dispatches on the same buffers first
    walls = []
    for rep in range(1 + REPS):
        resf = os.path.join(out, f"{case}_res{rep}.bin")
        r = run(spv, entry, (N_ATTR // 64, 1, 1), bufs, push, iters, dump=f"{slot['out' if 'out' in slot else 'x']}:{resf}", local="64 1 1",
                warmup=WARMUP, timing=rep > 0, timestamps=False, fence_ms=FENCE_MS, deadline=FENCE_MS / 1e3 + MARGIN_S)
        ok, where = same(np.fromfile(resf, np.uint32), want)
        if not ok:
            raise CaseFail("mismatch", f"{'timing' if rep else 'correctness'} run {rep}: {where}")
        if rep:
            walls.append(r["timing"]["wall_us"])
    med = float(np.median(walls))
    per_byte = 8 * N_ATTR if iters else 0  # each dispatch reads and writes count uint32 words
    timing = {"mode": "host_wall", "timestamps": False, "validation": False, "reps": REPS, "wall_us": walls, "median_us": med,
              "dispatches": iters, "warmup_submits": WARMUP, "bytes_per_dispatch": per_byte,
              "per_dispatch_us": med / iters if iters else None,
              "GBps": per_byte * iters / (med * 1e3) if iters else None,
              "boundary": "vkQueueSubmit to fence wait return, one submit"}
    return {"status": "ok", "metric": "median_us", "value": med, "detail": "", "next": "", "timing": timing,
            "data": {"label": label, "count": N_ATTR, "final_value_checked": True}}


# ---- refusal controls ----------------------------------------------------------------------------------------------

def controls():
    """Each control must fail with its typed reason; results are per control. Uses packed_uint3_stride12 from SPVDIR,
    copied into OUTDIR and damaged there. Only the last control starts the runner, and it exits before creating a device."""
    src = os.path.join(out, "controls")
    os.makedirs(src)
    P = "packed_uint3_stride12"
    good_spv, good_doc = artifact(P)
    good = open(good_spv, "rb").read()

    def expect(name, status, fn, needle):
        try:
            fn()
            st, why = "ok", "accepted"
        except CaseFail as e:
            st, why = e.status, e.detail
        held = st == status and needle in why
        res[f"controls_{name}"] = {"status": "ok" if held else "mismatch", "metric": "refused as expected", "value": why[:100],
                                   "detail": "" if held else f"expected {status} ({needle}), got {st}: {why}",
                                   "data": {"expected": status, "got": st, "why": why}}

    def write(spv_bytes, doc):
        open(os.path.join(src, P + ".spv"), "wb").write(spv_bytes)
        json.dump(doc, open(os.path.join(src, P + ".json"), "w"))

    def damaged():
        b = bytearray(good)
        b[len(b) // 2] ^= 0x01
        write(bytes(b), good_doc)
        artifact(P, directory=src)

    def wrong_args():
        doc = json.loads(json.dumps(good_doc))
        doc["kernel"]["args"].append({"ordinal": 2, "kind": "storage_buffer", "set": 0, "binding": 2, "metal_name": "count",
                                      "metal_type": "device uint*"})  # an argument the module does not have
        write(good, doc)
        bind(artifact(P, directory=src)[1], {"source": "x", "out": "y"}, {})

    def no_identity():
        doc = dict(good_doc)
        del doc["module_sha256"]
        write(good, doc)
        artifact(P, directory=src)

    def wrong_recipe():
        write(good, good_doc)
        artifact(P, recipe="fma", directory=src)

    def runner_bindings():  # the runner's own check against the module: one --buf too many
        z = w("controls_z.bin", np.zeros(8, np.uint32))
        run(good_spv, P, (1, 1, 1), [z, z, z], bytes(16), fence_ms=FENCE_MS, deadline=FENCE_MS / 1e3 + MARGIN_S)

    expect("corrupted_artifact", "error", damaged, "differs from its reflection")
    expect("wrong_reflection", "error", wrong_args, "reflection args")
    expect("missing_identity", "error", no_identity, "lacks required identity")
    expect("wrong_recipe", "error", wrong_recipe, "native_builtins=none")
    for i, t in enumerate(m2v_ref.OUT_OF_DOMAIN):  # through fma_domain's own refusal, before any device work
        expect(f"out_of_domain_{i}", "error", lambda t=t: fma_case("fma_domain", m2v_ref.FMA_HALF + [t]), "outside the finite-half domain")
    expect("runner_binding_check", "error", runner_bindings, "uses set-0 bindings")


# ---- cases ---------------------------------------------------------------------------------------------------------

def _run_cases():
    global T0
    bad = [c for c in cases if c not in ALL]
    if bad:
        print(f"m2v-test.py: unknown case {bad[0]!r}; choose from: {' '.join(ALL)}", file=sys.stderr)
        sys.exit(2)
    if os.path.isdir(out) and os.listdir(out):
        print(f"m2v-test.py: {out} already holds files (an earlier run?); pass a new or empty OUTDIR", file=sys.stderr)
        sys.exit(2)
    T0 = time.time()
    os.makedirs(out, exist_ok=True)
    for case in cases:
        CUR.clear()
        before = set(res)
        try:
            if case == "activation":
                n = 1 << 23  # 32768 workgroups of 256, under the 65535 dispatch limit
                for dt, npdt, tol in (("f32", np.float32, 2e-5), ("f16", np.float16, 2e-3)):
                    x = rng.standard_normal(n).astype(npdt)
                    y = np.zeros(n, npdt)
                    bufs = [w(f"act_in_{dt}.bin", x), w(f"act_out_{dt}.bin", y), w("act_n.bin", np.array([n], np.uint32)),
                            w("act_type.bin", np.array([0], np.uint32))]  # ActivationType::SILU = 0
                    push = struct.pack("<4I", 0, 0, 0, 0) + struct.pack("<I", 0)  # clspv push block: 16 bytes group/region offsets, then POD in_place = false
                    t, info = timed(os.path.join(spvdir, "activation.spv"), f"activation_{dt}", ((n + 255) // 256, 1, 1), bufs, push)
                    # dump pass (one dispatch) for correctness
                    run(os.path.join(spvdir, "activation.spv"), f"activation_{dt}", ((n + 255) // 256, 1, 1), bufs, push, 1,
                        dump=f"1:{os.path.join(out, f'act_res_{dt}.bin')}")
                    got = np.fromfile(os.path.join(out, f"act_res_{dt}.bin"), npdt)
                    ref = silu(x.astype(np.float64))
                    err = float(np.max(np.abs(got.astype(np.float64) - ref) / (1.0 + np.abs(ref))))
                    res[f"activation_{dt}"] = {"n": n, "max_rel_err": err, "tol": tol, "ok": bool(err < tol), "us": t, "info": info,
                                              "GBps": (None if t is None else 2 * n * np.dtype(npdt).itemsize / (t * 1e3))}
            elif case.startswith("precise_rsqrt_") and case in RSQRT_CASES:
                res[case] = rsqrt_result(globals()[case]())
            elif case == "softmax":
                rows, cols = 4096, 4096
                for dt, npdt, tol in (("f32", np.float32, 1e-5), ("f16", np.float16, 2e-3)):
                    x = (rng.standard_normal((rows, cols)) * 3).astype(npdt)
                    bufs = [w(f"sm_vals_{dt}.bin", x.copy()), w(f"sm_sinks_{dt}.bin", np.zeros(1, npdt)),
                            w("sm_meta.bin", np.array([cols, rows, 1], np.uint32))]
                    push = struct.pack("<4I", 0, 0, 0, 0) + struct.pack("<I", 0)  # offsets + has_sinks = false
                    t, info = timed(os.path.join(spvdir, "softmax.spv"), f"softmax_{dt}", (rows, 1, 1), bufs, push)
                    # the timed run softmaxes in place repeatedly; correctness needs a fresh single dispatch
                    w(f"sm_vals_{dt}.bin", x.copy())
                    run(os.path.join(spvdir, "softmax.spv"), f"softmax_{dt}", (rows, 1, 1), bufs, push, 1,
                        dump=f"0:{os.path.join(out, f'sm_res_{dt}.bin')}")
                    got = np.fromfile(os.path.join(out, f"sm_res_{dt}.bin"), npdt).reshape(rows, cols).astype(np.float64)
                    xr = x.astype(np.float64)
                    ref = np.exp(xr - xr.max(1, keepdims=True))
                    ref /= ref.sum(1, keepdims=True)
                    err = float(np.max(np.abs(got - ref)))
                    res[f"softmax_{dt}"] = {"rows": rows, "cols": cols, "max_abs_err": err, "tol": tol, "ok": bool(err < tol), "us": t,
                                           "info": info, "GBps": (None if t is None else 2 * rows * cols * np.dtype(npdt).itemsize / (t * 1e3))}
            elif case == "gemm":
                # uzu Gemm (cases/gemm.cl), f32, transposed B (B is [N, K]); entry from M2V_GEMM_ENTRY (default the 64x64x32 tiling), sizes from M2V_SIZES
                entry = os.environ.get("M2V_GEMM_ENTRY", "gemm_f32_t64x64x32")
                try:
                    bm, bn, bk = [int(x) for x in entry.split("_t")[1].split("x")]
                except (IndexError, ValueError):
                    raise CaseFail("error", f"M2V_GEMM_ENTRY {entry!r} is not shaped like gemm_f32_t64x64x32")
                for M in [int(x) for x in os.environ.get("M2V_SIZES", "256,1024").split(",")]:
                    N = K = M
                    A = rng.standard_normal((M, K)).astype(np.float32)
                    B = rng.standard_normal((N, K)).astype(np.float32)
                    tpc, tpr = (M + bm - 1) // bm, (N + bn - 1) // bn
                    params = struct.pack("<13I?3xf", M, N, K, K, K, 0, 0, 0, 0, N, tpc, tpr, K // bk, False, 1.0)
                    dummy = np.zeros(4, np.uint32)
                    refl = json.load(open(os.path.join(spvdir, "gemm.json")))
                    kern = next((k for k in refl["kernels"] if k["name"] == entry), None)
                    if kern is None:
                        raise CaseFail("error", f"gemm.json has no kernel {entry!r} (see M2V_GEMM_ENTRY)")
                    # argument ordinals of Gemm: 0 a, 1 b, 2 d, 3 scales, 4 biases, 5 zero_points, 6 output_bias, 7 rht_factors, 8 a_int8,
                    # 9 a_scales, 10 a_group_sums, 11 params, 12 counts, 13 transform_bits, 14 alignment_bits
                    files = {0: w("gm_a.bin", A), 1: w("gm_b.bin", B), 2: w("gm_c.bin", np.zeros((M, N), np.float32)),
                             11: w("gm_params.bin", np.frombuffer(params.ljust(64, b"\0"), np.uint8)),
                             12: w("gm_counts.bin", np.array([tpr, tpc, 1], np.uint32))}
                    pods = {13: 0, 14: 0}  # transform_bits, alignment_bits
                    regions = refl.get("push_constant_regions", {})
                    binds, c_index, size = gemm_bind(kern, regions, pods)
                    bufs = [files.get(a["ordinal"]) or w(f"gm_dummy{a['ordinal']}.bin", dummy) for a in binds]
                    push_buf = bytearray(size)
                    if "PushConstantNumWorkgroups" in regions:
                        reg = regions["PushConstantNumWorkgroups"]
                        if reg["size"] < 12:
                            raise CaseFail("error", "gemm's PushConstantNumWorkgroups region is smaller than the 12 bytes the case writes")
                        push_buf[reg["offset"]:reg["offset"] + 12] = struct.pack("<3I", tpr, tpc, 1)
                    for a in kern["args"]:
                        if a["kind"] == "pod_push_constant":
                            push_buf[a["offset"]:a["offset"] + 4] = struct.pack("<I", pods[a["ordinal"]])
                    push = bytes(push_buf)
                    grid = (tpr, tpc, 1)
                    t, info = timed(os.path.join(spvdir, "gemm.spv"), entry, grid, bufs, push)
                    run(os.path.join(spvdir, "gemm.spv"), entry, grid, bufs, push, 1, dump=f"{c_index}:{os.path.join(out, 'gm_res.bin')}")
                    got = np.fromfile(os.path.join(out, "gm_res.bin"), np.float32).reshape(M, N).astype(np.float64)
                    ref = A.astype(np.float64) @ B.astype(np.float64).T
                    err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-9))
                    res[f"{entry}_{M}"] = {"M": M, "max_rel_err": err, "tol": 1e-5, "ok": bool(err < 1e-5), "us": t, "info": info,
                                           "GFLOPs": (None if t is None else 2.0 * M * N * K / (t * 1e3))}
            elif case == "tilematmul_rt":
                # register-tiled variants: one subgroup owns an MR x NR block of 8x8 tiles (cases/tilematmul_rt.cl)
                for name, mr, nr in (("tile_matmul_rt2x2_f32", 2, 2), ("tile_matmul_rt4x2_f32", 4, 2), ("tile_matmul_rt4x4_f32", 4, 4)):
                    for M in [int(x) for x in os.environ.get("M2V_SIZES", "256,1024").split(",")]:
                        N = K = M
                        A = rng.standard_normal((M, K)).astype(np.float32)
                        B = rng.standard_normal((K, N)).astype(np.float32)
                        bufs = [w("mm_a.bin", A), w("mm_b.bin", B), w("mm_c.bin", np.zeros((M, N), np.float32)),
                                w("mm_dims.bin", np.array([M, N, K], np.uint32))]
                        grid = (N // (8 * nr), M // (8 * mr), 1)
                        push0 = struct.pack("<4I", 0, 0, 0, 0)
                        t, info = timed(os.path.join(spvdir, "tilematmul_rt.spv"), name, grid, bufs, push0)
                        run(os.path.join(spvdir, "tilematmul_rt.spv"), name, grid, bufs, push0, 1, dump=f"2:{os.path.join(out, 'mm_res.bin')}")
                        got = np.fromfile(os.path.join(out, "mm_res.bin"), np.float32).reshape(M, N).astype(np.float64)
                        ref = A.astype(np.float64) @ B.astype(np.float64)
                        err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-9))
                        res[f"{name}_{M}"] = {"M": M, "max_rel_err": err, "tol": 1e-5, "ok": bool(err < 1e-5), "us": t, "info": info,
                                              "GFLOPs": (None if t is None else 2.0 * M * N * K / (t * 1e3))}
            elif case == "tilematmul_h":
                # half A and B, f32 accumulate and output (cases/tilematmul_h.cl); the reference uses the half-rounded inputs
                for name, mr, nr in (("tile_matmul_h2x2", 2, 2), ("tile_matmul_h4x4", 4, 4)):
                    for M in [int(x) for x in os.environ.get("M2V_SIZES", "256,1024").split(",")]:
                        N = K = M
                        A = rng.standard_normal((M, K)).astype(np.float16)
                        B = rng.standard_normal((K, N)).astype(np.float16)
                        bufs = [w("mm_a.bin", A), w("mm_b.bin", B), w("mm_c.bin", np.zeros((M, N), np.float32)),
                                w("mm_dims.bin", np.array([M, N, K], np.uint32))]
                        grid = (N // (8 * nr), M // (8 * mr), 1)
                        push0 = struct.pack("<4I", 0, 0, 0, 0)
                        t, info = timed(os.path.join(spvdir, "tilematmul_h.spv"), name, grid, bufs, push0)
                        run(os.path.join(spvdir, "tilematmul_h.spv"), name, grid, bufs, push0, 1, dump=f"2:{os.path.join(out, 'mm_res.bin')}")
                        got = np.fromfile(os.path.join(out, "mm_res.bin"), np.float32).reshape(M, N).astype(np.float64)
                        ref = A.astype(np.float64) @ B.astype(np.float64)
                        err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-9))
                        res[f"{name}_{M}"] = {"M": M, "max_rel_err": err, "tol": 1e-5, "ok": bool(err < 1e-5), "us": t, "info": info,
                                              "GFLOPs": (None if t is None else 2.0 * M * N * K / (t * 1e3))}
            elif case == "packed_uint3":
                # cases/packed_uint3_stride12.metal via m2v-compile into SPVDIR: two adjacent 12-byte triples from byte offset 4
                src = rng.integers(0, 1 << 32, 8, dtype=np.uint32)
                spv, doc = artifact("packed_uint3_stride12")
                bufs, push, slot = bind(doc, {"source": w("p3_src.bin", src), "out": w("p3_out.bin", np.zeros(8, np.uint32))}, {})
                run(spv, "packed_uint3_stride12", (1, 1, 1), bufs, push, dump=f"{slot['out']}:{os.path.join(out, 'p3_res.bin')}",
                    fence_ms=FENCE_MS, deadline=FENCE_MS / 1e3 + MARGIN_S)
                got = np.fromfile(os.path.join(out, "p3_res.bin"), np.uint32)
                ref = np.concatenate([src[1:7], np.array([12, 4], np.uint32)])
                ok, where = same(got, ref)
                res["packed_uint3"] = {"status": "ok" if ok else "mismatch", "metric": "words_equal", "value": int(np.sum(got == ref)),
                                       "detail": "" if ok else f"{where}; expected {ref.tolist()} got {got.tolist()}",
                                       "data": {"got": got.tolist(), "expected": ref.tolist()}}
            elif case == "aggregate_select":
                # cases/aggregate_select.metal, each entry via m2v-compile --name into SPVDIR. Pure selection, so results are exact.
                # select_aggregate fails on a clspv built before the src == src_gep guard in
                # clspv-patches/apply-implicit-casts-lossless-merge.py (see the case file).
                st = np.zeros((8, 4), np.float32)
                st[:, 0], st[:, 1] = rng.standard_normal(8), np.arange(8) * 10 + 5
                st[:, 2], st[:, 3] = rng.standard_normal(8) - 3, rng.random(8) + 1
                for entry in ("select_control", "select_scalar", "select_aggregate"):
                    CUR.clear()
                    try:
                        spv, doc = artifact(entry)
                        for g in (1, 2, 5):
                            resf = os.path.join(out, f"{entry}_res.bin")
                            a, b = st[g], st[g + 1]
                            ref = a if entry == "select_control" or a[0] > b[0] else b
                            bufs, push, slot = bind(doc, {"in": w("as_in.bin", st), "out": w("as_out.bin", np.zeros(4, np.float32)),
                                                          "g": w("as_g.bin", np.array([g], np.uint32))}, {})
                            run(spv, entry, (1, 1, 1), bufs, push, dump=f"{slot['out']}:{resf}", fence_ms=FENCE_MS, deadline=FENCE_MS / 1e3 + MARGIN_S)
                            got = np.fromfile(resf, np.float32)
                            if not np.array_equal(got, ref):  # report the first wrong g
                                raise CaseFail("mismatch", f"g={g}: expected {ref.tolist()} got {got.tolist()}",
                                               "rebuild clspv with clspv-patches/apply-implicit-casts-lossless-merge.py v2")
                        res[entry] = {"status": "ok", "metric": "g_checked", "value": 3}
                    except CaseFail as e:
                        res[entry] = {"status": e.status, "detail": e.detail, "next": e.next}
                    res[entry].update({k: CUR.get(k) for k in ("artifacts", "validation_errors", "runs")})
            elif case in ("fma_domain", "fma_general"):
                res[case] = fma_case(case, m2v_ref.FMA_HALF if case == "fma_domain" else m2v_ref.FMA_GENERAL)
            elif case in ATTR:
                res[case] = attribution(case)
            elif case == "controls":
                controls()
            elif case == "tilematmul":
                for M in (256, 1024):
                    N = K = M
                    A = rng.standard_normal((M, K)).astype(np.float32)
                    B = rng.standard_normal((K, N)).astype(np.float32)
                    bufs = [w("mm_a.bin", A), w("mm_b.bin", B), w("mm_c.bin", np.zeros((M, N), np.float32)),
                            w("mm_dims.bin", np.array([M, N, K], np.uint32))]
                    grid = (N // 8, M // 8, 1)
                    push0 = struct.pack("<4I", 0, 0, 0, 0)
                    t, info = timed(os.path.join(spvdir, "tilematmul.spv"), "tile_matmul_f32", grid, bufs, push0)
                    run(os.path.join(spvdir, "tilematmul.spv"), "tile_matmul_f32", grid, bufs, push0, 1, dump=f"2:{os.path.join(out, 'mm_res.bin')}")
                    got = np.fromfile(os.path.join(out, "mm_res.bin"), np.float32).reshape(M, N).astype(np.float64)
                    ref = A.astype(np.float64) @ B.astype(np.float64)
                    err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-9))
                    res[f"tilematmul_{M}"] = {"M": M, "max_rel_err": err, "tol": 1e-5, "ok": bool(err < 1e-5), "us": t, "info": info,
                                             "GFLOPs": (None if t is None else 2.0 * M * N * K / (t * 1e3))}
        except CaseFail as e:
            res[case] = {"status": e.status, "detail": e.detail, "next": e.next}
        except Exception as e:  # keep going so one failure does not hide the others
            res[case] = {"status": "error", "detail": repr(e)}
        for k in set(res) - before:  # evidence of the runs behind each result this case produced
            res[k].setdefault("artifacts", CUR.get("artifacts"))
            res[k].setdefault("validation_errors", CUR.get("validation_errors"))
            res[k].setdefault("runs", CUR.get("runs"))

    # ---- report ----------------------------------------------------------------------------------------------------

    KEY = ("max_rel_err", "max_abs_err", "GFLOPs", "GBps", "us")
    for k, v in res.items():  # one shape for every result: stock-case extras move under data
        if "status" not in v:  # a stock case: its own ok, error key, and timing fields
            num = next((n for n in KEY if v.get(n) is not None), None)
            data = {n: x for n, x in v.items() if n not in ("ok", "artifacts", "validation_errors")}
            v.update(status="ok" if v.get("ok") else "mismatch", metric=num, value=v.get(num), data=data)
            if not v.get("ok"):
                v["detail"] = f"{num}={v.get(num)} above tol={v.get('tol')}"
        v["ok"] = v["status"] == "ok"
        for key in RESULT_KEYS:
            v.setdefault(key, None if key not in ("detail", "next") else "")
        res[k] = {key: v[key] for key in RESULT_KEYS}
    RUN["seconds"] = round(time.time() - T0, 3)
    with open(os.path.join(out, "results.json.tmp"), "w") as f:
        json.dump({"run": RUN, "results": res}, f, indent=1)
    os.replace(os.path.join(out, "results.json.tmp"), os.path.join(out, "results.json"))

    WORD = {"ok": "PASS", "mismatch": "FAIL", "error": "ERROR", "unsupported": "SKIP", "timeout": "TIMEOUT",
            "device_lost": "LOST", "incomplete": "INCOMPLETE"}
    for k, v in res.items():
        num = ("" if v["value"] is None else f"{v['metric']}: {v['value']}" if isinstance(v["value"], str)
               else f"{v['metric']}={v['value']:.4g}" if isinstance(v["value"], float) else f"{v['metric']}={v['value']}")
        t = v["timing"]
        if t:
            num = (f"median {t['median_us']:.1f} us/submit over {t['reps']} runs, {t['dispatches']} dispatch{'es' if t['dispatches'] != 1 else ''}"
                   + (f"; amortized per dispatch {t['per_dispatch_us']:.2f} us, {t['GBps']:.1f} GB/s of requested bytes" if t["dispatches"] else ""))
        label = (v["data"] or {}).get("label") if isinstance(v["data"], dict) else None
        print(f"{WORD[v['status']]:<10} {k:<30} {num}{f'  [{label}]' if label else ''}".rstrip())
        if not v["ok"]:
            print(f"           {v['detail']}")
            print(f"           next: {v['next'] or 'see ' + os.path.join(out, 'results.json')}")
    counts = {s: sum(v["status"] == s for v in res.values()) for s in WORD}
    failed = sum(n for s, n in counts.items() if s not in ("ok", "unsupported"))
    dev = RUN["device"]
    verrs = [v["validation_errors"] for v in res.values() if v["validation_errors"] is not None]
    print(f"{counts['ok']} passed, {failed} failed, {counts['unsupported']} skipped in {time.time() - T0:.1f} s"
          + (f"; {dev['name']}, {dev['driver_name']} {dev['driver_info']}" if dev else "")
          + (f"; validation {'on, ' + str(sum(verrs)) + ' errors' if VALIDATION else 'off'}")
          + (f"; device work stopped after {RUN['stopped']}" if RUN["stopped"] else ""))
    sys.exit(1 if failed else 3 if counts["unsupported"] else 0)


if __name__ == "__main__":
    _run_cases()
