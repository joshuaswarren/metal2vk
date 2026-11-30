"""Front-end census: run clang (C++ for OpenCL, through the metal_stdlib shim) over every uzu .metal file and bucket
the first errors. Parse level only: templates are not instantiated, so this under-counts semantic problems.
Files that reach the cooperative-matrix path (m2v_mma_*, mpp::tensor_ops/matmul2d, simdgroup_matrix,
cooperative tensors) are tagged `coop` in the per-file rows and counted in their own summary, so a parse
regression on the coopmat set is visible without diffing two censuses.
A second section parses the coopmat path itself: cases/*.cl (the m2v_mma consumers, clang with -DM2V_F16_COOPMAT,
UZU_ROOT optional for uzu-tree headers; header-missing cases report SKIP(uzu)) and probes/*.comp (glslc, Vulkan 1.3).
Usage: census.py [ROOT] [KERNEL_DIR] > census.txt   (KERNEL_DIR defaults to uzu's kernel dir under ROOT; for another project pass its directory of .metal files)"""
import collections
import os
import pathlib
import re
import shutil
import subprocess
import sys

# Source markers that put a kernel on the cooperative-matrix path: the m2v builtins lowered by
# clspv-patches/apply-coopmat-*.py, the MetalPerformancePrimitives emulation (mpp::tensor_ops, matmul2d,
# cooperative_tensor), and the Metal simdgroup_matrix surface the shim maps onto them.
COOPMAT_MARKERS = (
    "m2v_mma_f32",
    "m2v_mma_f16",
    "mma_16x32",
    "matmul2d",
    "simdgroup_matrix",
    "simdgroup_multiply_accumulate",
    "simdgroup_load",
    "simdgroup_store",
    "cooperative_tensor",
    "cooperative_matrix",
    "mpp::",
    "MetalPerformancePrimitives",
)

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()  # a tree containing .metal files
K = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else root / "crates/uzu-engine/src/backends/metal/kernel"
H = pathlib.Path(__file__).parent.resolve()
files = sorted(K.rglob("*.metal"))
buckets = collections.Counter()
ok = 0
coop = 0
coop_ok = 0
rows = []
for f in files:
    cmd = ["clang", "--target=spir64", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header", "-cl-ext=-__opencl_c_generic_address_space", "-fsyntax-only", "-w",
           f"-I{H}/include", f"-I{K}", f"-I{K}/generated", "-ferror-limit=200", str(f)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    errs = [ln for ln in r.stderr.splitlines() if " error: " in ln]
    rel = str(f.relative_to(K))
    try:
        src = f.read_text(errors="replace")
    except OSError:
        src = ""
    hits = [m for m in COOPMAT_MARKERS if m in src]
    tag = f"coop:{','.join(hits[:3])}" if hits else ""
    if hits:
        coop += 1
    if r.returncode == 0:
        ok += 1
        coop_ok += bool(hits)
        rows.append((rel, "OK", tag))
        continue
    msg = errs[0].split(" error: ", 1)[1] if errs else r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "?"
    for e in errs:
        buckets[re.sub(r"'[^']*'", "'X'", e.split(" error: ", 1)[1])[:90]] += 1
    rows.append((rel, f"FAIL({len(errs)})", (msg[:90] + " " + tag).strip()))
print(f"files={len(files)} parse_ok={ok} coopmat_files={coop} coopmat_parse_ok={coop_ok}")

# Cooperative-matrix paths: the .cl cases that call the m2v_mma builtins
# (clang, same shim) and the GLSL coopmat probes (glslc, Vulkan 1.3).
uz = pathlib.Path(os.environ["UZU_ROOT"]).resolve() / "crates/uzu-engine/src/backends/metal/kernel" if os.environ.get("UZU_ROOT") else None
coop_files = [f for f in sorted((root / "cases").rglob("*.cl"))] if (root / "cases").is_dir() else []
coop_ok = 0
coop_rows = []
coop_buckets = collections.Counter()
for f in coop_files:
    inc = [f"-I{uz}"] if uz and uz.is_dir() else []
    cmd = ["clang", "--target=spir64", "-x", "cl", "-cl-std=clc++2021", "-Xclang", "-finclude-default-header", "-cl-ext=-__opencl_c_generic_address_space", "-fsyntax-only", "-w",
           f"-I{H}/include", f"-I{H}/cases", *inc, "-DM2V_F16_COOPMAT", "-ferror-limit=200", str(f)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    errs = [ln for ln in r.stderr.splitlines() if " error: " in ln]
    rel = str(f.relative_to(root))
    if r.returncode != 0 and errs and all("file not found" in e for e in errs):
        # every failure is a missing header from the uzu tree, not a code defect
        coop_rows.append((rel, "SKIP(uzu)", "set UZU_ROOT to parse uzu-header cases"))
        continue
    if r.returncode == 0:
        coop_ok += 1
        coop_rows.append((rel, "OK", ""))
        continue
    msg = errs[0].split(" error: ", 1)[1] if errs else r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "?"
    for e in errs:
        coop_buckets[re.sub(r"'[^']*'", "'X'", e.split(" error: ", 1)[1])[:90]] += 1
    coop_rows.append((rel, f"FAIL({len(errs)})", msg[:110]))
comp_files = sorted((root / "probes").rglob("*.comp")) if (root / "probes").is_dir() else []
comp_ok = 0
glslc_found = shutil.which("glslc") is not None
if not glslc_found:
    coop_rows.append(("glslc", "SKIP(glslc)", "glslc not installed; probes not compiled"))
for f in comp_files if glslc_found else []:
    r = subprocess.run(["glslc", "--target-env=vulkan1.3", "-o", "/dev/null", str(f)], capture_output=True, text=True, check=False)
    errs = [ln for ln in r.stderr.splitlines() if "error:" in ln]
    rel = str(f.relative_to(root))
    if r.returncode == 0:
        comp_ok += 1
        coop_rows.append((rel, "OK", ""))
        continue
    msg = errs[0].split("error:", 1)[1].strip() if errs else "?"
    for e in errs:
        coop_buckets[re.sub(r"'[^']*'", "'X'", e.split("error:", 1)[1].strip())[:90]] += 1
    coop_rows.append((rel, f"FAIL({len(errs)})", msg[:110]))
print(f"\ncoopmat paths: cl_cases={len(coop_files)} parse_ok={coop_ok}  glsl_probes={len(comp_files)} parse_ok={comp_ok}")
for r in coop_rows:
    print(f"{r[0]:62s} {r[1]:9s} {r[2]}")
if coop_buckets:
    print("coopmat error buckets (all errors, normalized):")
    for k, v in coop_buckets.most_common(25):
        print(f"{v:5d}  {k}")

for r in rows:
    print(f"{r[0]:62s} {r[1]:9s} {r[2]}")
print("\nerror buckets (all errors, normalized):")
for k, v in buckets.most_common(25):
    print(f"{v:5d}  {k}")
