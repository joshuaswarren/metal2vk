#!/usr/bin/env python3
"""The Qwen4, GDN and fused set of docs/coverage.md through one metal2vk tree: the files under zig/kernels/metal with `qwen4`, `gdn` or
`fuse` in their path, zig/src/families/qwen4, and the GDN files of engines/mlx_tf/kernels. One row per entry, as the sweep writes them.

usage: qwen4_set.py REPO TF_ROOT OUT [--jobs N]
env:   CLANG, OPT, CLSPV, SPIRV_VAL as for sweep/m2v_sweep.py; M2V_DEFS defaults to the flags of docs/coverage.md
"""
import concurrent.futures as cf
import json
import os
import pathlib
import re
import sys
import time
import types

repo, tf, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), sys.argv[3]
jobs_n = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else os.cpu_count() or 4
os.environ["TF_ROOT"] = str(tf)
os.environ.setdefault("M2V_DEFS", "-D__METAL_VERSION__=400 -DM2V_MPP_COOPMAT")
sys.path.insert(0, str(repo / "sweep"))
import m2v_sweep as S

args = types.SimpleNamespace(set="tf", dir=[str(tf / "zig/src/families/qwen4"), str(tf / "engines/mlx_tf/kernels")], no_spv=False,
                             no_join=False, only="", out=out)
os.makedirs(out, exist_ok=True)
jobs, rows, _names = S.inventory(args)


def keep(setname, rel):
    if os.environ.get("QWEN4_KEEP"):
        return setname == "tf" and bool(re.search(os.environ["QWEN4_KEEP"], rel))
    if setname == "tf":
        return bool(re.search(r"qwen4|gdn|fuse", rel))
    if setname == "kernels":
        return bool(re.search(r"gdn", rel, re.I))
    return True


jobs = [j for j in jobs if keep(j[0], j[2])]
rows = [r for r in rows if keep(r["set"], r["file"])]
print(f"{len(jobs)} entries, clspv {'on' if jobs and jobs[0][8] else 'OFF'}", file=sys.stderr, flush=True)
t0 = time.time()
with cf.ThreadPoolExecutor(jobs_n) as ex:
    for i, r in enumerate(ex.map(S.process, jobs)):
        rows.append(r)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
with open(os.path.join(out, "qwen4.json"), "w") as f:
    json.dump(rows, f, indent=1)
real = [r for r in rows if r["parse"] != "n/a"]
print(f"entries {len(real)} ir_ok {sum(r['ir'] == 'ok' for r in real)} val_ok {sum(r['val'] == 'ok' for r in real)} "
      f"refused {sum(r['parse'] == 'refused' for r in real)}")
