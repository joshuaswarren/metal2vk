#!/usr/bin/env python3
"""R21 per-op parity join: m2v SPIR-V lowering vs macOS metallib reference.

Checkout-relative: run from any repo checkout; --root overrides the repo
root, --out the output directory (defaults to this file's directory).
"""
import re, csv, pathlib, collections, argparse

_p = argparse.ArgumentParser()
_p.add_argument("--root", type=pathlib.Path,
                default=pathlib.Path(__file__).resolve().parents[3])
_p.add_argument("--out", type=pathlib.Path,
                default=pathlib.Path(__file__).resolve().parent)
_a = _p.parse_args()

M2V = _a.root
OUT = _a.out
HERE = pathlib.Path(__file__).resolve().parent

# ---- corpus: expected entries per file (host_name or bare [[kernel]] void)
def strip_comments(t):
    t = re.sub(r'/\*.*?\*/', '', t, flags=re.S)
    t = re.sub(r'//[^\n]*', '', t)
    return t

corpus = {}
for msl in sorted(M2V.glob("sweep/mlx-batch/**/*.metal")):
    rel = str(msl.relative_to(M2V / "sweep/mlx-batch"))
    txt = strip_comments(msl.read_text())
    entries = re.findall(r'\[\[\s*host_name\s*\(\s*"([^"]+)"', txt)
    if not entries:
        entries = re.findall(r'\[\[\s*kernel\s*\]\]\s*void\s+([A-Za-z_]\w*)', txt)
    corpus[rel] = {"entries": entries, "sha": None}

# ---- m2v SPIR-V side: the sweep TSVs
m2v = {}   # file -> dict(valid, spirv_val, first_error, giveup)
def load_tsv(path, family):
    if not path.exists(): return
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    for r in rows:
        k = r["kernel"]
        rel = f"{family}/{k}.metal" if family else f"{k}.metal"
        m2v[rel] = {
            "origin": r.get("origin",""),
            "valid": r.get("valid",""),
            "spirv_val": r.get("spirv_val", "") or r.get("compile",""),
            "first_error": r.get("first_error","") or r.get("failure_cause","") or r.get("cause",""),
            "giveup": r.get("m2v_giveup",""),
        }
load_tsv(M2V/"sweep/mlx-batch/results.tsv", "")
load_tsv(M2V/"sweep/mlx-batch/others/results-others.tsv", "others")
load_tsv(M2V/"sweep/mlx-batch/vlmA/results-vlmA.tsv", "vlmA")
load_tsv(M2V/"sweep/mlx-batch/vlmb/results-vlmb.tsv", "vlmb")

# repro: results keyed per variant entry, file -> all-ok flag. Re-run at
# HEAD post-b2ce9fb (#149, clspv-patched): verdicts unchanged from the
# 2026-12-01 audit — the OpSelect-on-workgroup-pointer family still fails
# spirv-val (repro-results.txt predates the guarded_wg_load_select removal).
repro = {}
rr = M2V/"sweep/mlx-batch/vlmb/repro/repro-results-head.tsv"
if rr.exists():
    for line in [l for l in rr.read_text().splitlines() if l.strip()]:
        parts = line.split("\t")
        if len(parts) >= 3:
            fname, variant, status = parts[0], parts[1], parts[2]
            rel = f"vlmb/repro/{fname}"
            d = repro.setdefault(rel, {"total":0,"ok":0,"variants":[]})
            d["total"] += 1
            d["ok"] += (status == "ok")
            d["variants"].append(f"{variant}:{status}")

# ---- metallib side (committed macOS capture)
mtl = {}
for r in csv.DictReader(open(HERE/"metallib-results.tsv"), delimiter="\t"):
    mtl[r["file"]] = r

# ---- join
rows = []
missing_m2v = []
for rel in sorted(corpus):
    fam = str(pathlib.PurePath(rel).parent)
    fam = "" if fam == "." else fam
    c = corpus[rel]
    m = mtl.get(rel, {})
    metal_rc = m.get("metal_rc","-"); mlib_rc = m.get("metallib_rc","-")
    air_entries = [e for e in (m.get("entries") or "").split(",") if e]
    air_deps = m.get("air_deps","") or ""
    entry_ok = "n/a"
    if metal_rc == "0":
        entry_ok = "yes" if set(c["entries"]) <= set(air_entries) and c["entries"] else ("no" if c["entries"] else "?")
    # m2v verdict
    if fam == "vlmb/repro":
        d = repro.get(rel)
        m2v_v = f'{d["ok"]}/{d["total"]}ok' if d else "?"
        m2v_ok = d and d["ok"] == d["total"]
    else:
        s = m2v.get(rel)
        if s is None: missing_m2v.append(rel); m2v_v, m2v_ok = "?", None
        elif "nvfp4_argmax" in rel:
            m2v_v, m2v_ok = "invalid*", False   # stale ok; b412d40: invalid OpSelect
        else:
            m2v_v = s["valid"] or "?"
            m2v_ok = s["valid"] == "yes" and (not s["spirv_val"] or s["spirv_val"] in ("ok","yes"))
    # parity verdict: requires the .metallib link to have succeeded —
    # a failed link proves nothing about the SPIR-V side.
    if metal_rc != "0":
        verdict = "metal-fail"
    elif mlib_rc != "0":
        verdict = "metallib-fail" if mlib_rc != "-" else "unknown"
    elif m2v_ok is True and entry_ok == "yes":
        verdict = "parity"
    elif m2v_ok is True:
        verdict = "sig-mismatch"
    elif m2v_ok is False:
        verdict = "spv-fail"
    else:
        verdict = "unknown"
    rows.append({
        "kernel": pathlib.PurePath(rel).stem, "family": fam or "top",
        "m2v": m2v_v, "metal": "ok" if metal_rc=="0" else "fail",
        "metallib": "ok" if mlib_rc=="0" else ("-" if mlib_rc=="-" else "fail"),
        "sig": entry_ok, "air_deps": air_deps, "verdict": verdict,
        "m2v_err": (m2v.get(rel) or {}).get("first_error",""),
        "metal_err": m.get("first_error",""),
    })

cnt = collections.Counter(r["verdict"] for r in rows)
print("verdicts:", dict(cnt), "total:", len(rows))
print("missing m2v rows:", missing_m2v)
import json
json.dump(rows, open(OUT/"parity.json","w"), indent=1)
# markdown table
with open(OUT/"parity-table.md","w") as f:
    f.write("| kernel | family | m2v→SPIR-V | macOS metal | metallib | sig match | air deps | verdict |\n")
    f.write("|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        deps = r["air_deps"]
        f.write(f"| {r['kernel']} | {r['family']} | {r['m2v']} | {r['metal']} | {r['metallib']} | {r['sig']} | {len(deps.split(',')) if deps else 0} | {r['verdict']} |\n")
print("wrote", OUT/"parity-table.md")
