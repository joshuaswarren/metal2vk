#!/usr/bin/env python3
"""Parse and compile the five pinned mlx linalg kernels through the metal2vk shim.

Fetch (sparse, shallow) the pinned mlx tree into --src on first use. Nothing
from that tree is committed. Parse is clang C++ for OpenCL, -fsyntax-only,
against include/. Compile is tools/m2v-compile, and only runs when CLSPV is
set to a real binary; otherwise the compile column is "skipped".

  python3 sweep/mlx-linalg/run.py --src /tmp/mlx-linalg-src --out /tmp/mlx-linalg-out
"""
import argparse
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import corpus

PARSE_FLAGS = [
    "--target=spir64", "-x", "cl", "-cl-std=clc++2021",
    "-Xclang", "-finclude-default-header",
    "-cl-ext=-__opencl_c_generic_address_space",
    "-fsyntax-only", "-ferror-limit=8",
]


def clang_bin():
    return os.environ.get("CLANG", "clang-19")


def clang_can_parse(clang=None):
    """True when this clang accepts the C++ for OpenCL flags the corpus uses."""
    clang = clang or clang_bin()
    if shutil.which(clang) is None:
        return False
    r = subprocess.run(
        [clang, "--target=spir64", "-x", "cl", "-cl-std=clc++2021",
         "-Xclang", "-finclude-default-header",
         "-cl-ext=-__opencl_c_generic_address_space", "-fsyntax-only", "-"],
        input="", capture_output=True, text=True, check=False)
    return r.returncode == 0


def fetch(src):
    """Shallow sparse checkout of the pinned kernels tree. No-op if the five files are present."""
    src = pathlib.Path(src)
    kernels = src / corpus.KERNELS
    if all((kernels / name).is_file() for name in corpus.FILES):
        return kernels
    src.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if not (src / ".git").is_dir():
        subprocess.run(["git", "-C", str(src), "init", "-q"], check=True, env=env)
        subprocess.run(["git", "-C", str(src), "remote", "add", "origin", corpus.MLX_REPO], check=True, env=env)
    subprocess.run(["git", "-C", str(src), "sparse-checkout", "init", "--cone"], check=True, env=env)
    subprocess.run(["git", "-C", str(src), "sparse-checkout", "set", corpus.KERNELS], check=True, env=env)
    subprocess.run(["git", "-C", str(src), "fetch", "--depth", "1", "origin", corpus.MLX_SHA], check=True, env=env)
    subprocess.run(["git", "-C", str(src), "checkout", "-q", "FETCH_HEAD"], check=True, env=env)
    missing = [name for name in corpus.FILES if not (kernels / name).is_file()]
    if missing:
        raise SystemExit(f"pin {corpus.MLX_SHA} is missing {missing}")
    return kernels


def parse_file(path, mlx_root, clang=None):
    """clang -fsyntax-only one kernel. Returns (ok, first error line)."""
    clang = clang or clang_bin()
    cmd = [clang, *PARSE_FLAGS, f"-I{REPO / 'include'}", f"-I{mlx_root}", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode == 0:
        return True, ""
    err = next((ln for ln in r.stderr.splitlines() if "error:" in ln), r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "parse failed")
    return False, err[:300]


def inventory_file(path, mlx_root, clang=None):
    """Expand one kernel the way sweep/mlx-core does, then list compile entries.

    clang -E resolves MLX includes. find_entries / variant_sets are the sweep's
    own discovery, so a row here is a row m2v-compile can be asked to build.
    Returns (ok, [entry name, ...], error).
    """
    clang = clang or clang_bin()
    sys.path.insert(0, str(REPO / "sweep"))
    import m2v_sweep
    cmd = [clang, "--target=spir64", "-x", "cl", "-cl-std=clc++2021", "-E", "-w", "-cl-no-stdinc",
           f"-I{REPO / 'include'}", f"-I{mlx_root}", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        err = next((ln for ln in r.stderr.splitlines() if "error:" in ln), "preprocess failed")
        return False, [], err[:300]
    blanked = m2v_sweep.blank_comments(r.stdout)
    names = []
    for entry in m2v_sweep.find_entries(blanked):
        variants = [n for n, _args, err in m2v_sweep.variant_sets(entry, blanked) if not err]
        names.extend(variants or [entry["name"]])
    if not names:
        return False, [], "no kernel entries after expand"
    return True, names, ""


def parse_all(kernels, mlx_root, clang=None):
    """Corpus parse: every pinned file expands and contributes at least one entry."""
    rows = []
    for name in corpus.FILES:
        ok, names, err = inventory_file(kernels / name, mlx_root, clang)
        rows.append({"file": name, "parse": "ok" if ok else "FAIL", "entries": names, "error": err})
    return rows


def compile_file(path, out, name, clang=None):
    """One m2v-compile of a kernel. Skipped when CLSPV is unset or missing."""
    clspv = os.environ.get("CLSPV", "")
    if not clspv or not pathlib.Path(clspv).is_file():
        return {"file": name, "compile": "skipped", "error": "CLSPV is not set"}
    tool = REPO / "tools" / "m2v-compile"
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [sys.executable, str(tool), "--msl", str(path), "--out", str(out), "--name", name, "--json"],
        capture_output=True, text=True, check=False)
    if r.returncode == 0:
        return {"file": name, "compile": "ok", "error": ""}
    err = next((ln for ln in (r.stderr or r.stdout).splitlines() if ln.strip()), "compile failed")
    return {"file": name, "compile": "FAIL", "error": err[:300]}


def write_results(path, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["file\tparse\tcompile\terror"]
    for row in rows:
        lines.append("\t".join([
            row["file"], row.get("parse", ""), row.get("compile", ""),
            row.get("error", "").replace("\t", " "),
        ]))
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=pathlib.Path, required=True, help="pinned mlx checkout (fetched if the five files are absent)")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="compile output directory")
    ap.add_argument("--results", type=pathlib.Path, default=HERE / "results.tsv")
    ap.add_argument("--parse-only", action="store_true", help="do not invoke m2v-compile")
    args = ap.parse_args()
    if not clang_can_parse():
        raise SystemExit(f"{clang_bin()} cannot parse C++ for OpenCL; set CLANG")
    kernels = fetch(args.src)
    rows = parse_all(kernels, args.src)
    if not args.parse_only:
        for row in rows:
            if row["parse"] != "ok":
                row["compile"] = "skipped"
                continue
            # One compile per discovered entry. m2v-compile --name selects it.
            row["compile"] = "skipped"
            for entry in row.get("entries", []):
                got = compile_file(kernels / row["file"], args.out / row["file"], entry)
                row["compile"] = got["compile"]
                if got["compile"] == "skipped":
                    break
                if got["error"] and not row["error"]:
                    row["error"] = got["error"]
                if got["compile"] != "ok":
                    break
    write_results(args.results, rows)
    failed = [r for r in rows if r["parse"] != "ok" or r.get("compile") == "FAIL"]
    for row in rows:
        print(f"{row['file']:28} parse={row['parse']:<4} compile={row.get('compile', '-'):<8} {row.get('error', '')}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
