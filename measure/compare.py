#!/usr/bin/env python3
"""compare.py BASE.json HEAD.json: the entries that gained or lost valid SPIR-V, and the first errors of what still fails."""
import collections
import json
import re
import sys

base, head = (json.load(open(p)) for p in sys.argv[1:3])


def key(r):
    return (r["set"], r["file"], r["entry"], r.get("variant", "-"))


def real(rows):
    return {key(r): r for r in rows if r["parse"] != "n/a"}


b, h = real(base), real(head)
print(f"base: {sum(r['val'] == 'ok' for r in b.values())} of {len(b)} valid; head: {sum(r['val'] == 'ok' for r in h.values())} of {len(h)} valid")
gained = sorted(k for k in h if h[k]["val"] == "ok" and b.get(k, {}).get("val") != "ok")
lost = sorted(k for k in b if b[k]["val"] == "ok" and h.get(k, {}).get("val") != "ok")
print(f"gained {len(gained)}, lost {len(lost)}")
for k in lost:
    print("  LOST", k, "|", h.get(k, {}).get("error", "missing")[:160])
by_file = collections.Counter(f"{k[0]}/{k[1]}" for k in gained)
for f, n in sorted(by_file.items()):
    print(f"  +{n} {f}")


def stage(r):
    return "refused" if r["parse"] == "refused" else next((s for s in ("parse", "ir", "spv", "val") if r[s] != "ok"), "ok")


def norm(msg):
    return re.sub(r"\d+", "N", re.sub(r"%[\w.]+|@[\w.]+", "%v", msg))[:110]


moved = [k for k in h if b.get(k) and b[k]["val"] != "ok" and h[k]["val"] != "ok" and (stage(b[k]), norm(b[k]["error"])) != (stage(h[k]), norm(h[k]["error"]))]
print(f"still failing with another first error: {len(moved)}")
groups = collections.defaultdict(list)
for k in moved:
    groups[(norm(b[k]["error"]), stage(h[k]), norm(h[k]["error"]))].append(k)
for (was, st, now), ks in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    print(f"  {len(ks)}  was: {was}\n       now [{st}]: {now}\n       {sorted({k[1] for k in ks})}")
print("first errors of head's failing entries:")
left = collections.Counter((stage(r), norm(r["error"])) for r in h.values() if r["val"] != "ok")
for (st, msg), n in left.most_common():
    print(f"  {n:4d} [{st}] {msg}")
