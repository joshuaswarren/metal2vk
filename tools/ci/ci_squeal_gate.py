#!/usr/bin/env python3
"""Gate for `squeal run <group> --base <ref> --wait --json` output in CI.

Exit codes:
  0 - every selected test file passed (or none was selected): the classic
      lane loop may be skipped.
  1 - a selected test file failed: the job fails without a fallback run.
  3 - inconclusive (daemon, store, timeout or usage trouble): the caller
      falls back to the classic full lane loop.
"""

import json
import sys


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: ci_squeal_gate.py <run-json-file>", file=sys.stderr)
        return 3
    try:
        with open(sys.argv[1], encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"squeal gate: unreadable run report: {exc}", file=sys.stderr)
        return 3
    if not isinstance(report, dict):
        print("squeal gate: run report is not a JSON object", file=sys.stderr)
        return 3
    selected = report.get("selected")
    if selected is None:
        # No --wait verdict block (whole-group or early exit): only a clean
        # code 0 proves anything; anything else falls back.
        return 0 if report.get("code") == 0 else 3
    if not isinstance(selected, list):
        print("squeal gate: 'selected' is not a list", file=sys.stderr)
        return 3
    if not selected:
        # Empty selection: squeal itself exits 3 for a narrow run (unmatched
        # paths, no baseline yet), and even a clean code 0 proves nothing
        # ran. Only the classic suite can cover the diff - fall back.
        print("squeal gate: no test files selected; "
              "falling back to the classic suite", file=sys.stderr)
        return 3
    verdicts = []
    for entry in selected:
        if not isinstance(entry, dict):
            return 3
        verdicts.append((entry.get("path", "?"), entry.get("verdict")))
    failed = [path for path, verdict in verdicts if verdict == "failed"]
    if failed:
        for path in failed:
            print(f"squeal gate: FAIL {path}", file=sys.stderr)
        return 1
    unproven = [
        f"{path} ({verdict})"
        for path, verdict in verdicts
        if verdict not in ("passed", "skipped")
    ]
    if unproven:
        print(
            "squeal gate: inconclusive selected files: " + ", ".join(unproven),
            file=sys.stderr,
        )
        return 3
    print(
        f"squeal gate: {len(verdicts)} selected test file(s) passed; "
        "skipping the full lane loop"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
