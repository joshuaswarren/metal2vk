"""Make SPIRVProducerPass fail loudly when asked for the SPIR-V type of pointer-typed data.

Root cause: getSPIRVType(Type *, bool) starts with
`if (Ty->isPointerTy()) llvm_unreachable("Unsupported opaque pointer");`. A Release
build compiles the unreachable out, so the call falls into the type switch with a
pointer type, prints it through the default case's `Canonical->print(errs())` and
keeps going: the observed result is clspv printing `ptr addrspace(1)` forever with
no newline, until the caller runs out of memory. A private array of buffer
pointers reaches it (`alloca [2 x ptr addrspace(1)]`, from Metal's
`const device T* p[RB]` indexed by a loop variable): the alloca's element type is
pointer-typed data, which the logical-addressing producer has no type for.

Fix: report_fatal_error with the type. clspv then exits non-zero in milliseconds
with a message naming the construct; the sweep removes the common shape before
clspv (sweep/m2v_sweep.py, PTR_ARRAY_RE), and anything left fails like any other
compile error instead of hanging the caller.

Tested against clspv f2b01dd6 with the scripts before it in the CI order.

Usage: python3 apply-pointer-type-fatal.py /path/to/clspv   (idempotent)
"""
import pathlib
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
prod = root / "lib/SPIRVProducerPass.cpp"
if not prod.is_file():
    raise SystemExit(f"not a clspv tree: {prod} missing")

sha = subprocess.check_output(
    ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
).strip()
if not sha.startswith("f2b01dd"):
    print(f"NOTE: clspv HEAD is {sha[:8]} (tested f2b01dd6); anchors may need adjustment",
          file=sys.stderr)

s = prod.read_text()
old = (
    "SPIRVID SPIRVProducerPassImpl::getSPIRVType(Type *Ty, bool needs_layout) {\n"
    "  if (Ty->isPointerTy()) {\n"
    "    llvm_unreachable(\"Unsupported opaque pointer\");\n"
    "  }\n"
)
new = (
    "SPIRVID SPIRVProducerPassImpl::getSPIRVType(Type *Ty, bool needs_layout) {\n"
    "  if (Ty->isPointerTy()) {\n"
    "    // metal2vk: pointer-typed data (e.g. a private array of buffer\n"
    "    // pointers) has no SPIR-V type under logical addressing. The\n"
    "    // unreachable compiled out in Release and the producer then looped\n"
    "    // printing the type forever; fail with the type instead.\n"
    "    std::string M2vTy;\n"
    "    raw_string_ostream M2vOs(M2vTy);\n"
    "    M2vOs << *Ty;\n"
    "    report_fatal_error(Twine(\"M2V: no SPIR-V type for pointer-typed data (\") +\n"
    "                       M2vOs.str() + \"); a private array or struct of pointers \"\n"
    "                                    \"reached the producer\");\n"
    "  }\n"
)
if new in s:
    print("already patched")
    sys.exit(0)
if s.count(old) != 1:
    raise SystemExit(f"anchor count mismatch: {s.count(old)} (want 1)")
prod.write_text(s.replace(old, new, 1))
print(f"patched (clspv HEAD {sha[:8]})")
