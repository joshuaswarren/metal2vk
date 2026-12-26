#!/usr/bin/env python3
"""Dump the kernels in a clspv-produced SPIR-V module as JSON, read from the embedded NonSemantic.ClspvReflection records.
Usage: m2v-reflect.py MODULE.spv > MODULE.json
Read validated modules directly for the common clspv dialect. Use spirv-dis for other modules or when SPIRV_DIS is set.
The runner contract (set 0, binding = argument order; POD arguments in push constants after the offsets block; workgroup size
in spec constants 0 to 2) is described per kernel so a host does not need to parse SPIR-V itself."""
import json
import os
import re
import subprocess
import sys

# Core capabilities used by the usual clspv compute modules. Leave extension
# capability names (including aliases) to the configured SPIRV-Tools version.
CAPABILITIES = {
    0: "Matrix", 1: "Shader", 9: "Float16", 10: "Float64", 11: "Int64", 12: "Int64Atomics",
    22: "Int16", 39: "Int8",
    61: "GroupNonUniform", 62: "GroupNonUniformVote", 63: "GroupNonUniformArithmetic",
    64: "GroupNonUniformBallot", 65: "GroupNonUniformShuffle", 66: "GroupNonUniformShuffleRelative",
    67: "GroupNonUniformClustered", 68: "GroupNonUniformQuad",
}

# https://github.com/KhronosGroup/SPIRV-Headers/blob/main/include/spirv/unified1/extinst.nonsemantic.clspvreflection.grammar.json
REFLECTION = {
    1: "Kernel",
    3: "ArgumentStorageBuffer", 4: "ArgumentUniform",
    5: "ArgumentPodStorageBuffer", 6: "ArgumentPodUniform", 7: "ArgumentPodPushConstant",
    11: "ArgumentWorkgroup", 12: "SpecConstantWorkgroupSize",
    15: "PushConstantGlobalOffset", 16: "PushConstantEnqueuedLocalSize",
    17: "PushConstantGlobalSize", 18: "PushConstantRegionOffset",
    19: "PushConstantNumWorkgroups", 20: "PushConstantRegionGroupOffset",
    24: "PropertyRequiredWorkgroupSize",
}
# Versionless imports are printed numerically by some SPIRV-Tools releases.
CLSPV_SET = re.compile(r"NonSemantic\.ClspvReflection\.[1-7]")
IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")


class NeedsDisassembly(Exception):
    """Not the clspv binary subset handled without SPIRV-Tools."""


def binary_metadata(data):
    # memoryview avoids allocating an int object for every operand in the
    # shader. Only visit instruction headers and the few metadata operands.
    if (sys.byteorder != "little" or len(data) < 20 or len(data) % 4
            or data[:4] != b"\x03\x02\x23\x07"):
        raise NeedsDisassembly
    words = memoryview(data).cast("I")
    if words[1] not in range(0x10000, 0x10700, 0x100) or words[4] != 0:
        raise NeedsDisassembly

    def string_at(start, end):
        payload, sep, padding = data[start * 4:end * 4].partition(b"\0")
        if not sep or any(padding):
            raise NeedsDisassembly
        return payload.decode("utf-8")

    caps, exts, records = [], [], []
    strings, constants, integers = {}, {}, {}
    imports = set()
    void = None
    has_kernel = False
    at = 5
    while at < len(words):
        size, op = words[at] >> 16, words[at] & 0xffff
        end = at + size
        if size == 0 or end > len(words):
            raise NeedsDisassembly
        if op == 17 and size == 2:  # OpCapability
            capability = CAPABILITIES.get(words[at + 1])
            if capability is None:
                raise NeedsDisassembly
            caps.append(capability)
        elif op == 10:  # OpExtension
            ext = string_at(at + 1, end)
            if not IDENTIFIER.fullmatch(ext):
                raise NeedsDisassembly
            exts.append(ext)
        elif op == 11 and size >= 3:  # OpExtInstImport
            name = string_at(at + 2, end)
            if name.startswith("NonSemantic.ClspvReflection"):
                if not CLSPV_SET.fullmatch(name):
                    raise NeedsDisassembly
                imports.add(words[at + 1])
        elif op == 7 and size >= 3:  # OpString
            text = string_at(at + 2, end)
            if "OpCapability " in text or "OpExtension " in text:
                raise NeedsDisassembly
            strings[words[at + 1]] = text
        elif op == 19 and size == 2:  # OpTypeVoid
            void = words[at + 1]
        elif op == 21 and size == 4 and words[at + 2] == 32:  # OpTypeInt
            integers[words[at + 1]] = words[at + 3]
        elif op == 43 and size == 4:  # OpConstant
            typ, result, value = words[at + 1:end]
            signed = integers.get(typ)
            if signed == 0 or (signed == 1 and value < 0x80000000):
                constants[result] = value
        elif op == 12 and size >= 5 and words[at + 3] in imports:  # OpExtInst
            if words[at + 1] != void:
                raise NeedsDisassembly
            name = REFLECTION.get(words[at + 4])
            if name is not None:
                operands = words[at + 5:end]
                if name == "Kernel":
                    if not IDENTIFIER.fullmatch(strings[operands[1]]):
                        # Preserve the disassembler's escaping for unusual names.
                        raise NeedsDisassembly
                    has_kernel = True
                records.append((words[at + 2], name, operands))
        elif op == 4433:  # OpExtInstWithForwardRefsKHR needs a different walker.
            raise NeedsDisassembly
        elif op in (2, 4, 5, 6) or (op == 3 and size > 4):
            # Explicit names / embedded source can affect the legacy text
            # (notably the %void type name). Keep using that path for debug.
            raise NeedsDisassembly
        at = end
    if not has_kernel:
        raise NeedsDisassembly
    return caps, exts, strings, constants.__getitem__, records


def disassembled_metadata(path):
    dis = subprocess.run([os.environ.get("SPIRV_DIS", "spirv-dis"), "--no-header", path],
                         capture_output=True, text=True, check=True).stdout
    strings = {}
    consts = {}
    for ln in dis.splitlines():
        m = re.match(r"\s*(%\S+) = OpString \"(.*)\"", ln)
        if m:
            strings[m.group(1)] = m.group(2)
        m = re.match(r"\s*(%\S+) = OpConstant %\S+ (\d+)", ln)
        if m:
            consts[m.group(1)] = int(m.group(2))

    def num(tok):
        if tok in consts:
            return consts[tok]
        m = re.match(r"%uint_(\d+)$", tok)
        return int(m.group(1)) if m else None

    records = []
    for ln in dis.splitlines():
        m = re.match(r"\s*(%\S+) = OpExtInst %void %\S+ (\w+)(.*)", ln)
        if m:
            rid, op, rest = m.groups()
            records.append((rid, op, rest.split()))
    caps = re.findall(r"OpCapability (\w+)", dis)
    exts = re.findall(r'OpExtension "([^"]+)"', dis)
    return caps, exts, strings, num, records


def reflection(path, caps, exts, strings, num, records):
    caps = sorted(set(caps))
    exts = sorted(set(exts))
    kernels = {}
    order = []
    global_regions = {}
    spec_wg = None
    for rid, op, toks in records:
        if op == "Kernel":
            name = strings.get(toks[1], toks[1])
            kernels[rid] = {"name": name, "args": [], "workgroup_size": None}
            order.append(rid)
        elif op in ("ArgumentStorageBuffer", "ArgumentUniform"):
            k = kernels[toks[0]]
            k["args"].append({"ordinal": num(toks[1]), "kind": "storage_buffer" if op == "ArgumentStorageBuffer" else "uniform_buffer",
                              "set": num(toks[2]), "binding": num(toks[3])})
        elif op == "ArgumentPodPushConstant":
            kernels[toks[0]]["args"].append({"ordinal": num(toks[1]), "kind": "pod_push_constant", "offset": num(toks[2]), "size": num(toks[3])})
        elif op in ("ArgumentPodStorageBuffer", "ArgumentPodUniform"):
            kernels[toks[0]]["args"].append({"ordinal": num(toks[1]), "kind": "pod_buffer", "set": num(toks[2]), "binding": num(toks[3]),
                                             "offset": num(toks[4]), "size": num(toks[5])})
        elif op == "ArgumentWorkgroup":
            kernels[toks[0]]["args"].append({"ordinal": num(toks[1]), "kind": "workgroup_memory", "spec_id": num(toks[2]), "elem_size": num(toks[3])})
        elif op == "PropertyRequiredWorkgroupSize":
            kernels[toks[0]]["workgroup_size"] = [num(toks[1]), num(toks[2]), num(toks[3])]
        elif op == "SpecConstantWorkgroupSize":
            spec_wg = [num(toks[0]), num(toks[1]), num(toks[2])]
        elif op.startswith("PushConstant"):
            global_regions[op] = {"offset": num(toks[0]), "size": num(toks[1])}

    out = {"module": path, "capabilities": caps, "extensions": exts, "uses_cooperative_matrix": "CooperativeMatrixKHR" in caps,
           "workgroup_size_spec_constant_ids": spec_wg, "push_constant_regions": global_regions,
           "kernels": [kernels[k] for k in order]}
    for k in out["kernels"]:
        k["args"].sort(key=lambda a: a["ordinal"])
    return out


def reflect(path):
    # An explicit disassembler remains an override, not just a fallback.
    if "SPIRV_DIS" not in os.environ:
        try:
            with open(path, "rb") as module:
                return reflection(path, *binary_metadata(module.read()))
        except (NeedsDisassembly, IndexError, KeyError, UnicodeDecodeError):
            pass
    return reflection(path, *disassembled_metadata(path))


if __name__ == "__main__":
    json.dump(reflect(sys.argv[1]), sys.stdout, indent=1)
    print()
