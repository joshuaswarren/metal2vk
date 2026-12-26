#!/usr/bin/env python3
"""Give the buffers of a kernel's `coherent(device)` arguments the SPIR-V `Coherent` decoration.

Metal: memory in the device address space has threadgroup coherence unless the buffer is declared `coherent(device)`;
then its memory operations are visible to threads of other threadgroups, once they are synchronized. Vulkan with the
GLSL450 memory model has the same split: a write to a storage buffer is visible to another invocation's read only when
the buffer variable is `Coherent`. A kernel that drops the qualifier still compiles, and a threadgroup may then read
what another one wrote before that write is visible. So the sweep keeps it: each argument the entry declares
`coherent(device)` has its buffer variable decorated.

clspv says which variable holds which argument: an `ArgumentStorageBuffer` instruction of NonSemantic.ClspvReflection
gives the argument's ordinal, descriptor set and binding. The pass is on the binary module, with no SPIR-V library.

The pass refuses modules for which it cannot place a decoration:

- A module with the Vulkan memory model (the cooperative-matrix modules). That model has no `Coherent`; it marks each
  access instead, which this pass does not do.
- A module whose buffers are addresses (physical storage buffers): there is no buffer variable to decorate.
- A module with multiple entry points: argument ordinals are local to an entry and this pass takes no entry name.

Usage: spv_coherent.py MODULE.spv ORDINAL...   decorates in place; exit 1 says why an argument could not be decorated.
"""
import struct
import sys

MAGIC = 0x07230203
OP_EXT_INST_IMPORT, OP_EXT_INST, OP_MEMORY_MODEL, OP_CONSTANT, OP_CONSTANT_NULL, OP_VARIABLE, OP_DECORATE, OP_MEMBER_DECORATE = 11, 12, 14, 43, 46, 59, 71, 72
OP_ENTRY_POINT = 15
DECORATION_COHERENT, DECORATION_BINDING, DECORATION_DESCRIPTOR_SET = 23, 33, 34
STORAGE_BUFFER = 12
MEMORY_MODEL_VULKAN = 3
REFLECTION = "NonSemantic.ClspvReflection."
ARGUMENT_STORAGE_BUFFER = 3     # (kernel, ordinal, descriptor set, binding[, argument info]), each an id; the three numbers are constants
ARGUMENTS = {3, 4, 5, 6, 7, 8, 9, 10, 11, 26, 27, 34, 35}   # every instruction that places a kernel argument: (kernel, ordinal, ...)
COHERENCE_OPS = {OP_EXT_INST_IMPORT, OP_EXT_INST, OP_MEMORY_MODEL, OP_ENTRY_POINT, OP_CONSTANT,
                 OP_CONSTANT_NULL, OP_VARIABLE, OP_DECORATE, OP_MEMBER_DECORATE}


class NotCoherent(Exception):
    """The module cannot take the decoration: the message says which argument and why."""


def literal_string(words):
    raw = b"".join(struct.pack("<I", w) for w in words)
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


def instructions(words):
    """-> (offset, opcode, operands) for each instruction after the 5-word header."""
    i = 5
    while i < len(words):
        count, opcode = words[i] >> 16, words[i] & 0xFFFF
        if count == 0 or i + count > len(words):
            raise NotCoherent(f"malformed instruction at word {i}")
        yield i, opcode, words[i + 1:i + count]
        i += count


def _coherence_instructions(words):
    """Check every instruction's framing, but read operands only for coherence metadata."""
    end = len(words)
    at = 5
    while at < end:
        header = words[at]
        stop = at + (header >> 16)
        if stop == at or stop > end:
            raise NotCoherent(f"malformed instruction at word {at}")
        opcode = header & 0xFFFF
        if opcode in COHERENCE_OPS:
            yield stop, opcode, words[at + 1:stop]
        at = stop


def decorate(data, ordinals, count=None):
    """The module `data` (bytes) with the storage buffer of each kernel argument in `ordinals` decorated Coherent.

    `count` is the number of arguments the caller's kernel has. With it, a module that places an argument numbered count
    or more is refused: the ordinals would not mean the caller's arguments.
    clspv drops an argument the kernel never uses and keeps the numbers of the others. Such an argument has no memory
    to mark; it is returned, not refused.
    -> (bytes, ids of the variables decorated by this call, ordinals the module does not place).
    Raises NotCoherent when an argument the module places cannot be decorated."""
    if len(data) % 4 or len(data) < 20:
        raise NotCoherent("not a SPIR-V module")
    raw = memoryview(data)
    words = raw.cast("I") if sys.byteorder == "little" else struct.unpack(f"<{len(data) // 4}I", data)
    if words[0] != MAGIC:
        raise NotCoherent("not a little-endian SPIR-V module")
    requested = sorted(set(ordinals))
    entry_count = 0
    reflection = set()      # ids of the reflection instruction sets
    constant = {}           # id -> value of a 32-bit integer constant
    where = {}              # id -> {decoration: value} for DescriptorSet and Binding
    coherent = set()        # ids already decorated
    buffers = set()         # ids of StorageBuffer variables
    arguments = {}          # ordinal -> (descriptor set id, binding id)
    placed = []             # ordinal constant ids of every argument the module places
    last_decoration = None  # offset just past the last annotation
    for stop, opcode, ops in _coherence_instructions(words):
        if opcode == OP_EXT_INST_IMPORT and literal_string(ops[1:]).startswith(REFLECTION):
            reflection.add(ops[0])
        elif opcode == OP_MEMORY_MODEL and ops[1] == MEMORY_MODEL_VULKAN:
            raise NotCoherent("the module uses the Vulkan memory model, which has no Coherent decoration")
        elif opcode == OP_ENTRY_POINT:
            # Even an entry with no reflected arguments makes the caller's
            # ordinal ambiguous: its unused buffer could belong to a sibling.
            entry_count += 1
            if requested and entry_count > 1:
                raise NotCoherent("multiple entry points: cannot resolve argument ordinals without an entry name")
        elif opcode == OP_CONSTANT and len(ops) == 3:
            # clspv's argument ordinals are 32-bit signed, so the literal word
            # decodes two's-complement: a -1 ordinal arrives as 0xFFFFFFFF.
            word = ops[2]
            constant[ops[1]] = word - (1 << 32) if word >= (1 << 31) else word
        elif opcode == OP_CONSTANT_NULL:
            constant[ops[1]] = 0
        elif opcode == OP_DECORATE:
            last_decoration = stop
            if ops[1] in (DECORATION_BINDING, DECORATION_DESCRIPTOR_SET):
                where.setdefault(ops[0], {})[ops[1]] = ops[2]
            elif ops[1] == DECORATION_COHERENT:
                coherent.add(ops[0])
        elif opcode == OP_MEMBER_DECORATE:
            last_decoration = stop
        elif opcode == OP_VARIABLE and ops[2] == STORAGE_BUFFER:
            buffers.add(ops[1])
        elif opcode == OP_EXT_INST and ops[2] in reflection and ops[3] in ARGUMENTS and len(ops) >= 6:
            placed.append(ops[5])
            if ops[3] == ARGUMENT_STORAGE_BUFFER and len(ops) >= 8:
                arguments[constant.get(ops[5])] = (ops[6], ops[7])
    if not reflection:
        raise NotCoherent("the module has no clspv reflection, so its arguments are not known")
    numbers = {constant.get(p) for p in placed}
    if any(n is not None and n < 0 for n in numbers):
        raise NotCoherent(f"the module places argument {', '.join(str(n) for n in sorted(n for n in numbers if n is not None and n < 0))}, and an argument is never negative")
    if count is not None and not numbers <= set(range(count)):
        beyond = sorted(str(n) for n in numbers if n is None or n >= count)
        raise NotCoherent(f"the module places argument {', '.join(beyond)}, the kernel has {count}")
    at_binding = {(d.get(DECORATION_DESCRIPTOR_SET), d.get(DECORATION_BINDING)): v for v, d in where.items() if v in buffers}
    added, absent = [], []
    for ordinal in requested:
        if ordinal not in numbers:
            absent.append(ordinal)
            continue
        if ordinal not in arguments:
            raise NotCoherent(f"argument {ordinal} is not a storage buffer variable in the module")
        set_id, binding_id = arguments[ordinal]
        variable = at_binding.get((constant.get(set_id), constant.get(binding_id)))
        if variable is None:
            raise NotCoherent(f"no storage buffer variable at the set and binding of argument {ordinal}")
        if variable not in coherent and variable not in added:
            added.append(variable)
    if added:
        if last_decoration is None:
            raise NotCoherent("the module has no annotations to add to")
        new = []
        for variable in added:
            new += [(3 << 16) | OP_DECORATE, variable, DECORATION_COHERENT]
        offset = last_decoration * 4
        data = b"".join((raw[:offset], struct.pack(f"<{len(new)}I", *new), raw[offset:]))
    return data, added, absent


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    path = sys.argv[1]
    try:
        asked = [int(a) for a in sys.argv[2:]]
    except ValueError:
        sys.exit("spv_coherent: an ORDINAL must be a whole number")
    if any(o < 0 for o in asked):
        sys.exit("spv_coherent: an ORDINAL is never negative")
    try:
        with open(path, "rb") as f:
            data = f.read()
        out, _, absent = decorate(data, asked)
    except NotCoherent as e:
        sys.exit(f"spv_coherent: {e}")
    if absent:
        print("spv_coherent: the module does not place argument " + ", ".join(map(str, absent)) + " (the kernel never uses it)", file=sys.stderr)
    with open(path, "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main()
