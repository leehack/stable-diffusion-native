"""Narrow validation of the compiled tri_f16 and diag_f16 zero stores."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from pathlib import Path

MAGIC = 0x07230203


# Normalizing only the rejected-branch float constant admits the observed
# compiler defect for identification, while flow validation still rejects it.
KNOWN_LAYOUTS = {
    "a8691344947943aa581022ecfc95953c02ea3247f85abd0d2f46a23ad49cbe0f",
    "c38f10b1d14aa4078c2508fd3aa4ad10a799c02dd64dc2eb7f8e50f0ede4e2f7",
}
DIAG_KNOWN_LAYOUTS = {
    "6a0b80a4e10621c17c62e68ecec1f0f3f591f071e6b736952f864edefd08a963",
    "2e680920798acab13530bd294819aed8a090a8170d1a7a4e1e56efc6a5d3b2e0",
}
GENERATED_MODULE = Path('sd/ggml/src/ggml-vulkan/vulkan-shaders.spv/tri_f16.spv')
DIAG_GENERATED_MODULE = GENERATED_MODULE.with_name('diag_f16.spv')


@dataclass(frozen=True)
class _Shader:
    name: str
    generated_module: Path
    layouts: set[str]
    zero_branch: str


_TRI = _Shader('tri_f16', GENERATED_MODULE, KNOWN_LAYOUTS, 'rejected triangle')
_DIAG = _Shader('diag_f16', DIAG_GENERATED_MODULE, DIAG_KNOWN_LAYOUTS, 'off-diagonal')


def _instructions(words):
    at = 5
    while at < len(words):
        count, op = words[at] >> 16, words[at] & 65535
        if not count or at + count > len(words):
            raise ValueError('malformed SPIR-V instruction')
        yield at, op, words[at + 1:at + count]
        at += count


def _validate_flow(data: bytes, shader: _Shader) -> None:
    if len(data) < 20 or len(data) % 4:
        raise ValueError(f'{shader.name}: malformed SPIR-V size')
    words = struct.unpack(f'<{len(data) // 4}I', data)
    if words[0] != MAGIC or words[4] != 0:
        raise ValueError(f'{shader.name}: malformed SPIR-V header')
    try:
        instructions = [(op, args) for _, op, args in _instructions(words)]
    except ValueError as error:
        raise ValueError(f'{shader.name}: {error}') from error
    if instructions[-1][0] != 56 or sum(op == 54 for op, _ in instructions) != 1:
        raise ValueError(f'{shader.name}: incomplete or ambiguous entry function')
    floats = {args[0]: args[1] for op, args in instructions if op == 22 and len(args) == 2}
    constants = {args[1]: (args[0], args[2:]) for op, args in instructions if op == 43 and len(args) >= 3}
    pointers = {args[0]: args[1:] for op, args in instructions if op == 32 and len(args) == 3}
    bindings = {args[0]: args[2] for op, args in instructions if op == 71 and len(args) == 3 and args[1] == 33}
    switches = [args for op, args in instructions if op == 251 and len(args) == 10
                and set(args[2::2]) == {0, 1, 2, 3}]
    diagonal_conditions = {args[1] for op, args in instructions if op == 170 and len(args) == 4}
    if shader is _TRI:
        if len(switches) != 1 or sorted(bindings.values()) != [0, 1]:
            raise ValueError('tri_f16: missing or ambiguous triangle operation')
    elif switches or not diagonal_conditions or sorted(bindings.values()) != [0, 1]:
        raise ValueError('diag_f16: missing or ambiguous diagonal operation')
    blocks, current = {}, None
    for op, args in instructions:
        if op == 248:
            current = args[0]
            blocks[current] = []
        elif current is not None:
            blocks[current].append((op, args))
    rejected = []
    copied = []
    for label, block in blocks.items():
        conversions = {args[1]: (args[0], args[2]) for op, args in block if op == 115 and len(args) == 3}
        access = {args[1]: (args[0], args[2]) for op, args in block if op == 65 and len(args) >= 4}
        for op, args in block:
            if op != 62 or len(args) != 2 or args[1] not in conversions or args[0] not in access:
                continue
            result_type, value = conversions[args[1]]
            pointer_type, base = access[args[0]]
            if floats.get(result_type) != 16 or pointers.get(pointer_type) != (12, result_type) or bindings.get(base) != 1:
                continue
            if value in constants:
                type_id, literal = constants[value]
                if floats.get(type_id) != 32 or literal != (0,):
                    raise ValueError(f'{shader.name}: {shader.zero_branch} does not store positive zero')
                # This constant must feed only this conversion, avoiding unused
                # zero constants masking a malformed output data path.
                uses = sum(1 for other_op, other_args in instructions
                           if other_op == 115 and len(other_args) == 3 and other_args[2] == value)
                if uses != 1:
                    raise ValueError(f'{shader.name}: ambiguous zero conversion')
                rejected.append(label)
            else:
                # The source half is widened to float before narrowing for output.
                if value in conversions:
                    widened_type, value = conversions[value]
                    if floats.get(widened_type) != 32:
                        continue
                loads = {a[1]: (a[0], a[2]) for o, a in block if o == 61 and len(a) >= 3}
                if value in loads:
                    input_type, input_access = loads[value]
                    if input_access not in access:
                        continue
                    input_pointer, input_base = access[input_access]
                    if shader is _DIAG and (floats.get(input_type) != 16
                                            or pointers.get(input_pointer) != (12, input_type)):
                        continue
                    if bindings.get(input_base) == 0:
                        copied.append(label)
    branches = [(args[1], args[2]) for op, args in instructions
                if op == 250 and len(args) in (3, 5)
                and (shader is _TRI or args[0] in diagonal_conditions)]
    if len(rejected) != 1 or len(copied) != 1 or (copied[0], rejected[0]) not in branches:
        raise ValueError(f'{shader.name}: missing or ambiguous accepted/rejected output branches')


def _normalized_identity(data: bytes, shader: _Shader) -> str | None:
    if len(data) < 20 or len(data) % 4:
        return None
    words = list(struct.unpack(f'<{len(data) // 4}I', data))
    floats, constants, conversions = {}, {}, []
    try:
        for at, op, args in _instructions(words):
            if op == 22 and len(args) == 2:
                floats[args[0]] = args[1]
            elif op == 43 and len(args) == 3:
                constants[args[1]] = (args[0], at + 3)
            elif op == 115 and len(args) == 3:
                conversions.append((args[0], args[2]))
    except ValueError:
        return None
    identities = []
    for result_type, value in conversions:
        if floats.get(result_type) == 16 and value in constants:
            source_type, offset = constants[value]
            if floats.get(source_type) == 32:
                normalized = words[:]
                normalized[offset] = 0
                digest = hashlib.sha256(struct.pack(f'<{len(words)}I', *normalized)).hexdigest()
                if digest in shader.layouts:
                    identities.append(digest)
    return identities[0] if len(identities) == 1 else None


def _validate_module(data: bytes, shader: _Shader) -> None:
    try:
        _validate_flow(data, shader)
    except (IndexError, struct.error) as error:
        raise ValueError(f'{shader.name}: malformed instruction operands') from error
    if _normalized_identity(data, shader) is None:
        raise ValueError(f'{shader.name}: unrecognized module layout; review compiler output')


def _embedded_modules(data: bytes, shader: _Shader) -> tuple[list[bytes], int]:
    found, unknown, position = [], 0, 0
    while True:
        start = data.find(b'\x03\x02\x23\x07', position)
        if start < 0:
            break
        position = start + 4
        if start + 20 > len(data):
            continue
        header = struct.unpack_from('<5I', data, start)
        if not (0x10000 <= header[1] <= 0x10600 and header[4] == 0):
            continue
        at = start + 20
        while at + 4 <= len(data) and at - start < 1000000:
            word = struct.unpack_from('<I', data, at)[0]
            count = word >> 16
            if not count or at + count * 4 > len(data):
                break
            at += count * 4
            if word & 65535 == 56:
                module = data[start:at]
                if _normalized_identity(module, shader) is not None:
                    found.append(module)
                else:
                    try:
                        _validate_flow(module, shader)
                        unknown += 1
                    except (ValueError, IndexError, struct.error) as error:
                        if 'does not store positive zero' in str(error):
                            unknown += 1
                break
    return found, unknown


def _build_record(build_root: Path, shader: _Shader) -> dict:
    path = build_root / shader.generated_module
    if not path.is_file():
        raise ValueError(f'{shader.name}: generated module is missing')
    data = path.read_bytes()
    _validate_module(data, shader)
    return {'schemaVersion': 1, 'sha256': hashlib.sha256(data).hexdigest(), 'spirv_hex': data.hex()}


def _validate_artifact_bytes(binary: bytes, record: dict | None, shader: _Shader, *,
                             allow_legacy: bool) -> None:
    found, unknown = _embedded_modules(binary, shader)
    if len(found) != 1 or unknown:
        raise ValueError(f'{shader.name}: runtime module is missing, ambiguous or unrecognized')
    data = found[0]
    _validate_module(data, shader)
    if record is None and allow_legacy:
        return
    try:
        if type(record['schemaVersion']) is not int or record['schemaVersion'] != 1:
            raise ValueError(f'{shader.name}: unsupported compiled module schema')
        captured = bytes.fromhex(record['spirv_hex'])
        expected = record['sha256']
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'{shader.name}: missing compiled module provenance') from error
    if hashlib.sha256(captured).hexdigest() != expected:
        raise ValueError(f'{shader.name}: compiled module digest mismatch')
    if captured != data:
        raise ValueError(f'{shader.name}: captured module differs from packaged runtime')


def normalized_identity(data: bytes) -> str | None:
    return _normalized_identity(data, _TRI)


def validate_module(data: bytes) -> None:
    _validate_module(data, _TRI)


def embedded_modules(data: bytes) -> tuple[list[bytes], int]:
    return _embedded_modules(data, _TRI)


def build_record(build_root: Path) -> dict:
    return _build_record(build_root, _TRI)


def validate_artifact_bytes(binary: bytes, record: dict | None, *, allow_legacy: bool = False) -> None:
    _validate_artifact_bytes(binary, record, _TRI, allow_legacy=allow_legacy)


def validate_artifact(library: Path, record: dict | None, *, allow_legacy: bool = False) -> None:
    validate_artifact_bytes(library.read_bytes(), record, allow_legacy=allow_legacy)


def validate_diag_module(data: bytes) -> None:
    _validate_module(data, _DIAG)


def build_diag_record(build_root: Path) -> dict:
    return _build_record(build_root, _DIAG)


def validate_diag_artifact_bytes(binary: bytes, record: dict | None, *, allow_legacy: bool = False) -> None:
    _validate_artifact_bytes(binary, record, _DIAG, allow_legacy=allow_legacy)


def validate_diag_artifact(library: Path, record: dict | None, *, allow_legacy: bool = False) -> None:
    validate_diag_artifact_bytes(library.read_bytes(), record, allow_legacy=allow_legacy)
