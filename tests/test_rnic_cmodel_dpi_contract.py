from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
C_FACADE_H = (
    REPO_ROOT / "simllm/backends/rnic/include/simllm/rnic/rnic_cmodel_c.h"
)
DPI_C_H = (
    REPO_ROOT / "simllm/backends/rnic/include/simllm/rnic/rnic_cmodel_dpi.h"
)
DPI_SVH = (
    REPO_ROOT / "simllm/backends/rnic/include/simllm/rnic/rnic_cmodel_dpi.svh"
)

EXPECTED_STRUCT_BYTES: dict[str, int] = {
    "rnic_dpi_profile_params": 304,
    "rnic_dpi_config": 80,
    "rnic_dpi_host_memory_config": 32,
    "rnic_dpi_rx_service_config": 48,
    "rnic_dpi_wqe": 48,
    "rnic_dpi_doorbell_batch": 32,
    "rnic_dpi_packet": 80,
    "rnic_dpi_rx_result": 48,
    "rnic_dpi_event_info": 24,
    "rnic_dpi_cqe": 72,
    "rnic_dpi_counter_set": 216,
    "rnic_dpi_nic_counter_set": 392,
    "rnic_dpi_memory_access_record": 96,
    "rnic_dpi_metadata_accounting_set": 64,
    "rnic_dpi_replay_options": 80,
    "rnic_dpi_replay_report": 56,
    "rnic_dpi_step_record": 632,
}

C_SCALAR_WIDTH: dict[str, tuple[int, int]] = {
    "uint8_t": (1, 1),
    "uint32_t": (4, 4),
    "int32_t": (4, 4),
    "uint64_t": (8, 8),
}

SV_TO_C_SCALAR: dict[str, str] = {
    "byte unsigned": "uint8_t",
    "int unsigned": "uint32_t",
    "int": "int32_t",
    "longint unsigned": "uint64_t",
}

ORIGINAL_C_FACADE_STRUCTS: tuple[str, ...] = (
    "rnic_cm_nic_pacer_counters",
    "rnic_cm_profile",
    "rnic_cm_config",
    "rnic_cm_host_memory_config",
    "rnic_cm_rx_service_config",
    "rnic_cm_wqe",
    "rnic_cm_doorbell_batch",
    "rnic_cm_packet",
    "rnic_cm_rx_result",
    "rnic_cm_event_info",
    "rnic_cm_cqe",
    "rnic_cm_counter_set",
    "rnic_cm_nic_counter_set",
    "rnic_cm_memory_access_record",
    "rnic_cm_metadata_accounting_set",
)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def _parse_c_structs(text: str) -> dict[str, list[tuple[str, str]]]:
    clean = _strip_comments(text)
    structs: dict[str, list[tuple[str, str]]] = {}
    for name, body in re.findall(
        r"typedef\s+struct\s+(rnic_dpi_\w+)\s*\{(.*?)\}\s*\1\s*;",
        clean,
        flags=re.DOTALL,
    ):
        fields: list[tuple[str, str]] = []
        for line in body.split(";"):
            stmt = " ".join(line.strip().split())
            if not stmt:
                continue
            assert "[" not in stmt, f"unpacked array forbidden in {name}: {stmt}"
            parts = stmt.rsplit(" ", 1)
            assert len(parts) == 2, f"unexpected field declaration in {name}: {stmt}"
            fields.append((parts[0].strip(), parts[1].strip()))
        structs[name] = fields
    return structs


def _parse_sv_structs(text: str) -> dict[str, list[tuple[str, str]]]:
    clean = _strip_comments(text)
    structs: dict[str, list[tuple[str, str]]] = {}
    for body, sv_name in re.findall(
        r"typedef\s+struct\s*\{(.*?)\}\s*(rnic_dpi_\w+_t)\s*;",
        clean,
        flags=re.DOTALL,
    ):
        c_name = sv_name[:-2]
        fields: list[tuple[str, str]] = []
        for line in body.split(";"):
            stmt = " ".join(line.strip().split())
            if not stmt:
                continue
            assert "[" not in stmt, f"unpacked array forbidden in {sv_name}: {stmt}"
            m = re.match(
                r"^(byte unsigned|int unsigned|longint unsigned|int|rnic_dpi_\w+_t)\s+(\w+)$",
                stmt,
            )
            assert m is not None, f"non-canonical SV field in {sv_name}: {stmt}"
            sv_type, fname = m.group(1), m.group(2)
            mapped_type = (
                SV_TO_C_SCALAR[sv_type]
                if sv_type in SV_TO_C_SCALAR
                else sv_type[:-2]
            )
            fields.append((mapped_type, fname))
        structs[c_name] = fields
    return structs


def _compute_zero_padding_size(
    struct_name: str,
    structs: dict[str, list[tuple[str, str]]],
) -> int:
    offset = 0
    for ftype, fname in structs[struct_name]:
        if ftype in C_SCALAR_WIDTH:
            width, align = C_SCALAR_WIDTH[ftype]
        else:
            width = _compute_zero_padding_size(ftype, structs)
            align = 8
        assert offset % align == 0, (
            f"implicit alignment padding detected at {struct_name}.{fname} "
            f"(offset={offset}, align={align})"
        )
        offset += width
    assert offset % 8 == 0, (
        f"trailing padding detected on {struct_name} (size={offset})"
    )
    return offset


def _parse_c_dpi_functions(text: str) -> dict[str, tuple[str, list[str]]]:
    clean = _strip_comments(text)
    clean = re.sub(r'#ifdef.*?\n|#endif.*?\n|extern\s+"C"\s*\{|\}', "", clean)
    funcs: dict[str, tuple[str, list[str]]] = {}
    for ret, name, arg_blob in re.findall(
        r"\b(void\*|void|const\s+char\*|int32_t|uint32_t)\s+(rnic_dpi_\w+)\s*\((.*?)\)\s*;",
        clean,
        flags=re.DOTALL,
    ):
        ret_norm = " ".join(ret.split())
        arg_str = " ".join(arg_blob.split())
        if arg_str in ("", "void"):
            args: list[str] = []
        else:
            args = [" ".join(a.strip().split()) for a in arg_str.split(",")]
        funcs[name] = (ret_norm, args)
    return funcs


def _parse_sv_dpi_imports(text: str) -> dict[str, tuple[str, list[tuple[str, str]]]]:
    clean = _strip_comments(text)
    imports: dict[str, tuple[str, list[tuple[str, str]]]] = {}
    for ret, name, arg_blob in re.findall(
        r'import\s+"DPI-C"\s+function\s+(chandle|void|string|int\s+unsigned|int)\s+(rnic_dpi_\w+)\s*\((.*?)\)\s*;',
        clean,
        flags=re.DOTALL,
    ):
        ret_norm = " ".join(ret.split())
        arg_str = " ".join(arg_blob.split())
        params: list[tuple[str, str]] = []
        if arg_str:
            for item in arg_str.split(","):
                tok = " ".join(item.strip().split())
                m = re.match(
                    r"^(input|output)\s+(chandle|string|byte unsigned|int unsigned|longint unsigned|int|rnic_dpi_\w+_t)\s+\w+$",
                    tok,
                )
                assert m is not None, f"non-canonical SV DPI parameter in {name}: {tok}"
                params.append((m.group(1), m.group(2)))
        imports[name] = (ret_norm, params)
    return imports


def _sv_param_matches_c(direction: str, sv_type: str, c_decl: str) -> bool:
    c_type = c_decl.rsplit(" ", 1)[0].strip()
    if c_decl.rsplit(" ", 1)[1].startswith("*"):
        c_type = c_type + "*"
    c_type = c_type.replace(" *", "*")
    if direction == "input":
        if sv_type == "chandle":
            return c_type == "void*"
        if sv_type == "string":
            return c_type == "const char*"
        if sv_type in SV_TO_C_SCALAR:
            return c_type == SV_TO_C_SCALAR[sv_type]
        if sv_type.endswith("_t"):
            return c_type == f"const {sv_type[:-2]}*"
    elif direction == "output":
        if sv_type in SV_TO_C_SCALAR:
            return c_type == f"{SV_TO_C_SCALAR[sv_type]}*"
        if sv_type.endswith("_t"):
            return c_type == f"{sv_type[:-2]}*"
    return False


def test_c_facade_abi1_struct_list_untouched() -> None:
    facade_text = _strip_comments(C_FACADE_H.read_text(encoding="utf-8"))
    found = tuple(
        name
        for name, _ in re.findall(
            r"typedef\s+struct\s+(rnic_cm_\w+)\s*\{(.*?)\}\s*\1\s*;",
            facade_text,
            flags=re.DOTALL,
        )
    )
    assert found == ORIGINAL_C_FACADE_STRUCTS


def test_dpi_svh_and_c_header_struct_layout_bijection() -> None:
    c_structs = _parse_c_structs(DPI_C_H.read_text(encoding="utf-8"))
    sv_structs = _parse_sv_structs(DPI_SVH.read_text(encoding="utf-8"))
    assert set(c_structs) == set(EXPECTED_STRUCT_BYTES)
    assert set(sv_structs) == set(EXPECTED_STRUCT_BYTES)
    for name, expected_bytes in EXPECTED_STRUCT_BYTES.items():
        assert c_structs[name] == sv_structs[name], f"field mismatch on {name}"
        computed = _compute_zero_padding_size(name, c_structs)
        assert computed == expected_bytes, (
            f"{name}: computed {computed} B != expected {expected_bytes} B"
        )


def test_dpi_svh_and_c_header_function_signature_bijection() -> None:
    c_funcs = _parse_c_dpi_functions(DPI_C_H.read_text(encoding="utf-8"))
    sv_imports = _parse_sv_dpi_imports(DPI_SVH.read_text(encoding="utf-8"))
    assert len(c_funcs) == 40
    assert set(c_funcs) == set(sv_imports)
    sv_ret_to_c = {
        "void": "void",
        "chandle": "void*",
        "string": "const char*",
        "int": "int32_t",
        "int unsigned": "uint32_t",
    }
    for fname, (c_ret, c_args) in c_funcs.items():
        sv_ret, sv_args = sv_imports[fname]
        assert sv_ret_to_c[sv_ret] == c_ret, f"return mismatch on {fname}"
        assert len(sv_args) == len(c_args), f"arity mismatch on {fname}"
        for idx, ((direction, sv_type), c_arg) in enumerate(
            zip(sv_args, c_args)
        ):
            assert _sv_param_matches_c(direction, sv_type, c_arg), (
                f"param {idx} mismatch on {fname}: SV=({direction} {sv_type}) "
                f"vs C=({c_arg})"
            )
