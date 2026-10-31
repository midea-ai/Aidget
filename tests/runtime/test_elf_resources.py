# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Verify section accounting with a small ELF fixture including NOBITS and debug data."""

import struct

import pytest
from check.measure_elf_resources import measure_elf


def test_elf_report_excludes_debug_and_does_not_store_bss(tmp_path):
    pytest.importorskip("elftools")
    names = b"\0.text\0.rodata\0.data\0.bss\0.debug_info\0.shstrtab\0"
    payload = b"\x00" * (4 + 8 + 12 + 100) + names
    shoff = 64 + len(payload)
    ident = b"\x7fELF\x02\x01\x01" + b"\0" * 9
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", ident, 2, 243, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 7, 6
    )
    sections = [b"\0" * 64]
    for name, kind, flags, offset, size in (
        (b".text", 1, 6, 64, 4),
        (b".rodata", 1, 2, 68, 8),
        (b".data", 1, 3, 76, 12),
        (b".bss", 8, 3, 88, 32),
        (b".debug_info", 1, 0, 88, 100),
        (b".shstrtab", 3, 0, 188, len(names)),
    ):
        sections.append(
            struct.pack(
                "<IIQQQQIIQQ",
                names.index(name),
                kind,
                flags,
                0,
                offset,
                size,
                0,
                0,
                1,
                0,
            )
        )
    path = tmp_path / "fixture.elf"
    path.write_bytes(header + payload + b"".join(sections))
    result = measure_elf(path)
    assert result["code_bytes"] == 4
    assert result["readonly_data_bytes"] == 8
    assert result["initialized_data_bytes"] == 12
    assert result["bss_bytes"] == 32
    assert result["static_writable_bytes"] == 44
    assert result["loadable_section_payload_bytes"] == 24
    assert result["stack_peak_bytes"] is None
    assert len(result["sections"]) == 4
    data = bytearray(path.read_bytes())
    struct.pack_into(
        "<H", data, 16, 1
    )  # ET_REL must not be reported as final firmware.
    path.write_bytes(data)
    with pytest.raises(ValueError, match="linked"):
        measure_elf(path)
