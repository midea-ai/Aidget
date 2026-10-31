# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Fill target section measurements in resources.json from a linked firmware ELF.

Run after the board linker. Archive/object-file sizes are not firmware sizes.
Stack and dynamic heap peaks require measurement on the target and stay unknown.
"""

import argparse
import json
from pathlib import Path


def measure_elf(path):
    from elftools.elf.elffile import ELFFile

    totals = {
        "code_bytes": 0,
        "readonly_data_bytes": 0,
        "initialized_data_bytes": 0,
        "bss_bytes": 0,
    }
    sections = []
    with Path(path).open("rb") as source:
        elf = ELFFile(source)
        if elf.header["e_type"] not in ("ET_EXEC", "ET_DYN"):
            raise ValueError(
                "Expected a linked executable ELF, not a relocatable object"
            )
        for section in elf.iter_sections():
            flags, size = section["sh_flags"], section["sh_size"]
            if (
                not flags & 2 or not size
            ):  # SHF_ALLOC; debug/symbol sections are excluded.
                continue
            if section["sh_type"] == "SHT_NOBITS":
                category = "bss_bytes"
            elif flags & 4:  # SHF_EXECINSTR
                category = "code_bytes"
            elif flags & 1:  # SHF_WRITE
                category = "initialized_data_bytes"
            else:
                category = "readonly_data_bytes"
            totals[category] += size
            sections.append({"name": section.name, "bytes": size, "category": category})
        totals.update(
            {
                "elf_machine": elf.header["e_machine"],
                "elf_class": elf.elfclass,
                "sections": sections,
                "stack_peak_bytes": None,
                "static_writable_bytes": totals["initialized_data_bytes"]
                + totals["bss_bytes"],
                "loadable_section_payload_bytes": sum(totals.values()),
            }
        )
        # NOBITS occupies address space but has no stored payload.
        totals["loadable_section_payload_bytes"] -= totals["bss_bytes"]
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument(
        "--report", type=Path, required=True, help="Conversion resources.json to update"
    )
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    report["target_measurements"] = measure_elf(args.elf)
    report["target_measurements"]["elf_file"] = str(args.elf)
    report["notes"].append(
        "ELF counts cover allocated section payloads, not image padding, bootloader, external storage or runtime peaks. "
        "Static writable bytes include any arenas reserved by the application; do not add them twice."
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["target_measurements"], indent=2))


if __name__ == "__main__":
    main()
