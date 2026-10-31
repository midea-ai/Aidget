# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Pin allocation offsets for overlapping lifetimes and reused storage."""

import pandas as pd
import pytest

from converter.utils.tensor_address_allocation import BinPacking


@pytest.mark.parametrize(
    "method,offsets,peak",
    [
        ("greedy_ESF", [0, 8, 0, 8, 6], 20),
        ("greedy_EDF", [0, 8, 0, 8, 6], 20),
        ("greedy_LLF", [4, 0, 4, 0, 12], 14),
    ],
)
def test_allocation_layout(tmp_path, method, offsets, peak):
    source, output = tmp_path / "lifetime.csv", tmp_path / "offsets.csv"
    source.write_text(
        "id,lower,upper,size\n0,0,2,8\n1,1,5,4\n2,2,4,6\n3,5,8,12\n4,3,6,2\n"
    )
    allocator = BinPacking(source, output)
    getattr(allocator, method)()
    rows = pd.read_csv(output).sort_values("id")
    assert rows["offset"].tolist() == offsets
    assert allocator.max_memory_usage == peak
    for i, left in rows.iterrows():
        for j, right in rows.iterrows():
            if i >= j or left.upper <= right.lower or right.upper <= left.lower:
                continue
            assert (
                left.offset + left["size"] <= right.offset
                or right.offset + right["size"] <= left.offset
            )


def test_first_fit_uses_exact_gap_in_unsorted_live_allocations():
    assert (
        BinPacking._find_offset(
            [{"offset": 32, "size": 16}, {"offset": 0, "size": 16}], 16
        )
        == 16
    )
