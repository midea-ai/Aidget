# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Saved allocation charts remain legible when blocks are dense or very small."""

import xml.etree.ElementTree as ET

import pandas as pd
import pytest
from matplotlib.figure import Figure
from PIL import Image

from converter.utils.tensor_address_allocation import BinPacking


def test_dense_plot_keeps_labels_inside_blocks_and_all_details_in_svg(
    tmp_path, monkeypatch
):
    rows = [{"id": 10, "lower": 0, "upper": 500, "size": 65536, "offset": 0}]
    rows.extend(
        {"id": 100000 + i, "lower": 0, "upper": 500, "size": 16, "offset": 65536 + i * 16}
        for i in range(200)
    )
    rows.append({"id": 222222222, "lower": 1000, "upper": 1018, "size": 32768, "offset": 0})
    # The timeline can be much longer than the number of allocations.
    rows.append({"id": 987654321, "lower": 1500, "upper": 1501, "size": 32768, "offset": 0})
    csv = tmp_path / "offsets.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    original_csv = csv.read_bytes()
    saved = []
    savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        saved.append(figure)
        return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    allocator = BinPacking(csv, csv)
    png = tmp_path / "offsets.png"
    allocator.plot_memory_allocation(png, show_image=False)
    assert csv.read_bytes() == original_csv
    assert allocator.max_memory_usage == 68736

    figure = saved[0]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    axes = figure.axes[0]
    assert axes.get_xlim() == (0, 1501)
    patches = {patch.get_gid(): patch for patch in axes.patches}
    assert len(patches) == len(rows)
    assert 0 < len(axes.texts) < len(rows)
    boxes = []
    for label in axes.texts:
        block = patches[label.get_gid().removesuffix("-label")].get_window_extent(
            renderer
        )
        box = label.get_window_extent(renderer)
        assert block.contains(box.x0, box.y0) and block.contains(box.x1, box.y1)
        assert (box.x0 + box.x1) / 2 == pytest.approx((block.x0 + block.x1) / 2)
        assert (box.y0 + box.y1) / 2 == pytest.approx((block.y0 + block.y1) / 2)
        assert not any(box.overlaps(other) for other in boxes)
        assert label.get_fontsize() >= 8
        boxes.append(box)
    assert "987654321" not in {label.get_text() for label in axes.texts}
    assert "222222222" in {label.get_text() for label in axes.texts}
    assert len(figure.axes) == 1
    with Image.open(png) as image:
        assert image.size == (4320, 1350)

    svg = ET.parse(png.with_suffix(".svg"))
    elements = {element.get("id"): element for element in svg.iter()}
    for i, row in enumerate(rows):
        title = elements[f"allocation-{i}"].find("{http://www.w3.org/2000/svg}title")
        assert title is not None
        assert title.text == (
            f"Tensor {row['id']} | Lifetime [{row['lower']}, {row['upper']}) | "
            f"Offset: {row['offset']:,} bytes | Size: {row['size']:,} bytes"
        )


def test_empty_allocation_plot(tmp_path):
    csv = tmp_path / "empty.csv"
    csv.write_text("id,lower,upper,size,offset\n")
    allocator = BinPacking(csv, csv)
    allocator.plot_memory_allocation(tmp_path / "empty.png", show_image=False)
    assert allocator.max_memory_usage == 0
    assert (tmp_path / "empty.svg").is_file()
    with Image.open(tmp_path / "empty.png") as image:
        assert image.size == (2160, 1350)


def test_tiny_allocations_remain_in_one_overview_with_memory_summary(
    tmp_path, monkeypatch
):
    csv = tmp_path / "offsets.csv"
    csv.write_text(
        "id,lower,upper,size,offset\n10,0,10,37632,0\n19,10,12,48,336\n20,11,12,48,0\n"
    )
    original = csv.read_bytes()
    saved = []
    savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        saved.append(figure)
        return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    allocator = BinPacking(csv, csv)
    allocator.plot_memory_allocation(tmp_path / "offsets.png", show_image=False)
    assert allocator.max_memory_usage == 37632
    assert csv.read_bytes() == original
    figure = saved[0]
    assert len(figure.axes) == 1
    overview = figure.axes[0]
    assert overview.get_xlim() == (0, 12)
    assert overview.get_ylim() == (0, 37632)
    assert len(overview.patches) == 3
    for patch, x, y in ((overview.patches[1], 10, 336), (overview.patches[2], 11, 0)):
        assert (patch.get_x(), patch.get_y(), patch.get_height()) == (x, y, 48)
    text = {item.get_text() for item in figure.texts}
    assert {"37,728 bytes", "37,632 bytes", "Saved (96 bytes)", "0.25%"} <= text
    renderer = figure.canvas.get_renderer()
    boxes = [item.get_window_extent(renderer) for item in figure.texts]
    for i, box in enumerate(boxes):
        assert figure.bbox.contains(box.x0, box.y0) and figure.bbox.contains(
            box.x1, box.y1
        )
        assert not any(box.overlaps(other) for other in boxes[i + 1 :])
