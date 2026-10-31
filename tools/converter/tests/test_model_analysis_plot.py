# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Dense compute plots retain readable labels and complete, normalized details."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from PIL import Image

from converter.utils.plotting import plot_model_analysis


def assert_labels_clear(figure):
    renderer = RendererAgg(1, 1, figure.dpi)
    axes = figure.axes[0]
    boxes = []
    for label in [*figure.texts, *axes.texts]:
        box = label.get_window_extent(renderer)
        assert figure.bbox.contains(box.x0, box.y0)
        assert figure.bbox.contains(box.x1, box.y1)
        if (label.get_gid() or "").endswith("-type"):
            assert box.x1 < axes.bbox.x0
        if (label.get_gid() or "").endswith("-share"):
            assert box.x0 > axes.bbox.x1
        boxes.append(box)
    active = []
    for box in sorted(boxes, key=lambda b: b.y0):
        active = [other for other in active if other.y1 >= box.y0]
        assert not any(box.overlaps(other) for other in active)
        active.append(box)


@pytest.mark.parametrize("count", [12, 1000])
def test_overview_and_complete_svg_labels(tmp_path, monkeypatch, count):
    long_name = "CUSTOM_<operator>&\n" + "LONG_NAME_" * 30
    rows = [
        {
            "idx": f"[op]{3 * i}",
            "Layer (type)": long_name if i == 0 else "CONV_2D",
            "MACs": i + 1,
        }
        for i in range(count)
    ]
    # Include populated input/total names so filtering cannot depend on empty cells.
    rows += [
        {"idx": "[tensor]0", "Layer (type)": "Input", "MACs": 0},
        {
            "idx": "Total",
            "Layer (type)": "All operators",
            "MACs": sum(range(1, count + 1)),
        },
    ]
    csv = tmp_path / "model.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    original = csv.read_bytes()
    figures = {}
    savefig, draw = Figure.savefig, FigureCanvasAgg.draw

    def capture(figure, path, *args, **kwargs):
        figures[Path(path).suffix] = figure
        return savefig(figure, path, *args, **kwargs)

    def bounded_draw(canvas):
        assert canvas.figure.get_figheight() <= 12.5
        return draw(canvas)

    monkeypatch.setattr(Figure, "savefig", capture)
    monkeypatch.setattr(FigureCanvasAgg, "draw", bounded_draw)
    png = tmp_path / "model.png"
    plot_model_analysis(csv, png)
    assert csv.read_bytes() == original
    for extension, figure in figures.items():
        axes = figure.axes[0]
        assert len(axes.patches) == count
        total = sum(range(1, count + 1))
        assert [bar.get_width() for bar in axes.patches] == pytest.approx(
            [(i + 1) / total for i in range(count)]
        )
        assert_labels_clear(figure)
        assert all(label.get_fontsize() >= 9 for label in axes.texts)
        if extension == ".svg" or count == 12:
            assert len(axes.texts) == 3 * count
        else:
            assert 0 < len(axes.texts) < 3 * count
            assert f"operator-{count - 1}-id" in {
                label.get_gid() for label in axes.texts
            }
    with Image.open(png) as image:
        assert image.width == 2430
        assert image.height <= 2250
    svg = ET.parse(png.with_suffix(".svg"))
    groups = {node.get("id"): node for node in svg.iter()}
    for i in range(count):
        title = groups[f"operator-{i}"].find("{http://www.w3.org/2000/svg}title")
        assert title is not None
        assert rows[i]["Layer (type)"] in title.text
        assert f"Operator [op]{3 * i} |" in title.text
        assert f"Reported MACs: {i + 1:,} |" in title.text
    assert "operator-0-type" in groups  # The full SVG retains even low-cost operators.


@pytest.mark.parametrize("count", [0, 3])
def test_empty_and_zero_compute_models(tmp_path, count):
    csv = tmp_path / "zero.csv"
    pd.DataFrame(
        [
            {"idx": f"[op]{i}", "Layer (type)": "RESHAPE", "MACs": 0}
            for i in range(count)
        ],
        columns=["idx", "Layer (type)", "MACs"],
    ).to_csv(csv, index=False)
    plot_model_analysis(csv, tmp_path / "zero.png")
    assert (tmp_path / "zero.png").is_file()
    tree = ET.parse(tmp_path / "zero.svg")
    titles = [node.text for node in tree.iter("{http://www.w3.org/2000/svg}title")]
    assert all("Share: N/A" in title for title in titles)
    assert len(titles) == 4 * count
