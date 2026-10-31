# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Headless analysis figures with bounded raster size and readable SVG details."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.transforms import blended_transform_factory


def add_svg_tooltips(path, tooltips):
    """Native SVG titles expose complete values without JavaScript."""
    namespace = "http://www.w3.org/2000/svg"
    ET.register_namespace("", namespace)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(path)
    for element in tree.iter():
        tooltip = tooltips.get(element.get("id"))
        if tooltip is not None:
            title = ET.Element(f"{{{namespace}}}title")
            title.text = tooltip
            element.insert(0, title)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _fit_text(label, width, renderer):
    """Ellipsize exceptionally long labels, keeping a readable font size."""
    original = label.get_text()
    if label.get_window_extent(renderer).width <= width:
        return
    low, high = 0, len(original)
    while low < high:
        middle = (low + high + 1) // 2
        label.set_text(original[:middle] + "...")
        if label.get_window_extent(renderer).width <= width:
            low = middle
        else:
            high = middle - 1
    label.set_text(original[:low] + "...")


def _model_analysis_figure(data, total, *, overview):
    count = len(data)
    width, row_height = 13.5, 0.28
    height = max(5.2, count * row_height + 2.05)
    if overview:
        height = min(12.5, height)
    figure = Figure(figsize=(width, height), dpi=180)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    figure.subplots_adjust(
        left=5.3 / width,
        right=12 / width,
        bottom=0.8 / height,
        top=1 - 1.25 / height,
    )
    # All margins and row spacing are physical sizes, including in tall SVGs.
    figure.text(
        0.55 / width, 1 - 0.4 / height, "Compute distribution by operator", fontsize=15
    )
    figure.text(
        0.55 / width,
        1 - 0.72 / height,
        f"{count:,} operators  |  Reported MACs: {total:,.0f}",
        fontsize=10,
        color="#426474",
    )
    for x, heading in ((0.55, "Op."), (1.7, "Operator type"), (12.2, "Share")):
        figure.text(x / width, 1 - 1.12 / height, heading, fontsize=9, color="#52616b")
    shares = data["MACs"].to_numpy() / total if total else [0.0] * count
    maximum = max(shares, default=0)
    axes.set(
        xlim=(0, maximum * 1.05 if maximum else 1),
        ylim=(max(count, 1) - 0.5, -0.5),
        xlabel="Share of reported MACs",
    )
    axes.set_yticks([])
    axes.xaxis.set_major_locator(MaxNLocator(nbins=6))
    axes.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes.tick_params(labelsize=9)
    axes.set_axisbelow(True)
    axes.grid(axis="x", color="#d7e0e7", linestyle="--", linewidth=0.6)
    axes.spines[["top", "right", "left"]].set_visible(False)
    bars = axes.barh(range(count), shares, height=0.68, color="#9ecbdc")

    # Keep the most expensive operators labeled when the PNG needs thinning.
    stride = max(1, math.ceil(count * row_height / (height - 2.05)))
    selected = []
    for index in sorted(range(count), key=lambda index: (-shares[index], index)):
        if not overview or all(abs(index - other) >= stride for other in selected):
            selected.append(index)
    selected = set(selected)
    transform = blended_transform_factory(figure.transFigure, axes.transData)
    # Measuring with a tiny renderer avoids allocating a huge bitmap for the SVG.
    renderer = RendererAgg(1, 1, figure.dpi)
    tooltips = {}
    for index, (row, bar, share) in enumerate(
        zip(data.to_dict("records"), bars, shares)
    ):
        key = f"operator-{index}"
        identifier = row["idx"].removeprefix("[op]")
        percentage = f"{share * 100:.3g}%" if total else "N/A"
        tooltip = (
            f"Operator {row['idx']} | {row['Layer (type)']} | "
            f"Reported MACs: {row['MACs']:,.0f} | Share: {percentage}"
        )
        bar.set_gid(key)
        tooltips[key] = tooltip
        if index not in selected:
            continue
        for field, x, text, available in (
            ("id", 0.55, identifier, 1.0),
            ("type", 1.7, row["Layer (type)"], 3.4),
            ("share", 12.2, percentage, 1.1),
        ):
            label = axes.text(
                x / width,
                index,
                " ".join(text.split()),
                transform=transform,
                va="center",
                ha="left",
                fontsize=9,
                color="#17394a",
                clip_on=False,
                parse_math=False,
                gid=f"{key}-{field}",
            )
            _fit_text(label, available * figure.dpi, renderer)
            tooltips[label.get_gid()] = tooltip
    if not count:
        axes.text(
            0.5, 0.5, "No operators to display", transform=axes.transAxes, ha="center"
        )
    if overview:
        footer = (
            f"{len(selected)} / {count} operator labels shown. "
            "The SVG lists every operator with fixed row spacing; hover for full details."
        )
    else:
        footer = "Shares use the complete model total. Hover over bars or labels for full names and exact values."
    figure.text(0.55 / width, 0.18 / height, footer, fontsize=8, color="#52616b")
    return figure, tooltips


def plot_model_analysis(output_csv, output_image_path, show_image=False):
    data = pd.read_csv(output_csv)
    required = {"idx", "Layer (type)", "MACs"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns in the CSV file: {sorted(missing)}")
    # Explicitly exclude graph inputs and totals, even if they have populated labels.
    data = data.loc[data["idx"].astype(str).str.fullmatch(r"\[op\]\d+")].copy()
    data["Layer (type)"] = data["Layer (type)"].fillna("Unknown").astype(str)
    data["MACs"] = pd.to_numeric(data["MACs"], errors="raise")
    if any(not math.isfinite(value) or value < 0 for value in data["MACs"]):
        raise ValueError("Operator MACs must be finite and nonnegative.")
    total = math.fsum(data["MACs"])
    output = Path(output_image_path)
    overview, _ = _model_analysis_figure(data, total, overview=True)
    try:
        if output.suffix.lower() != ".svg":
            overview.savefig(output, dpi=overview.dpi)
        detail, tooltips = _model_analysis_figure(data, total, overview=False)
        try:
            svg_path = output.with_suffix(".svg")
            detail.savefig(svg_path, metadata={"Date": None})
            add_svg_tooltips(svg_path, tooltips)
        finally:
            plt.close(detail)
        if show_image:
            # Display the bounded overview, never rasterize the full detail SVG.
            preview, axes = plt.subplots(figsize=overview.get_size_inches())
            try:
                overview.canvas.draw()
                axes.imshow(overview.canvas.buffer_rgba())
                axes.set_axis_off()
                preview.tight_layout(pad=0)
                plt.show()
            finally:
                plt.close(preview)
    finally:
        plt.close(overview)
