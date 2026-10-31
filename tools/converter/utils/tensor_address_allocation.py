# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

import logging
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox

from converter.utils.plotting import add_svg_tooltips
from converter.utils.resource_report import memory_reuse_summary

MINIMALLOC_DIR = Path(__file__).resolve().parents[3] / "third_party" / "minimalloc"
logger = logging.getLogger(__name__)


class BinPacking:
    def __init__(self, csv_input, csv_output):
        """
        Initialize the Bin Packing problem.
        """
        self.csv_input = csv_input
        self.csv_output = csv_output
        self.tensor_lifetime = pd.read_csv(csv_input)
        self.max_memory_usage = 0

    def greedy_ESF(self):  # Earliest Start First (ESF)
        tensor_lifetime = self.tensor_lifetime.sort_values(
            by=["lower", "id"], kind="mergesort"
        )
        offsets = {}
        active_tensors = []

        for _, row in tensor_lifetime.iterrows():
            active_tensors = [
                tensor for tensor in active_tensors if tensor["upper"] > row["lower"]
            ]
            current_offset = 0
            while any(
                tensor["offset"] < current_offset + row["size"]
                and tensor["offset"] + tensor["size"] > current_offset
                for tensor in active_tensors
            ):
                current_offset += 1

            offsets[row["id"]] = current_offset
            active_tensors.append(
                {
                    "id": row["id"],
                    "lower": row["lower"],
                    "upper": row["upper"],
                    "size": row["size"],
                    "offset": current_offset,
                }
            )
            self.max_memory_usage = max(
                self.max_memory_usage, current_offset + row["size"]
            )

        self._save_offsets(tensor_lifetime, offsets)

    def greedy_EDF(self):  # Earliest Deadline First (EDF)
        self._allocate_ordered(
            self.tensor_lifetime.sort_values(by=["upper", "id"], kind="mergesort")
        )

    def greedy_LLF(self):  # Longest Lifetime First (LLF)
        self.tensor_lifetime["lifetime_length"] = (
            self.tensor_lifetime["upper"] - self.tensor_lifetime["lower"]
        )
        # Stable secondary key: equal lifetimes must not depend on quicksort ties.
        self._allocate_ordered(
            self.tensor_lifetime.sort_values(
                by=["lifetime_length", "id"],
                ascending=[False, True],
                kind="mergesort",
            ),
            check_future_overlap=True,
        )

    @staticmethod
    def _find_offset(active_tensors, size):
        """First fitting gap among live allocations, including exact fits."""
        offset = 0
        for tensor in sorted(active_tensors, key=lambda tensor: tensor["offset"]):
            if offset + size <= tensor["offset"]:
                return offset
            offset = max(offset, tensor["offset"] + tensor["size"])
        return offset

    def _allocate_ordered(self, tensor_lifetime, check_future_overlap=False):
        offsets = {}
        processed_tensors = []
        for _, row in tensor_lifetime.iterrows():
            active_tensors = [
                tensor
                for tensor in processed_tensors
                if tensor["upper"] > row["lower"]
                and (not check_future_overlap or tensor["lower"] < row["upper"])
            ]
            offset = self._find_offset(active_tensors, row["size"])
            offsets[row["id"]] = offset
            processed_tensors.append(
                {
                    "lower": row["lower"],
                    "upper": row["upper"],
                    "size": row["size"],
                    "offset": offset,
                }
            )
            self.max_memory_usage = max(self.max_memory_usage, offset + row["size"])
        self._save_offsets(tensor_lifetime, offsets)

    def _save_offsets(self, tensor_lifetime, offsets):
        tensor_lifetime["offset"] = tensor_lifetime["id"].map(offsets)
        tensor_lifetime.to_csv(self.csv_output, index=False)
        logger.debug("Maximum memory usage: %s", self.max_memory_usage)
        logger.debug("Results saved to %s", self.csv_output)

    def run_minimalloc(self):
        # Official C++ implementation, kept outside the local Python port.
        # Only the trusted repository-local executable may be selected.
        executable = MINIMALLOC_DIR.parents[1] / "build/minimalloc-official/minimalloc"
        normalized = Path(self.csv_output).with_suffix(".minimalloc-input.csv")
        # The official CSV parser requires LF column names (not size\r).
        self.tensor_lifetime.to_csv(normalized, index=False, lineterminator="\n")
        capacity = max(100_000_000, int(self.tensor_lifetime["size"].sum()))
        minimalloc_command = [
            str(executable),
            f"--capacity={capacity}",
            "--minimize_capacity",
            "--timeout=30s",
            "--validate",
            "--input=" + str(normalized),
            "--output=" + str(self.csv_output),
        ]

        # Paths remain individual option values; no shell interprets their contents.
        result = subprocess.run(
            minimalloc_command,
            check=False,
            shell=False,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            print("Error running minimalloc:", result.stderr)
            return False
        else:
            logger.debug("minimalloc ran successfully")
            return True

    def run_minimalloc_py(self):
        try:
            _mini = str(MINIMALLOC_DIR)
            if _mini not in sys.path:
                sys.path.insert(0, _mini)
            from minimalloc import from_csv, to_csv

            from converter.utils.minimalloc_planner import optimize

            with open(self.csv_input, "r") as f:
                problem = from_csv(f.read())
            problem.capacity = 100_000_000
            solution, report = optimize(problem, timeout=10)
            with open(self.csv_output, "w") as f:
                f.write(to_csv(problem, solution))
            import json

            Path(self.csv_output).with_suffix(".planner.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            logger.debug("minimalloc (Python) ran successfully")
            return True
        except (OSError, ValueError, RuntimeError, ImportError) as e:
            print("Error running minimalloc (Python):", e)
            return False

    def plot_memory_allocation(self, image_path, show_image=True):
        data = pd.read_csv(self.csv_output)
        self.max_memory_usage = (
            int((data["offset"] + data["size"]).max()) if len(data) else 0
        )
        end = max(1, int(data["upper"].max())) if len(data) else 1
        # Bound raster dimensions even for graphs with thousands of operators.
        width = min(24, max(12, end / 10))
        reuse = memory_reuse_summary(data["size"], self.max_memory_usage)
        height = 7.5
        if show_image:
            fig, ax = plt.subplots(figsize=(width, height), dpi=180)
            display_canvas = fig.canvas
        else:
            fig = Figure(figsize=(width, height), dpi=180)
            ax = fig.subplots()
        # File rendering must not depend on a GUI backend's Retina/display DPI.
        FigureCanvasAgg(fig)
        fig.set_dpi(180)
        try:
            ax.set_position((0.08, 0.15, 0.90, 0.60))
            unit, scale = "bytes", 1
            for name, divisor in (("MiB", 1024**2), ("KiB", 1024)):
                if self.max_memory_usage >= divisor:
                    unit, scale = name, divisor
                    break
            ax.set(xlim=(0, end), ylim=(0, max(1, self.max_memory_usage)))
            ax.set_xlabel("Operator step (lifetime [start, end))", fontsize=10)
            ax.set_ylabel(f"Memory offset ({unit})", fontsize=10)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=int(width), integer=True))
            ticks = MaxNLocator(nbins=7).tick_values(
                0, max(1, self.max_memory_usage) / scale
            )
            ax.yaxis.set_major_locator(FixedLocator(ticks * scale))
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda value, _: f"{value / scale:g}")
            )
            ax.tick_params(labelsize=9)
            ax.set_axisbelow(True)
            ax.grid(color="#d7e0e7", linestyle="--", linewidth=0.6)
            for spine in ax.spines.values():
                spine.set_zorder(0)
            fig.suptitle(
                "Tensor memory allocation",
                x=0.08,
                y=1 - 0.28 / height,
                ha="left",
                fontsize=15,
            )
            percent = reuse["saved_percent"]
            savings = f"{percent:.2f}%" if percent is not None else "N/A"
            for x, heading, value in (
                (0.08, "Without reuse", f"{reuse['without_reuse_bytes']:,} bytes"),
                (0.40, "With reuse", f"{reuse['with_reuse_bytes']:,} bytes"),
                (0.72, f"Saved ({reuse['saved_bytes']:,} bytes)", savings),
            ):
                fig.text(x, 0.90, heading, fontsize=10, color="#52616b")
                fig.text(x, 0.855, value, fontsize=14, color="#17394a")
            fig.text(
                0.08,
                0.79,
                f"{len(data):,} planned allocations | Tensor pool memory",
                fontsize=9,
                color="#426474",
            )
            tooltips = {}
            labeled = _draw_allocation_blocks(ax, data, tooltips)
            fig.text(
                0.08,
                0.055,
                "Includes any pooled workspace and recorded padding; excludes weights, external scratch, stack and allocator overhead.",
                fontsize=8,
                color="#52616b",
            )
            fig.text(
                0.08,
                0.025,
                f"{labeled} / {len(data)} IDs shown where they fit. SVG: hover for full details; CSV: all values.",
                fontsize=8,
                color="#52616b",
            )
            if not len(data):
                ax.text(
                    0.5,
                    0.5,
                    "No allocations",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            image_path = Path(image_path)
            if image_path.suffix.lower() != ".svg":
                fig.savefig(image_path, dpi=fig.dpi)
            svg_path = image_path.with_suffix(".svg")
            fig.savefig(svg_path, metadata={"Date": None})
            add_svg_tooltips(svg_path, tooltips)
            if show_image:
                fig.set_canvas(display_canvas)
                plt.show()
        finally:
            plt.close(fig)


def _draw_allocation_blocks(ax, data, tooltips):
    fig = ax.figure
    blocks = []
    for index, row in enumerate(data.itertuples(index=False)):
        identifier = str(row.id)
        key = f"allocation-{index}"
        patch = plt.Rectangle(
            (row.lower, row.offset),
            row.upper - row.lower,
            row.size,
            edgecolor="#426474",
            facecolor="#bfdde8",
            linewidth=0.5,
            gid=key,
        )
        ax.add_patch(patch)
        blocks.append((patch, identifier, key))
        tooltips[key] = (
            f"Tensor {identifier} | Lifetime [{row.lower}, {row.upper}) | "
            f"Offset: {row.offset:,} bytes | Size: {row.size:,} bytes"
        )

    # Measure text after the final axes layout, at the PNG's actual DPI.
    # Keep labels centered in their own blocks; never displace tiny labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    padding = renderer.points_to_pixels(2)
    occupied = []
    for patch, identifier, key in sorted(
        blocks,
        key=lambda item: item[0].get_width() * item[0].get_height(),
        reverse=True,
    ):
        bounds = Bbox.intersection(patch.get_window_extent(renderer), ax.bbox)
        if bounds is None:
            continue
        if bounds.width < 2 * padding or bounds.height < renderer.points_to_pixels(12):
            continue
        label = ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_y() + patch.get_height() / 2,
            identifier,
            ha="center",
            va="center",
            color="#17394a",
            clip_on=True,
            rotation_mode="anchor",
            gid=f"{key}-label",
        )
        # Tall, narrow blocks can carry a rotated ID without callouts.
        for fontsize, rotation in ((9, 0), (8, 0), (9, 90), (8, 90)):
            label.set_fontsize(fontsize)
            label.set_rotation(rotation)
            box = label.get_window_extent(renderer).padded(padding)
            if (
                bounds.contains(box.x0, box.y0)
                and bounds.contains(box.x1, box.y1)
                and not any(box.overlaps(other) for other in occupied)
            ):
                occupied.append(box)
                tooltips[f"{key}-label"] = tooltips[key]
                break
        else:
            label.remove()
    return len(occupied)


def tensor_address_allocation(
    method="minimalloc_py", analysis_dir="./models/generated/analysis"
):
    csv_input = f"{analysis_dir}/tensor_lifetime.csv"
    csv_output = f"{analysis_dir}/tensor_lifetime_offset.csv"
    image_path = f"{analysis_dir}/tensor_lifetime_offset.png"
    bin_packing = BinPacking(csv_input, csv_output)

    if method == "greedy_esf":  # Earliest Start First (ESF)
        bin_packing.greedy_ESF()
    elif method == "greedy_edf":  # Earliest Deadline First (EDF)
        bin_packing.greedy_EDF()
    elif method == "greedy_llf":  # Longest Lifetime First (LLF)
        bin_packing.greedy_LLF()
    elif method == "minimalloc":
        if not bin_packing.run_minimalloc():
            print("Failed to run minimalloc. Exiting.")
    elif method == "minimalloc_py":
        if not bin_packing.run_minimalloc_py():
            print("Failed to run minimalloc (Python). Exiting.")
    else:
        raise ValueError(f"Unknown method: {method}")

    bin_packing.plot_memory_allocation(image_path, show_image=False)
    logger.debug(
        "Model requires a tensor_memory_pool size of %s bytes.",
        bin_packing.max_memory_usage,
    )
    return bin_packing.max_memory_usage
