#!/usr/bin/env python3
# Copyright (c) 2023-2026 Midea (local Python port and integration changes).
# SPDX-License-Identifier: Apache-2.0
# Based on Google MiniMalloc; see README.md and LICENSE.upstream.
# Modified by ZhaoDongyu: local Python port and integration adaptations.
# This file is a local implementation, not the official upstream Python bindings.
# Aidget-specific allocation policy is implemented separately in
# tools/converter/utils/minimalloc_planner.py.
"""
MiniMalloc: A Lightweight Memory Allocator for Hardware-Accelerated Machine Learning

This is a Python port of the C++ implementation from ASPLOS 2023.
Original paper: https://doi.org/10.1145/3623278.3624752
"""

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Set, Tuple, Dict
from collections import deque


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class Interval:
    """Represents a half-open interval [lower, upper)."""
    lower: int = 0
    upper: int = 0

    def __eq__(self, other):
        return self.lower == other.lower and self.upper == other.upper

    def __lt__(self, other):
        if self.lower != other.lower:
            return self.lower < other.lower
        return self.upper < other.upper


@dataclass
class Gap:
    """Represents a gap in a buffer's lifespan."""
    lifespan: Interval
    window: Optional[Interval] = None

    def __eq__(self, other):
        return self.lifespan == other.lifespan and self.window == other.window


@dataclass
class Buffer:
    """Represents a memory buffer with a lifespan and size."""
    id: str
    lifespan: Interval
    size: int
    alignment: int = 1
    gaps: List[Gap] = field(default_factory=list)
    offset: Optional[int] = None
    hint: Optional[int] = None

    def area(self) -> int:
        """Returns the product of size and lifespan length."""
        return self.size * (self.lifespan.upper - self.lifespan.lower)

    def effective_size(self, other: 'Buffer') -> Optional[int]:
        """Calculates effective size when placing this buffer above 'other'."""
        if self.lifespan.upper <= other.lifespan.lower:
            return None
        if other.lifespan.upper <= self.lifespan.lower:
            return None

        # Create points for sweep line algorithm
        points = []
        points.append((0, self.lifespan.lower, 'left', Interval(0, self.size)))
        points.append((0, self.lifespan.upper, 'right', None))
        points.append((1, other.lifespan.lower, 'left', Interval(0, other.size)))
        points.append((1, other.lifespan.upper, 'right', None))

        for gap in self.gaps:
            points.append((0, gap.lifespan.lower, 'right_gap', gap.window))
            points.append((0, gap.lifespan.upper, 'left_gap', Interval(0, self.size)))

        for gap in other.gaps:
            points.append((1, gap.lifespan.lower, 'right_gap', gap.window))
            points.append((1, gap.lifespan.upper, 'left_gap', Interval(0, other.size)))

        # Sort points
        def point_key(p):
            buf_idx, time_val, ptype, _ = p
            type_order = {'left': 0, 'left_gap': 1, 'right_gap': 2, 'right': 3}
            return (time_val, type_order.get(ptype, 4), buf_idx)

        points.sort(key=point_key)

        windows = [None, None]
        effective_size = None
        last_time = None

        for buf_idx, time_val, ptype, window in points:
            if last_time is not None and time_val > last_time:
                if windows[0] is not None and windows[1] is not None:
                    diff = windows[0].upper - windows[1].lower
                    if effective_size is None or effective_size < diff:
                        effective_size = diff
            last_time = time_val
            windows[buf_idx] = window

        return effective_size

    def __eq__(self, other):
        return (self.id == other.id and
                self.lifespan == other.lifespan and
                self.size == other.size and
                self.alignment == other.alignment and
                self.offset == other.offset and
                self.gaps == other.gaps)


@dataclass
class Solution:
    """Represents a solution with offsets for all buffers."""
    offsets: List[int]

    def __eq__(self, other):
        return self.offsets == other.offsets


@dataclass
class Problem:
    """Represents a memory allocation problem."""
    buffers: List[Buffer]
    capacity: int = 0

    def strip_solution(self) -> Solution:
        """Extracts solution from buffer offsets."""
        offsets = []
        for buffer in self.buffers:
            if buffer.offset is None:
                raise ValueError("Buffer found with no offset")
            offsets.append(buffer.offset)
            buffer.offset = None
        return Solution(offsets)

    def __eq__(self, other):
        return self.buffers == other.buffers and self.capacity == other.capacity


# ============================================================================
# Sweeper (Preprocessing)
# ============================================================================

class SweepPointType(Enum):
    RIGHT = 0
    LEFT = 1


@dataclass
class SweepPoint:
    """Represents a point in the sweep line algorithm."""
    buffer_idx: int
    time_value: int
    point_type: SweepPointType
    window: Interval
    endpoint: bool = False

    def __lt__(self, other):
        if self.time_value != other.time_value:
            return self.time_value < other.time_value
        if self.point_type != other.point_type:
            return self.point_type.value < other.point_type.value
        return self.buffer_idx < other.buffer_idx


@dataclass
class SectionSpan:
    """Represents a span of sections for a buffer."""
    section_range: Interval
    window: Interval

    def __eq__(self, other):
        return self.section_range == other.section_range and self.window == other.window


@dataclass
class Overlap:
    """Represents an overlap between buffers."""
    buffer_idx: int
    effective_size: int

    def __lt__(self, other):
        if self.buffer_idx != other.buffer_idx:
            return self.buffer_idx < other.buffer_idx
        return self.effective_size < other.effective_size


@dataclass
class BufferData:
    """Preprocessed data for a buffer."""
    section_spans: List[SectionSpan] = field(default_factory=list)
    overlaps: List[Overlap] = field(default_factory=list)

    def __eq__(self, other):
        return self.section_spans == other.section_spans and self.overlaps == other.overlaps


@dataclass
class Partition:
    """Represents a partition of buffers."""
    buffer_idxs: List[int] = field(default_factory=list)
    section_range: Interval = field(default_factory=lambda: Interval(0, 0))

    def __eq__(self, other):
        return self.buffer_idxs == other.buffer_idxs and self.section_range == other.section_range


@dataclass
class SweepResult:
    """Result of the sweep preprocessing."""
    sections: List[Set[int]] = field(default_factory=list)
    partitions: List[Partition] = field(default_factory=list)
    buffer_data: List[BufferData] = field(default_factory=list)

    def calculate_cuts(self) -> List[int]:
        """Calculates the number of cuts between adjacent sections."""
        if len(self.sections) <= 1:
            return []
        cuts = [0] * (len(self.sections) - 1)
        for buffer_data in self.buffer_data:
            if not buffer_data.section_spans:
                continue
            section_spans = buffer_data.section_spans
            start = section_spans[0].section_range.lower
            end = section_spans[-1].section_range.upper
            for s_idx in range(start, end - 1):
                if 0 <= s_idx < len(cuts):
                    cuts[s_idx] += 1
        return cuts


def create_points(problem: Problem) -> List[SweepPoint]:
    """Creates sweep points from the problem."""
    all_points = []
    for buffer_idx, buffer in enumerate(problem.buffers):
        window = Interval(0, buffer.size)
        points = deque()
        left_times = set()
        right_times = set()

        # Insert points for windowed gaps
        for gap in buffer.gaps:
            if gap.window is None:
                continue
            points.append(SweepPoint(buffer_idx, gap.lifespan.lower,
                                   SweepPointType.LEFT, gap.window))
            points.append(SweepPoint(buffer_idx, gap.lifespan.upper,
                                   SweepPointType.RIGHT, gap.window))
            left_times.add(gap.lifespan.lower)
            right_times.add(gap.lifespan.upper)

        # Insert buffer start/end if needed
        if not points or points[0].time_value != buffer.lifespan.lower:
            points.appendleft(SweepPoint(buffer_idx, buffer.lifespan.lower,
                                      SweepPointType.LEFT, window))
        if not points or points[-1].time_value != buffer.lifespan.upper:
            points.append(SweepPoint(buffer_idx, buffer.lifespan.upper,
                                   SweepPointType.RIGHT, window))

        # Mark endpoints
        if points:
            points[0].endpoint = True
            points[-1].endpoint = True

        right_times.add(buffer.lifespan.lower)
        left_times.add(buffer.lifespan.upper)

        # Insert points for non-windowed gaps
        for gap in buffer.gaps:
            if gap.window is not None:
                continue
            if gap.lifespan.lower not in right_times:
                points.append(SweepPoint(buffer_idx, gap.lifespan.lower,
                                       SweepPointType.RIGHT, window))
                right_times.add(gap.lifespan.lower)
            if gap.lifespan.upper not in left_times:
                points.append(SweepPoint(buffer_idx, gap.lifespan.upper,
                                       SweepPointType.LEFT, window))
                left_times.add(gap.lifespan.upper)
            left_times.add(gap.lifespan.lower)
            right_times.add(gap.lifespan.upper)

        # Insert points for implicitly active sections
        for gap in buffer.gaps:
            if gap.lifespan.lower not in right_times:
                points.append(SweepPoint(buffer_idx, gap.lifespan.lower,
                                       SweepPointType.RIGHT, window))
            if gap.lifespan.upper not in left_times:
                points.append(SweepPoint(buffer_idx, gap.lifespan.upper,
                                       SweepPointType.LEFT, window))

        all_points.extend(points)

    all_points.sort()
    return all_points


def sweep(problem: Problem) -> SweepResult:
    """Performs sweep line preprocessing."""
    result = SweepResult()
    num_buffers = len(problem.buffers)
    points = create_points(problem)
    result.buffer_data = [BufferData() for _ in range(num_buffers)]

    actives = set()
    alive = set()
    last_section_time = -1
    last_section_idx = 0
    buffer_idx_to_section_start = [-1] * num_buffers

    for point in points:
        buffer_idx = point.buffer_idx
        buffer = problem.buffers[buffer_idx]

        if last_section_time == -1:
            last_section_time = point.time_value

        if point.point_type == SweepPointType.RIGHT:
            # Create new section if needed
            if last_section_time < point.time_value:
                last_section_time = point.time_value
                result.sections.append(actives.copy())

            # Remove from actives
            actives.discard(buffer_idx)
            if point.endpoint:
                alive.discard(buffer_idx)

            section_range = Interval(buffer_idx_to_section_start[buffer_idx],
                                   len(result.sections))
            section_span = SectionSpan(section_range, point.window)
            result.buffer_data[buffer_idx].section_spans.append(section_span)

            # Check if partition is complete
            if not alive:
                if result.partitions:
                    result.partitions[-1].section_range = Interval(
                        last_section_idx, len(result.sections))
                last_section_idx = len(result.sections)

        if point.point_type == SweepPointType.LEFT:
            # Start new partition if needed
            if not alive:
                result.partitions.append(Partition())

            # Record overlaps
            if point.endpoint:
                result.partitions[-1].buffer_idxs.append(buffer_idx)
                for alive_idx in alive:
                    alive_buffer = problem.buffers[alive_idx]
                    alive_effective_size = alive_buffer.effective_size(buffer)
                    if alive_effective_size is not None:
                        result.buffer_data[alive_idx].overlaps.append(
                            Overlap(buffer_idx, alive_effective_size))
                    effective_size = buffer.effective_size(alive_buffer)
                    if effective_size is not None:
                        result.buffer_data[buffer_idx].overlaps.append(
                            Overlap(alive_idx, effective_size))

            actives.add(buffer_idx)
            if point.endpoint:
                alive.add(buffer_idx)
            buffer_idx_to_section_start[buffer_idx] = len(result.sections)

    return result


# ============================================================================
# Solver
# ============================================================================

@dataclass
class SolverParams:
    """Parameters for the solver."""
    timeout: float = float('inf')
    canonical_only: bool = True
    section_inference: bool = True
    dynamic_ordering: bool = True
    check_dominance: bool = True
    unallocated_floor: bool = True
    static_preordering: bool = True
    dynamic_decomposition: bool = True
    monotonic_floor: bool = True
    hatless_pruning: bool = True
    preordering_heuristics: List[str] = field(default_factory=lambda: ["WAT", "TAW", "TWA"])


@dataclass
class SectionData:
    """Data for a section during search."""
    floor: int = 0
    total: int = 0


@dataclass
class PreorderData:
    """Data for preordering buffers."""
    area: int
    lower: int
    overlaps: int
    sections: int
    size: int
    total: int
    upper: int
    width: int
    buffer_idx: int


@dataclass
class OrderData:
    """Data for dynamic ordering."""
    offset: int
    preorder_idx: int


class PreorderingComparator:
    """Comparator for preordering buffers."""
    def __init__(self, heuristic: str):
        self.heuristic = heuristic

    def __call__(self, a: PreorderData, b: PreorderData) -> bool:
        for c in self.heuristic:
            if c == 'A' and a.area != b.area:
                return a.area > b.area
            if c == 'C' and a.sections != b.sections:
                return a.sections > b.sections
            if c == 'L' and a.lower != b.lower:
                return a.lower > b.lower
            if c == 'O' and a.overlaps != b.overlaps:
                return a.overlaps > b.overlaps
            if c == 'T' and a.total != b.total:
                return a.total > b.total
            if c == 'U' and a.upper != b.upper:
                return a.upper > b.upper
            if c == 'W' and a.width != b.width:
                return a.width > b.width
            if c == 'Z' and a.size != b.size:
                return a.size > b.size
        return a.buffer_idx < b.buffer_idx


class Solver:
    """Main solver for memory allocation."""
    def __init__(self, params: SolverParams = None):
        self.params = params or SolverParams()
        self.backtracks = 0
        self.cancelled = False

    def solve(self, problem: Problem) -> Solution:
        """Solves the memory allocation problem."""
        self.backtracks = 0
        self.cancelled = False
        start_time = time.time()
        sweep_result = sweep(problem)
        impl = SolverImpl(self.params, start_time, problem, sweep_result,
                         self.backtracks, self.cancelled)
        return impl.solve()


class SolverImpl:
    """Internal solver implementation."""
    NO_OFFSET = -1

    def __init__(self, params: SolverParams, start_time: float, problem: Problem,
                 sweep_result: SweepResult, backtracks_ref, cancelled_ref):
        self.params = params
        self.start_time = start_time
        self.problem = problem
        self.sweep_result = sweep_result
        self.backtracks = backtracks_ref
        self.cancelled = cancelled_ref
        self.assignment = Solution([])
        self.solution = Solution([])
        self.min_offsets = []
        self.section_data = []
        self.cuts = []
        self.nodes_remaining = sys.maxsize

    def solve(self) -> Solution:
        """Main solve method."""
        if not self.problem.buffers:
            return self.solution

        num_buffers = len(self.problem.buffers)
        self.assignment.offsets = [self.NO_OFFSET] * num_buffers
        self.solution.offsets = [self.NO_OFFSET] * num_buffers
        self.min_offsets = [0] * num_buffers
        self.section_data = [SectionData() for _ in self.sweep_result.sections]

        # Initialize section data
        for buffer_idx in range(num_buffers):
            buffer_data = self.sweep_result.buffer_data[buffer_idx]
            for section_span in buffer_data.section_spans:
                section_range = section_span.section_range
                window = section_span.window
                for s_idx in range(section_range.lower, section_range.upper):
                    self.section_data[s_idx].total += window.upper - window.lower
            if self.problem.buffers[buffer_idx].offset is not None:
                self.min_offsets[buffer_idx] = self.problem.buffers[buffer_idx].offset

        self.cuts = self.sweep_result.calculate_cuts()

        # Try multiple heuristics if specified
        if len(self.params.preordering_heuristics) > 1:
            return self.round_robin()

        preordering_comparator = PreorderingComparator(
            self.params.preordering_heuristics[-1])
        for partition in self.sweep_result.partitions:
            status = self.sub_solve(partition, preordering_comparator)
            if status != 0:  # 0 = OK
                raise RuntimeError("Error encountered during search")
        return self.solution

    def round_robin(self) -> Solution:
        """Tries multiple heuristics in round-robin fashion."""
        node_limit = len(self.problem.buffers)
        while True:
            node_limit *= 2
            status = 0
            for heuristic in self.params.preordering_heuristics:
                preordering_comparator = PreorderingComparator(heuristic)
                self.nodes_remaining = node_limit
                status = 0
                for partition in self.sweep_result.partitions:
                    status = self.sub_solve(partition, preordering_comparator)
                    if status == 1:  # Aborted
                        break
                    if status != 0:
                        raise RuntimeError("Error encountered during search")
                if status == 0:
                    break
            if status == 0:
                break
        return self.solution

    def sub_solve(self, partition: Partition,
                  preordering_comparator: PreorderingComparator) -> int:
        """Solves a partition."""
        preordering = []
        for buffer_idx in partition.buffer_idxs:
            buffer = self.problem.buffers[buffer_idx]
            buffer_data = self.sweep_result.buffer_data[buffer_idx]
            total = 0
            for section_span in buffer_data.section_spans:
                section_range = section_span.section_range
                for s_idx in range(section_range.lower, section_range.upper):
                    total = max(total, self.section_data[s_idx].total)
            sections = (buffer_data.section_spans[-1].section_range.upper -
                       buffer_data.section_spans[0].section_range.lower)
            preordering.append(PreorderData(
                area=buffer.area(),
                lower=buffer.lifespan.lower,
                overlaps=len(buffer_data.overlaps),
                sections=sections,
                size=buffer.size,
                total=total,
                upper=buffer.lifespan.upper,
                width=buffer.lifespan.upper - buffer.lifespan.lower,
                buffer_idx=buffer_idx))

        if self.params.static_preordering:
            # Sort using comparator
            for i in range(len(preordering)):
                for j in range(i + 1, len(preordering)):
                    if preordering_comparator(preordering[j], preordering[i]):
                        preordering[i], preordering[j] = preordering[j], preordering[i]

        ordering = [OrderData(offset=0, preorder_idx=i)
                   for i in range(len(preordering))]

        status = self.search_solutions(partition, preordering_comparator,
                                      preordering, ordering, 0, 0)
        return status

    def update_section_data(self, affected_sections: Set[int],
                           buffer_idx: int) -> List[Tuple[int, int]]:
        """Updates section data after placing a buffer."""
        section_changes = []
        offset = self.assignment.offsets[buffer_idx]
        buffer_data = self.sweep_result.buffer_data[buffer_idx]

        for section_span in buffer_data.section_spans:
            section_range = section_span.section_range
            window = section_span.window
            height = offset + window.upper
            for s_idx in range(section_range.lower, section_range.upper):
                section_changes.append((s_idx, self.section_data[s_idx].floor))
                self.section_data[s_idx].floor = height
                self.section_data[s_idx].total -= window.upper - window.lower

        # Update floor based on minimum offsets
        for s_idx in affected_sections:
            min_offset = sys.maxsize
            for other_idx in self.sweep_result.sections[s_idx]:
                if self.assignment.offsets[other_idx] == self.NO_OFFSET:
                    min_offset = min(min_offset, self.min_offsets[other_idx])
            if min_offset != sys.maxsize and self.section_data[s_idx].floor < min_offset:
                section_changes.append((s_idx, self.section_data[s_idx].floor))
                self.section_data[s_idx].floor = min_offset

        return section_changes

    def restore_section_data(self, section_changes: List[Tuple[int, int]],
                            buffer_idx: int):
        """Restores section data."""
        for s_idx, floor in reversed(section_changes):
            self.section_data[s_idx].floor = floor

        buffer_data = self.sweep_result.buffer_data[buffer_idx]
        for section_span in buffer_data.section_spans:
            section_range = section_span.section_range
            window = section_span.window
            for s_idx in range(section_range.lower, section_range.upper):
                self.section_data[s_idx].total += window.upper - window.lower

    def update_min_offsets(self, buffer_idx: int,
                          affected_sections: Set[int]) -> Tuple[Optional[List[Tuple[int, int]]], bool]:
        """Updates minimum offsets after placing a buffer.
        Returns (offset_changes, fixed_offset_failure)"""
        hatless = True
        offset_changes = []
        fixed_offset_failure = False
        offset = self.assignment.offsets[buffer_idx]
        buffer_data_list = self.sweep_result.buffer_data

        for overlap in buffer_data_list[buffer_idx].overlaps:
            other_idx = overlap.buffer_idx
            if self.assignment.offsets[other_idx] != self.NO_OFFSET:
                continue
            hatless = False
            height = offset + overlap.effective_size
            if self.min_offsets[other_idx] >= height:
                continue
            offset_changes.append((other_idx, self.min_offsets[other_idx]))
            self.min_offsets[other_idx] = height
            other_buffer = self.problem.buffers[other_idx]
            diff = self.min_offsets[other_idx] % other_buffer.alignment
            if diff > 0:
                self.min_offsets[other_idx] += other_buffer.alignment - diff
            if other_buffer.offset is not None:
                if self.min_offsets[other_idx] > other_buffer.offset:
                    fixed_offset_failure = True

            if not self.params.unallocated_floor:
                continue
            other_buffer_data = self.sweep_result.buffer_data[other_idx]
            for section_span in other_buffer_data.section_spans:
                section_range = section_span.section_range
                for s_idx in range(section_range.lower, section_range.upper):
                    affected_sections.add(s_idx)

        if hatless:
            return None, False
        return offset_changes, fixed_offset_failure

    def restore_min_offsets(self, offset_changes: List[Tuple[int, int]]):
        """Restores minimum offsets."""
        for buffer_idx, min_offset in reversed(offset_changes):
            self.min_offsets[buffer_idx] = min_offset

    def check(self, partition: Partition, offset: int) -> bool:
        """Checks if a partial solution is valid."""
        for s_idx in range(partition.section_range.lower,
                          partition.section_range.upper):
            floor = self.section_data[s_idx].floor
            total = self.section_data[s_idx].total
            if self.params.monotonic_floor:
                floor = max(offset, floor)
            if self.params.section_inference:
                floor += total
            if self.problem.capacity < floor:
                return False
        return True

    def compute_ordering(self, preordering: List[PreorderData],
                        orig_ordering: List[OrderData]) -> List[OrderData]:
        """Computes dynamic ordering of buffers."""
        ordering = []
        for order_data in orig_ordering:
            buffer_idx = preordering[order_data.preorder_idx].buffer_idx
            if self.assignment.offsets[buffer_idx] != self.NO_OFFSET:
                continue
            new_offset = self.min_offsets[buffer_idx]
            ordering.append(OrderData(offset=new_offset,
                                   preorder_idx=order_data.preorder_idx))
        if self.params.dynamic_ordering:
            ordering.sort(key=lambda x: (x.offset, x.preorder_idx))
        return ordering

    def calc_min_height(self, preordering: List[PreorderData],
                       ordering: List[OrderData]) -> int:
        """Calculates minimum height of unallocated buffers."""
        min_height = sys.maxsize
        for order_data in ordering:
            buffer_idx = preordering[order_data.preorder_idx].buffer_idx
            buffer = self.problem.buffers[buffer_idx]
            min_height = min(min_height, order_data.offset + buffer.size)
        return min_height

    def search_solutions(self, partition: Partition,
                        preordering_comparator: PreorderingComparator,
                        preordering: List[PreorderData],
                        orig_ordering: List[OrderData],
                        min_offset: int, min_preorder_idx: int) -> int:
        """Recursive depth-first search."""
        if self.nodes_remaining <= 0:
            return 1  # Aborted
        self.nodes_remaining -= 1

        if time.time() - self.start_time > self.params.timeout or self.cancelled:
            return 2  # Deadline exceeded

        ordering = self.compute_ordering(preordering, orig_ordering)
        if not ordering:
            # Store solution
            for buffer_idx in partition.buffer_idxs:
                self.solution.offsets[buffer_idx] = self.assignment.offsets[buffer_idx]
            return 0  # OK

        min_height = self.calc_min_height(preordering, ordering)

        for order_data in ordering:
            buffer_idx = preordering[order_data.preorder_idx].buffer_idx
            offset = order_data.offset

            if self.params.canonical_only:
                if offset < min_offset or (offset == min_offset and
                                         order_data.preorder_idx < min_preorder_idx):
                    continue

            if self.params.check_dominance:
                if offset >= min_height:
                    continue

            buffer = self.problem.buffers[buffer_idx]
            if buffer.offset is not None:
                if offset > buffer.offset:
                    continue

            self.assignment.offsets[buffer_idx] = offset
            affected_sections = set()
            offset_changes, fixed_offset_failure = self.update_min_offsets(buffer_idx, affected_sections)

            section_changes = self.update_section_data(affected_sections, buffer_idx)
            status = 3  # NotFound

            if not fixed_offset_failure and self.check(partition, offset):
                if self.params.dynamic_decomposition:
                    status = self.dynamically_decompose(partition,
                                                       preordering_comparator,
                                                       preordering, ordering,
                                                       offset, order_data.preorder_idx,
                                                       buffer_idx)
                else:
                    status = self.search_solutions(partition,
                                                  preordering_comparator,
                                                  preordering, ordering,
                                                  offset, order_data.preorder_idx)

            self.restore_section_data(section_changes, buffer_idx)
            if offset_changes is not None:
                self.restore_min_offsets(offset_changes)
            self.assignment.offsets[buffer_idx] = self.NO_OFFSET

            if status != 3:  # Not NotFound
                return status
            if offset_changes is None and self.params.hatless_pruning:
                break

        self.backtracks += 1
        return 3  # NotFound

    def dynamically_decompose(self, partition: Partition,
                            preordering_comparator: PreorderingComparator,
                            preordering: List[PreorderData],
                            orig_ordering: List[OrderData],
                            min_offset: int, min_preorder_idx: int,
                            buffer_idx: int) -> int:
        """Dynamically decomposes the problem."""
        self.solution.offsets[buffer_idx] = self.assignment.offsets[buffer_idx]
        buffer_data = self.sweep_result.buffer_data[buffer_idx]
        section_spans = buffer_data.section_spans

        cutpoints = [partition.section_range.lower]
        start = section_spans[0].section_range.lower
        end = section_spans[-1].section_range.upper

        for s_idx in range(start, end - 1):
            self.cuts[s_idx] -= 1
            if self.cuts[s_idx] == 0:
                cutpoints.append(s_idx + 1)

        status = 0
        if len(cutpoints) == 1:
            status = self.search_solutions(partition, preordering_comparator,
                                         preordering, orig_ordering,
                                         min_offset, min_preorder_idx)
        else:
            cutpoints.append(partition.section_range.upper)
            for c_idx in range(1, len(cutpoints)):
                section_range = Interval(cutpoints[c_idx - 1], cutpoints[c_idx])
                buffer_idxs = []
                for other_idx in partition.buffer_idxs:
                    if self.assignment.offsets[other_idx] != self.NO_OFFSET:
                        continue
                    other_data = self.sweep_result.buffer_data[other_idx]
                    other_range = Interval(
                        other_data.section_spans[0].section_range.lower,
                        other_data.section_spans[-1].section_range.upper)
                    if not (other_range.upper <= section_range.lower or
                           section_range.upper <= other_range.lower):
                        buffer_idxs.append(other_idx)
                if not buffer_idxs:
                    continue
                sub_partition = Partition(buffer_idxs=buffer_idxs,
                                        section_range=section_range)
                sub_status = self.sub_solve(sub_partition, preordering_comparator)
                if sub_status != 0:
                    status = sub_status
                    break

        # Restore cuts
        for s_idx in range(start, end - 1):
            self.cuts[s_idx] += 1

        return status


# ============================================================================
# Converter (CSV I/O)
# ============================================================================

def to_csv(problem: Problem, solution: Solution = None,
          old_format: bool = False) -> str:
    """Converts problem and solution to CSV format."""
    include_alignment = any(b.alignment != 1 for b in problem.buffers)
    include_hint = any(b.hint is not None for b in problem.buffers)
    include_gaps = any(b.gaps for b in problem.buffers)
    addend = -1 if old_format else 0

    header = ["id", "lower" if not old_format else "start",
             "upper" if not old_format else "end", "size"]
    if include_alignment:
        header.append("alignment")
    if include_hint:
        header.append("hint")
    if include_gaps:
        header.append("gaps")
    if solution:
        header.append("offset")

    rows = [header]
    for buffer_idx, buffer in enumerate(problem.buffers):
        gaps_str = []
        for gap in buffer.gaps:
            gap_str = f"{gap.lifespan.lower}-{gap.lifespan.upper + addend}"
            if gap.window:
                gap_str += f"@{gap.window.lower}:{gap.window.upper}"
            gaps_str.append(gap_str)

        row = [buffer.id, str(buffer.lifespan.lower),
              str(buffer.lifespan.upper + addend), str(buffer.size)]
        if include_alignment:
            row.append(str(buffer.alignment))
        if include_hint:
            row.append(str(buffer.hint if buffer.hint is not None else -1))
        if include_gaps:
            row.append(" ".join(gaps_str))
        if solution:
            row.append(str(solution.offsets[buffer_idx]))
        rows.append(row)

    return "\n".join(",".join(row) for row in rows)


def from_csv(csv_content: str) -> Problem:
    """Parses CSV content into a Problem."""
    lines = csv_content.strip().split('\n')
    if not lines:
        raise ValueError("Empty CSV")

    reader = csv.DictReader(lines)
    col_map = {col.lower(): col for col in reader.fieldnames}
    addend = 0

    # Handle column name normalization
    if 'begin' in col_map or 'start' in col_map:
        col_map['lower'] = col_map.get('begin') or col_map.get('start')
    if 'end' in col_map:
        col_map['upper'] = col_map['end']
        addend = 1
    if 'buffer' in col_map or 'buffer_id' in col_map:
        col_map['id'] = col_map.get('buffer') or col_map.get('buffer_id')

    required = ['id', 'lower', 'upper', 'size']
    if not all(r in col_map for r in required):
        raise ValueError("Missing required columns")

    problem = Problem(buffers=[], capacity=0)
    for row in reader:
        buffer_id = row[col_map['id']]
        lower = int(row[col_map['lower']])
        upper = int(row[col_map['upper']]) + addend
        size = int(row[col_map['size']])
        alignment = int(row.get(col_map.get('alignment', ''), '1') or '1')
        hint = None
        if 'hint' in col_map and row.get(col_map['hint']):
            hint_val = int(row[col_map['hint']])
            if hint_val >= 0:
                hint = hint_val

        gaps = []
        if 'gaps' in col_map and row.get(col_map['gaps']):
            gaps_str = row[col_map['gaps']]
            for gap_str in gaps_str.split():
                parts = gap_str.split('@')
                gap_pair = parts[0].split('-')
                if len(gap_pair) != 2:
                    raise ValueError(f"Invalid gap format: {gap_str}")
                gap_lower = int(gap_pair[0])
                gap_upper = int(gap_pair[1]) + addend
                window = None
                if len(parts) > 1:
                    window_pair = parts[1].split(':')
                    if len(window_pair) != 2:
                        raise ValueError(f"Invalid window format: {gap_str}")
                    window = Interval(int(window_pair[0]), int(window_pair[1]))
                gaps.append(Gap(Interval(gap_lower, gap_upper), window))

        offset = None
        if 'offset' in col_map and row.get(col_map['offset']):
            offset = int(row[col_map['offset']])

        problem.buffers.append(Buffer(
            id=buffer_id,
            lifespan=Interval(lower, upper),
            size=size,
            alignment=alignment,
            gaps=gaps,
            offset=offset,
            hint=hint))

    return problem


# ============================================================================
# Validator
# ============================================================================

class ValidationResult(Enum):
    GOOD = 0
    BAD_SOLUTION = 1
    BAD_FIXED = 2
    BAD_OFFSET = 3
    BAD_ALIGNMENT = 4
    BAD_OVERLAP = 5


def validate(problem: Problem, solution: Solution) -> ValidationResult:
    """Validates a solution."""
    if len(problem.buffers) != len(solution.offsets):
        return ValidationResult.BAD_SOLUTION

    # Check fixed buffers and offset ranges
    for buffer_idx, buffer in enumerate(problem.buffers):
        offset = solution.offsets[buffer_idx]
        if buffer.offset is not None and buffer.offset != offset:
            return ValidationResult.BAD_FIXED
        if offset < 0:
            return ValidationResult.BAD_OFFSET
        if offset + buffer.size > problem.capacity:
            return ValidationResult.BAD_OFFSET
        if offset % buffer.alignment != 0:
            return ValidationResult.BAD_ALIGNMENT

    # Check overlaps
    for i in range(len(problem.buffers)):
        buffer_i = problem.buffers[i]
        offset_i = solution.offsets[i]
        for j in range(i + 1, len(problem.buffers)):
            buffer_j = problem.buffers[j]
            offset_j = solution.offsets[j]
            buffer_i_size = buffer_i.effective_size(buffer_j)
            buffer_j_size = buffer_j.effective_size(buffer_i)
            if buffer_i_size is None or offset_i + buffer_i_size <= offset_j:
                continue
            if buffer_j_size is None or offset_j + buffer_j_size <= offset_i:
                continue
            return ValidationResult.BAD_OVERLAP

    return ValidationResult.GOOD


# ============================================================================
# Main Program
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MiniMalloc: A Lightweight Memory Allocator")
    parser.add_argument('--capacity', type=int, required=True,
                       help='Maximum memory capacity')
    parser.add_argument('--input', type=str, required=True,
                       help='Input CSV file path')
    parser.add_argument('--output', type=str, required=True,
                       help='Output CSV file path')
    parser.add_argument('--timeout', type=float, default=float('inf'),
                       help='Time limit in seconds')
    parser.add_argument('--validate', action='store_true',
                       help='Validate the solution')
    # Boolean flags with defaults (use --no-* to disable)
    parser.add_argument('--canonical-only', action='store_true', default=True,
                       help='Explore canonical solutions only (default: True)')
    parser.add_argument('--no-canonical-only', dest='canonical_only', action='store_false',
                       help='Disable canonical solutions only')
    parser.add_argument('--section-inference', action='store_true', default=True,
                       help='Perform advanced inference (default: True)')
    parser.add_argument('--no-section-inference', dest='section_inference', action='store_false',
                       help='Disable advanced inference')
    parser.add_argument('--dynamic-ordering', action='store_true', default=True,
                       help='Dynamically order buffers (default: True)')
    parser.add_argument('--no-dynamic-ordering', dest='dynamic_ordering', action='store_false',
                       help='Disable dynamic ordering')
    parser.add_argument('--check-dominance', action='store_true', default=True,
                       help='Check for dominated solutions (default: True)')
    parser.add_argument('--no-check-dominance', dest='check_dominance', action='store_false',
                       help='Disable dominance checking')
    parser.add_argument('--unallocated-floor', action='store_true', default=True,
                       help='Use min offsets for section floors (default: True)')
    parser.add_argument('--no-unallocated-floor', dest='unallocated_floor', action='store_false',
                       help='Disable unallocated floor')
    parser.add_argument('--static-preordering', action='store_true', default=True,
                       help='Statically preorder buffers (default: True)')
    parser.add_argument('--no-static-preordering', dest='static_preordering', action='store_false',
                       help='Disable static preordering')
    parser.add_argument('--dynamic-decomposition', action='store_true', default=True,
                       help='Dynamically decompose buffers (default: True)')
    parser.add_argument('--no-dynamic-decomposition', dest='dynamic_decomposition', action='store_false',
                       help='Disable dynamic decomposition')
    parser.add_argument('--monotonic-floor', action='store_true', default=True,
                       help='Require monotonic floor (default: True)')
    parser.add_argument('--no-monotonic-floor', dest='monotonic_floor', action='store_false',
                       help='Disable monotonic floor')
    parser.add_argument('--hatless-pruning', action='store_true', default=True,
                       help='Prune hatless solutions (default: True)')
    parser.add_argument('--no-hatless-pruning', dest='hatless_pruning', action='store_false',
                       help='Disable hatless pruning')
    parser.add_argument('--preordering-heuristics', type=str,
                       default='WAT,TAW,TWA',
                       help='Comma-separated list of heuristics')

    args = parser.parse_args()

    # Read input
    with open(args.input, 'r') as f:
        csv_content = f.read()

    problem = from_csv(csv_content)
    problem.capacity = args.capacity

    # Create solver
    params = SolverParams(
        timeout=args.timeout,
        canonical_only=args.canonical_only,
        section_inference=args.section_inference,
        dynamic_ordering=args.dynamic_ordering,
        check_dominance=args.check_dominance,
        unallocated_floor=args.unallocated_floor,
        static_preordering=args.static_preordering,
        dynamic_decomposition=args.dynamic_decomposition,
        monotonic_floor=args.monotonic_floor,
        hatless_pruning=args.hatless_pruning,
        preordering_heuristics=args.preordering_heuristics.split(',')
    )

    solver = Solver(params)
    start_time = time.time()
    solution = solver.solve()
    end_time = time.time()

    print(f"{end_time - start_time:.3f}", file=sys.stderr)

    if args.validate:
        validation_result = validate(problem, solution)
        status = "PASS" if validation_result == ValidationResult.GOOD else "FAIL"
        print(status, file=sys.stderr)

    # Write output
    output_csv = to_csv(problem, solution)
    with open(args.output, 'w') as f:
        f.write(output_csv)


if __name__ == '__main__':
    main()
