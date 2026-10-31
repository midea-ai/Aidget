# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Aidget host-side capacity tightening around the existing MiniMalloc port.

The upstream search algorithm is not modified. Keep a checked feasible incumbent,
try the aligned live-byte lower bound first, then bounded intermediate capacities.
A failed/timed-out probe is not a proof of infeasibility or global optimality.
"""

import copy
import sys
import time
from pathlib import Path

PORT = Path(__file__).resolve().parents[3] / "third_party/minimalloc"


def _api():
    if str(PORT) not in sys.path:
        sys.path.insert(0, str(PORT))
    from minimalloc import Solution, Solver, SolverParams

    return Solver, SolverParams, Solution


def checked_height(problem, solution):
    """Independently validate simple physical-buffer lifetimes and alignment."""
    buffers, offsets = problem.buffers, solution.offsets
    if len(offsets) != len(buffers):
        raise ValueError("Incomplete MiniMalloc assignment")
    for i, (buffer, offset) in enumerate(zip(buffers, offsets)):
        if buffer.gaps or buffer.offset is not None:
            raise ValueError(
                "Aidget capacity tightening requires plain unfixed lifetimes"
            )
        if offset < 0 or offset % buffer.alignment:
            raise ValueError("Invalid offset/alignment")
        for other, other_offset in zip(buffers[:i], offsets[:i]):
            if max(buffer.lifespan.lower, other.lifespan.lower) < min(
                buffer.lifespan.upper, other.lifespan.upper
            ):
                if max(offset, other_offset) < min(
                    offset + buffer.size, other_offset + other.size
                ):
                    raise ValueError("Overlapping live allocations")
    return max((o + b.size for b, o in zip(buffers, offsets)), default=0)


def optimize(problem, *, timeout=30.0, incumbent=None, max_probes=6):
    """Return a layout no larger than the validated initial feasible layout.

    ``timeout`` bounds the additional tightening phase (cooperative solver clock).
    The initial feasibility solve retains the legacy solver policy. No device code is added.
    Equal-size solutions never replace the incumbent, preserving existing offsets.
    """
    Solver, SolverParams, _ = _api()
    if timeout <= 0 or max_probes < 0:
        raise ValueError("Positive timeout and nonnegative probe count required")
    working = copy.deepcopy(problem)
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
    if incumbent is None:
        incumbent = Solver(SolverParams()).solve(working)
    best = copy.deepcopy(incumbent)
    initial = height = checked_height(working, best)
    if height > working.capacity:
        raise ValueError("Incumbent exceeds supplied capacity")
    lower = max(
        (
            sum(
                b.size
                for b in working.buffers
                if b.lifespan.lower <= t < b.lifespan.upper
            )
            for t in {b.lifespan.lower for b in working.buffers}
        ),
        default=0,
    )
    # All emitted sizes/offsets use a common deployment alignment. LCM also
    # handles mixed alignments without silently permitting unaligned addresses.
    import math

    alignment = (
        math.lcm(*(b.alignment for b in working.buffers)) if working.buffers else 1
    )
    start = time.monotonic()
    trials = []
    lo = lower
    for index in range(max_probes):
        if height <= lower:
            break
        remaining = timeout - (time.monotonic() - start)
        if remaining <= 0:
            break
        capacity = (
            lo
            if index == 0
            else ((lo + height - alignment) // (2 * alignment)) * alignment
        )
        if capacity < lo or capacity >= height:
            break
        working.capacity = capacity
        budget = remaining if max_probes - index == 1 else max(0.001, remaining / 3)
        trial = {"capacity_bytes": capacity, "timeout_seconds": budget}
        try:
            candidate = Solver(SolverParams(timeout=budget)).solve(working)
            size = checked_height(working, candidate)
            if size > capacity:
                raise ValueError("Candidate exceeds capacity")
            trial.update(status="feasible", bytes=size)
            if size < height:
                best, height = candidate, size
        except RuntimeError as error:
            # The legacy port collapses deadline/exhaustion statuses. Retain the
            # feasible incumbent; do not turn an unknown result into a proof.
            trial.update(status="unknown", error=str(error))
            lo = capacity + alignment
        trials.append(trial)
        if lo >= height:
            break
    assert height <= initial
    return best, {
        "policy": "validated-incumbent/lower-bound-first-v1",
        "initial_bytes": initial,
        "bytes": height,
        "lower_bound_bytes": lower,
        "at_lower_bound": height == lower,
        "probes": trials,
        "tightening_seconds": time.monotonic() - start,
        "optimality": "aligned-live-byte lower bound attained"
        if height == lower
        else "not established",
    }
