# MiniMalloc algorithm and implementation provenance

Aidget's static allocator is based on **Google's MiniMalloc**, by Michael D. Moffitt:

- Original repository: https://github.com/google/minimalloc
- Paper: *MiniMalloc: A Lightweight Memory Allocator for Hardware-Accelerated Machine Learning*, ASPLOS 2023, https://doi.org/10.1145/3623278.3624752.
- Upstream code license: Apache-2.0; the upstream license is retained as `LICENSE.upstream`.

`minimalloc.py` is the repository's pre-existing **local Python port**, not the official C++ implementation or the official Python bindings. It has not been established to be equivalent for every problem/solver option. Do not attribute local additions to the upstream authors.

The official C++ solver is optional and is not bundled. To use `--alloc-method minimalloc`, build the trusted upstream source separately and place its executable at `build/minimalloc-official/minimalloc` relative to the repository root. This executable path is fixed; `AIDGET_MINIMALLOC_EXECUTABLE` is no longer read. The converter invokes the solver without a shell and requests `--minimize_capacity`; the default `minimalloc_py` route uses the included Python port without an external executable.

Aidget adds a **host-side integration policy**, in `tools/converter/utils/minimalloc_planner.py`: retain a validated feasible incumbent, try the live-byte lower bound, probe tighter capacities under a budget, and retain the incumbent on inconclusive probes. Equal-size candidates do not replace existing offsets. Joint tensor/workspace lifetimes and application memory placement are also Aidget integration choices. These changes do not modify Google's search/pruning implementation and do not add device code, runtime allocations, parameter bytes or workspace. Capacity minimization itself is already provided upstream and is not claimed as a new Aidget algorithm.
