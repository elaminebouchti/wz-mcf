# A combinatorial interior point method for minimum-cost flow

Source code accompanying the bachelor thesis *Computational Study of
Combinatorial and Interior Point Algorithms for Flow Problems* (El Amine
Bouchti, Research Institute for Discrete Mathematics, University of Bonn,
2026).

Three solvers, implemented from scratch on top of LEMON:

| Solver | Class | Method |
|---|---|---|
| **W-Z** | `WallacherZimmermann` | the potential-reduction interior point method of Wallacher and Zimmermann (1992): Gonzaga's algorithm with the projection replaced by a minimum-ratio cycle search |
| **MRC-fast** | `MinRatCycleCancelingFast` | Wallacher's minimum-ratio cycle canceling with an approximate spanning-tree oracle |
| **MRC** | `MinRatCycleCanceling` | the same method with exact parametric search -- the slow reference |

The reference solvers they are compared against in the thesis (network
simplex, cost scaling, cancel-and-tighten) are LEMON's own; the
path-following reference is Tulip.jl. Neither is part of this repository.

## 1. Contents

| File | What it is |
|---|---|
| `wallacher_zimmermann.hpp` | W-Z interior point method (1 554 lines, header-only) |
| `mrc_fast.hpp` | min-ratio cycle canceling, spanning-tree oracle |
| `mrc.hpp` | min-ratio cycle canceling, exact parametric search |
| `bfcf_negative_cycle.hpp` | Bellman-Ford-Moore negative-cycle detector with the walk-to-root cycle test; used by all three solvers |
| `benchmark.cpp` | the harness: runs any subset of `ns,wz,mrcfast,mrc`, verifies every result against LEMON, writes one CSV row per solver and instance |
| `gen_families.py` | generates the seven-family benchmark set (pynetgen) |
| `generate_instances.py` | generates the NETGEN-8 series of Kiraly and Kovacs |
| `run_clean.sh` | sequential benchmark sweep with the monotone timeout rule |

## 2. Requirements

The versions the measurements were taken with:

- **g++ 15.1.0** (MSYS2 on Windows 11), C++17
- **LEMON 1.3.1** -- headers only, not vendored here. Download from
  <https://lemon.cs.elte.hu/>, unpack, and point `-I` at its `include`
  directory (assumed below to be `../lemon/include`)
- **Python 3.13** with `pynetgen` (`pip install pynetgen`) for the generators

## 3. Build

```bash
g++ -O2 -std=c++17 -static -w -I . -I ../lemon/include benchmark.cpp -o benchmark.exe
```

**`-static` is required, not optional.** Without it the binary dies inside the
DIMACS reader with a heap-corruption error -- the same MSYS2 toolchain defect
that affects `lemon/howard_mmc.h`, `lemon/preflow.h` and
`lemon/cycle_canceling.h`. Static linking evades it.

## 4. Check the build

```bash
./benchmark.exe out.csv <path>/netgen_256.min --solvers ns,wz,mrcfast,mrc
```

On `netgen_256` (n = 256, m = 2 048) this must print exactly:

```
  ns: OPTIMAL  cost=853453 (OK)  ...
  wz: OPTIMAL  cost=853453 (OK)  steps=9969  ...
  mrcfast: OPTIMAL  cost=853453 (OK)  steps=1063  ...
  mrc: OPTIMAL  cost=853453 (OK)  steps=311  ...
```

All four optima must agree, and **W-Z must report 9 969 cycle steps in 3 805
outer iterations**. The counters are deterministic; the times are not. If a
step count differs, the build or the instance is not the one the thesis used.

## 5. Naming convention

Two tiers, on purpose:

- `snake_case` -- problem data, parameters, and the setup / phase-plumbing
  functions (`b_shift_`, `m_free_`, `k_batch_`, `seed_interior_`,
  `build_residual_`, `run_shifted_`, `dual_bound_`)
- `camelCase` -- the residual-graph and spanning-tree state, the inner
  optimisation loop and its locals (`rfwdArc_`, `tParentArc_`, `iterate_`,
  `probe_`, `minRatioCycle_`, `treeBatchMoves_`)

Notation follows the thesis: **n = number of nodes, m = number of arcs**,
`q >= 4m`, `O(mL)` iterations, `O(n m^2 L)` total.

## 6. Using the solver

```cpp
#include "wallacher_zimmermann.hpp"

WallacherZimmermann wz(graph, lower, capacity, cost, supply);
wz.tolerance(1.0).max_iterations(500000);

if (wz.solve() == WallacherZimmermann::Status::OPTIMAL)
    std::cout << wz.get_flow_cost() << '\n';
```

`solve()` runs the paper's two phases. They can also be driven separately,
which is how the phase split is measured:

```cpp
if (!wz.find_initial_interior_flow()) { /* infeasible */ }
long long phase1_steps = wz.cycle_steps;
wz.run();
long long total_steps  = wz.cycle_steps;
```

`solve_single_phase()` is an alternative that adds one artificial node with
big-M arcs and optimises feasibility and cost together (`M = n * cmax`; the
textbook `M > sum_e c_e u_e` does **not** work here -- see the comment at that
function).

Public counters: `iteration` (passes of the main loop) and `cycle_steps`
(individual cycle steps -- the unit the `O(mL)` bound counts). Tuning:
`tolerance`, `phase1Tolerance`, `max_iterations`, `verbose`, `tree_routing`.

`tree_routing(true)` enables the BFS pre-routing of seed imbalances
(`tree_reduce_`). It is **off by default and was off for every measurement in
the thesis**, so the reported phase-1 cost does not include its effect.

## 7. CSV schema

```
instance,n,m,L,solver,status,cost,ref,ok,
outer_iters,cycle_steps,probes,ms,
p1_iters,p1_cycle_steps,p1_ms,p2_iters,p2_cycle_steps,p2_ms
```

- `outer_iters` -- passes of the main loop
- `cycle_steps` -- individual cycle steps. **This is the unit of the `O(mL)`
  bound** and the one to use against theory. One W-Z outer iteration applies
  up to 16 tree-arc-disjoint cycles; for `mrc` the two counters coincide.
- `probes` -- Bellman-Ford probes (`mrcfast` only)
- `p1_*`, `p2_*` -- phase 1 / phase 2 split (`wz` only)
- `L` -- input bit length,
  `sum_arcs ceil(log2(|c|+1)) + ceil(log2(u+1)) + ceil(log2(l+1))
   + sum_nodes ceil(log2(|b|+1))`
- `ok` is `OK` only if the status is optimal **and** the rounded objective
  equals the LEMON NetworkSimplex optimum exactly. Every run is verified this
  way; no separate reference tool is needed.

Empty cells mean the field does not apply to that solver. W-Z never saturates
an arc -- every step is capped strictly below the bottleneck
(`k_interior = 0.99999`) -- so its counter measures cycle *steps*, not
cancellations.

## 8. Generating instances and running the benchmark

```bash
python gen_families.py                 # -> instances_all/, 7 families x 3 sizes x 3 seeds
python generate_instances.py --sizes 1024 4096 5793 8192 16384
```

Seeds are 13502460, 271828 and 42. `gen_families.py` fixes TRANSPORT at
`sources = n/16` and `m = 32n`, because pynetgen requires
`density >= 512 * sources`.

```bash
./run_clean.sh                    # CAP=1200 s per run, KNOWN_MAX=65536 for W-Z
```

It sweeps MRC-fast, then W-Z, writing `results/clean_mrcf.csv` and
`results/clean_wz.csv`, and applies a monotone timeout rule per family: a run
exceeding `CAP` closes that family, so no larger instance of it is attempted.
`GRID_DIR=<dir>` points it at grid instances if you have them.

**Nothing else may run on the machine while it does.** Concurrent activity
inflated timings by up to 3.7x in earlier runs, which is why every number in
the thesis comes from a single sequential pass.

Rough W-Z wall time on the reference machine (Intel Core Ultra 7 155H, one
core), for planning:

| n | m | W-Z | MRC-fast |
|---|---|---|---|
| 1 024 | 8 192 | ~11 s | ~0.2 s |
| 4 096 | 32 768 | ~2.5 min | ~3 s |
| 8 192 | 65 536 | ~18 min | ~25 s |
| 16 384 | 131 072 | ~78 min | ~85 s |

## 9. Known limitations

- **MRC (exact)** is only useful up to m = 8 192; beyond that the parametric
  search is too slow. It is not in the default solver set.
- **W-Z** was capped at 1 200 s per run in the benchmark set; its reach was
  measured separately, up to m = 131 072 in 4 709 s.
- Phase 1 leaves a conservation slack of at most its tolerance. While that
  slack is material a small duality gap does **not** certify optimality, so
  acceptance requires the crossover to produce a vertex whose residual network
  is verified free of negative cycles.
- Timings taken on battery or under load are not comparable: the processor
  power policy changes the clock.

## 10. Attribution

The solvers, the harness and the generators are the author's own work. LEMON
(Boost Software License) is third-party and is not redistributed here. The
method implemented in `wallacher_zimmermann.hpp` is due to Wallacher and
Zimmermann, *A combinatorial interior point method for network flow problems*,
Mathematical Programming 56 (1992) 321-335; the spanning-tree direction
oracle follows an idea of Chen, Kyng, Liu, Peng, Probst Gutenberg and
Sachdeva, FOCS 2022.
