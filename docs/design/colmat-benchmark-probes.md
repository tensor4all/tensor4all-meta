# Benchmark probes for colmat: one knob, one probe

Status: proposal (2026-12). Scope: [colmat-rs](https://github.com/tensor4all/colmat-rs),
[colmat-next-rs](https://github.com/tensor4all/colmat-next-rs) and
[colmat-benchmark](https://github.com/tensor4all/colmat-benchmark).
Builds on colmat-next-rs
[`docs/design/kernel-selection.md`](https://github.com/tensor4all/colmat-next-rs/blob/main/docs/design/kernel-selection.md)
(§5 selection contract, §6 tables, §8 tuning harness, §11.11 driver constants) and does not
replace it. Run operations (hosts, pins, weekly runs) stay in
[`docs/benchmarks/README.md`](../benchmarks/README.md).

## 1. Problem

Most optimization work on colmat has been judged by whole-routine tables: LU, Cholesky, QR or eigh
against colmat-rs or a vendor LAPACK. That table answers "is the routine fast enough", but it
mixes every knob in one number. It is expensive (n = 16 … 4096, four series, ABBA), and when a
knob changes by 2 % the table cannot attribute it.

Two lessons point the other way:

- **Some findings need the whole routine.** The quadratic scratch-query walk of colmat-next-rs#83,
  the dirty upper vector state on team members (colmat-rs#238/#242), the LU leading-dimension
  aliasing (colmat-rs#234/#235) and the width-choice error (colmat-rs#280/#408) were all first
  seen at routine level.
- **None of them needed the whole routine after that.** Each could be reproduced by a narrower
  measurement: a call count, a trsm with ld 512 against 520, scalar code after a kernel call on a
  member thread, a forced-width sweep. The repeated LU tables of #83 after the cause was known
  added little that the n ≤ 64 breakdown table did not already show.

So the design is: **every tunable knob has a home probe that measures it with everything else
held fixed; routine-level measurement is for validation and discovery, not for the improvement
loop.**

## 2. The model behind the split

For a driver on one thread,

    T_driver(n) ≈ Σ_calls [ T_kernel(prim, shape, kernel, layout) + T_fixed(prim) ]
                  + T_driver_own(n) − T_overlap(n)

and on a team each primitive call adds `T_sync(width)` and a decomposition efficiency. Every term
has a probe class (§3). A routine measurement that disagrees with the sum of its probes by more than
the noise rule is a **residual**: it means a term is missing or a probe is wrong. That is the
discovery signal of §5, and the only reason to look at a routine table during development.

## 3. Probe classes

Each class names the knobs it owns, what is held fixed, how it is measured, and the history it
would have caught. The letters are the `class` field of the record (§4).

### M. Machine and process state

- **Knobs and effects:** frequency and boost, SMT siblings, E-cores, dirty upper vector state
  (`vzeroupper`, `XINUSE`), first-call costs (cache probe 20 to 38 ms on the first GEMM,
  colmat-rs#105), job-table construction, timer resolution (41.7 ns on macOS).
- **Measure:** scalar or SSE code timed after a primitive call, on the leader and on each team
  member; first call against steady state in a fresh process; per-process spread across processes
  (colmat-rs#50: some processes run all repetitions at 1T speed).
- **History:** colmat-rs#238/#242/#401, private-gemm-x86#31/#32, colmat-rs#50, #363.
- **Note:** the state check (`XINUSE` after every call) is also a contract probe (class C).

### K. Kernels

- **K1 register tile:** `MR × NR`, unroll, prefetch, ISA and datapath width. Fixed: one call of
  the microkernel at a given `kc`, at the four cache residencies of colmat-rs#278. Tool:
  `call_microkernel`; screen with `llvm-mca` first. History: colmat-rs#278 (E0), #253 E1 to E4
  (not yet run), #299, #319, private-gemm-x86#28.
- **K2 leaf kernels:** `potrf_leaf`, `lu_leaf`, `swap_rows`, small `trsm`, small reflector
  applies. Fixed: one call at leaf size (n ≤ leaf width or block), no driver around it. History:
  colmat-next-rs#89/#93/#95, colmat-rs#125 (SIMD LU leaf landed unmeasured).
- **K3 copy and packing:** layout copies, tiled triangular copy, B packing, staging. History:
  colmat-rs#129, #155, t4a-faer#355.

### S. Kernel selection

- **S1 route (counting, no timing):** which kernel each tile ran, read from `trace-plans`. Checks
  that a rule is reachable and that tiles of one call agree (colmat-next-rs#45: f64 tiles routed to
  another kernel in 1405 of 3753 cases). History: colmat-rs#274.
- **S2 forced A/B:** the same primitive call with the kernel forced (`COLMAT_FORCE_KERNEL`, §5.6)
  across the size buckets of the kernel-selection.md §6 key. Output: the table rows of that §6. History: colmat-next-rs#44
  (x86-v4 pairs: 384 wins, 321 regressions, 495 flat), nano threshold 16^3, SME gate, colmat-rs#314,
  #371.

### B. Cache blocking and layout

- **B1 blocking:** `MC/KC/NC`, `kc` pin, packing on or off, staging. Fixed: one primitive, one
  thread, one kernel. Candidates are forced at run time (below), in colmat-rs and colmat-next-rs.
  History: colmat-next-rs#50 (kc depended on tile shape), colmat-rs#208. On x86 the packing is a
  shape rule, not an option: t4a-private-gemm-x86 `lib.rs` packs B only when `tall`
  (`pack_rhs = tall`) and A when `n > 3·nr·n_threads`, `n > 6·nr` and tall, or A is not unit
  stride. colmat-rs#253 E1 (always pack B, at n = 1024 against 1023/1025) is the planned B1 probe of
  that rule. Like the kernel choice (S2) and the driver constants (D), the packing rule and the
  blocking parameters get a run-time override (pack A and pack B: auto, always, never; `MC/KC/NC`),
  so a B1 probe is a forced value in one binary, not a candidate build. The default rule is
  unchanged when no override is set.
- **B2 stride sensitivity:** the same call at padded strides and at power-of-two strides
  (multiples of 1 KiB, ld 512 against 520). Layout is an axis of every K, S and B probe, but this
  probe exists to find aliasing on purpose. History: colmat-rs#234/#235 (trsm b = 16, 2.6x slower),
  #263 (512^3 split in f order), colmat-next-rs#72 (`staged_stride`).

### F. Fixed cost per call

- **F1 call counts (counting, no timing):** for a driver at size n, the number of plan builds,
  scratch queries, validations, team dispatches and primitive calls. Deterministic, so it runs in
  CI and catches a quadratic walk at n = 1024 in microseconds. The #83 finding is
  `queries(n) ∝ n²` and would have been an F1 failure.
- **F2 per-call cost:** time of one primitive entry split into plan, scratch query, validation and
  glue, at tiny shapes and at nested depth d. Fixed: the kernel (tiny or no-op work). Then
  `T_fixed(n) = Σ calls(n) × per-call cost` is a prediction, not a measurement.
- **F3 scratch bounds:** bound computation time, bound against high-water mark (colmat-next-rs#96:
  1.8 to 3.1x), absolute size per host (#72: 16 GiB on x86, invisible on aarch64).
- **History:** colmat-next-rs#83/#96/#97/#98, colmat-rs#324 (per-node `dispatch_costs()` copy),
  #375, #160 (allocation counts).

### T. Team and parallel execution

- **T1 sync overhead:** empty or tiny team job; dispatch floor, barrier, wakeup, per width and
  placement. History: colmat-rs#324, the 20 µs dispatch floor of kernel-selection.md §3.
- **T1c sync under contention:** the same jobs on a held team while the team's CPUs are shared:
  a synthetic load on the same CPUs, and more runnable threads than CPUs. Reports the empty fork
  and the wait strategy's behaviour (spin, yield, sleep stages). History: threadteam-rs#102
  (retained 8-member team, empty fork about 9 ms on shared CPUs on Zen 5), threadteam-rs#114
  (staged waits and the oversubscription throttle), the probe that decides whether such a case is
  documented as a limit or fixed.
- **T2 decomposition:** at a fixed width, tile grid against job grid, depth split, tile ceiling
  (`TILED_CEILING` 8 ms). History: colmat-rs#262/#263 (64^3 at 4T: 0.47x of before).
- **T3 width choice:** the width the cost model picks against the measured best width from a
  forced-width sweep; also checks `PAYS = 3` and the `Rates`. History: colmat-rs#41, #280, #408
  (width 96 up to 2.2x slower than 8 or 16), #364.
- **T4 placement:** L3 domain, NUMA node, member scratch, first touch. History: colmat-next-rs#79,
  per-L3-domain team GEMM against t4a-gemm's Rayon path (#83 item 3).
- **T4p placement policy:** the same team, same width and same work under `Close` and `Spread`
  (and the default `[Auto, Close]` of threadteam-rs#88), swept over width and working set. The
  output is the boundary of a width-aware default, a selection rule like a kernel choice, checked
  on every multi-socket host. History: threadteam-rs#84, #101 (`Spread` puts a 2 to 8 member team
  on separate NUMA nodes; 1.1 to 1.7x against one node on a 4-node Xeon).

### D. Driver constants

- **Knobs:** the §11.11 list: LU leaf width, LLT leaf and block, QR panel width, recursion
  thresholds, `BLOCK_FLOOR`, SVD and EVD switch points, tile-copy gates.
- **Measure:** one constant swept with every other constant and the backend fixed, one thread
  first, set at run time (no rebuild). Keyed by host class, since these are microarchitecture
  dependent (colmat-rs#257: block 64 tuned on Zen 5 is 19 % slower than 32 on Skylake).
- **History:** colmat-next-rs#99, colmat-rs#192, #196, #198, #199, t4a-faer#276, #407.

### O. Overlap and stage timing

- **Knobs:** look-ahead width and gate, panel team split.
- **Measure:** stage timers inside the driver: panel time, trailing update time, swap time, idle
  time of the update team. The derived number is overlap efficiency. This class needs the driver,
  but it reads stages, not the total.
- **History:** colmat-rs#239 (open), #244, #330, #331, t4a-faer#165.

### C. Contract probes (correctness, no timing)

Bitwise repeatability at one width, the cross-width error bound (colmat-next-rs#53), kernel per
tile from the trace, `XINUSE` after every call, allocation counts, scratch high-water within the
bound. A timing probe on a candidate that fails a contract probe is discarded and reported
(kernel-selection.md §8.2 step 3).

### V. Validation and discovery

Whole routines against colmat-rs and vendor LAPACK: the public suites of colmat-benchmark and
`driver-bench`. Each cell also reports the prediction from the probes of §2, and the residual. V
is run at milestones (§5), not on every change.

## 4. Record

One JSONL record per sample, extending `colmat-tune/1` of colmat-benchmark#152:

- `class` (M, K1 … V), `probe` (name), `knob` and `knob_value`, `held_fixed` (the knobs pinned,
  with values);
- `primitive` or `driver`, `dtype`, `m/n/k`, strides and `layout_class`, `width`, placement
  (CPUs, L3 domain, node);
- host class (kernel-selection.md §6 key), ISA that ran, kernel that ran (from the trace), revisions, toolchain,
  binary sha256;
- timing: median, IQR, min, repetition medians, sample count, order (ABBA);
- counters: calls, plan builds, scratch queries, validations, dispatches, allocations, scratch
  bytes and high-water.

Counting probes (S1, F1, C) carry counters and no timing; they need no quiet host. All records go
through the same runner and declared YAML grid of §8.2, so a class is a grid, not a new tool. The
runner reuses campaign-toolkit's hostinfo, frequency, profiles and pins.

## 5. Rules of use

1. **The improvement loop runs at the knob's home probe.** A PR that changes a knob shows the
   delta of its probe, paired, before and after. It does not need a routine table.
2. **Routine tables are run at milestones:** a gate decision, the end of a series of PRs, a pin
   move, the weekly run. Each such table shows the residual against the probe prediction.
3. **A residual becomes a probe.** When V misses its prediction, profile, find the term, and add the
   probe that isolates it. That probe stays. The examples are F1 from #83, B2 from colmat-rs#234,
   M (member state) from colmat-rs#238.
4. **Count before timing.** If a knob has a deterministic proxy (calls, queries, route,
   allocations), gate it in CI. Timing probes then only need to cover the cost per unit.
5. **Narrow first.** Start each class with GEMM and one representative shape, then widen to the
   grid when the knob proves to matter.
6. **Host class is part of every result.** A constant tuned on one host is checked on a second
   microarchitecture before use there (kernel-selection.md §6 holdout). No numbers from target-cpu builds.

## 6. One run on a collaborator's host

The probes are also how data from other machines arrives. A collaborator runs one command on a
host we do not have and sends back one file; that file holds everything needed to derive the
tables of that host class. The run needs no rebuild between candidates, which is why the run-time
overrides of S2, B1 and D are part of this design.

    cargo run --release -p colmat-probe -- collect --sets core,tables

- **Linux only.** `collect` and the automatic optimization it feeds (generated tables per host
  class) are for Linux hosts only. Topology, pinning, memory placement and cycle counters all come
  from Linux interfaces, and the hosts that need tables (HPC nodes, workstations, multi-socket
  servers) run Linux. macOS on Apple silicon is a special case (SME, P and E cores, no pinning, no
  user-level cycle counters): it keeps hand-set rules and the default of each provider, checked by
  individual probes when a change touches it, and gets no generated rows.
- **Topology.** The run takes threadteam-rs's `Topology` (numa-workspace-v1.md §3.1, threadteam-rs#88):
  sysfs read once, restricted to the CPUs the process may use (so a Slurm or cgroup allocation is
  respected), giving for each CPU its NUMA node, its domain (one L3 sharing set intersected with one
  node), its socket and its core. Socket, NUMA node and L3 domain are recorded as separate levels,
  since they often differ (NPS4: four nodes per socket; Zen: several L3 domains per node). Cache
  sizes and ISA come from `HostInfo`. A `--topology` override exists for a detection that is wrong.
- **Adaptive grid.** The grid is built for that host from the topology and `HostInfo`. It measures
  coarsely, then refines only near the points where the winner changes, so crossovers are found on
  the spot without being declared in advance (kernel-selection.md §8.1 "done when").
- **Measurement sets, not time budgets.** A run is defined by what it measures, never by how long
  it may take: run time depends on the host, its topology, its noise and on how many cells the
  adaptive refinement adds, so a promised duration cannot be kept. The collaborator picks sets;
  each set is complete on its own and is the unit of resume and of import.

  | Set | Probes | What the data gives |
  |---|---|---|
  | `core` | counting probes, F2, K1, T1 (within one L3 domain), M | the character of the host: peak, fixed cost per call, sync cost, machine state |
  | `tables` | B1, B2, S2, T2, T3, primitive curves | the host class table rows |
  | `drivers` | V on a few sizes, D one constant at a time | whether drivers meet the prediction, driver constants on that host |
  | `placement` | T1 across L3 domains, nodes and sockets, T4, T4p | team and memory costs per placement level (multi-socket hosts), the width-aware placement default |
  | `contention` | T1c | team cost when its CPUs are shared or oversubscribed |
  | `repeat` | a second pass over representative cells of the chosen sets | repeatability of this run |

  `collect --plan` prints, per set, the number of cells and an estimate of the time from a short
  calibration on the host; the estimate is a guide and is updated as the run goes. A run that is
  stopped keeps every finished set and resumes the unfinished one. `placement` is skipped on a host
  with one L3 domain.
- **Drivers.** LU, Cholesky, QR, eigh and SVD are run, but for validation and for the driver
  constants, not to derive tables. The `drivers` set runs each driver at a few sizes (about 64, 256, 1024,
  4096) on one thread and on one socket, against the probe prediction, and sweeps one
  driver constant at a time (LLT block, LU leaf, QR panel) at two or three sizes and checks the
  predicted optimum. A driver is run only if the build has it (today colmat-next-rs has LLT and LU);
  colmat-rs's drivers run beside them for comparison. Vendor LAPACK is measured only if it is
  installed.
- **Multi-socket.** T1 separates three costs: creating a team (once per process or engine),
  dispatch and wakeup on a held team (every call) and barriers. Each is measured within one L3
  domain, across L3 domains, across NUMA nodes and across sockets, as far as the topology has those
  levels. T4 measures local and remote bandwidth per node, first touch, and GEMM's packed B per L3
  domain against one shared copy (colmat-next-rs#79). Pinning uses `sched_setaffinity` and placement
  uses first touch or `mbind`; neither needs root or `numactl`. On a single-socket host these grids
  are short.
- **No root, no build flags.** Boost and the governor cannot be assumed off. The run samples the
  frequency, records cycle counters next to time, orders arms ABBA, checks for idle before and
  during the run and pauses under load. The binary is a baseline build with run-time dispatch,
  as for distribution.
- **Self-check.** The idle check and the pause under load do not apply to the synthetic load of
  the `contention` set, which runs last. Representative cells are measured at the start and at the end; cells that move
  beyond their spread are flagged, so the data says how far it can be trusted. A topology whose
  measured T1 steps do not match the detected levels (as in some virtual machines) is flagged too.
- **Privacy.** The bundle records CPU model, caches, topology, kernel version and toolchain. It
  records no host name, user name or path. `collect --show` prints the bundle before it is sent.
- **After the run.** The bundle (`probe-<hostclass>-<date>.tar.zst`, attached to an issue or sent
  as a pull request) is validated as `colmat-probe/1`, the host class rows are generated by the
  kernel-selection.md §6 rule and proposed as a pull request, and the holdout check against known
  host classes runs. A host whose routines miss the prediction is a source of new terms (§5 rule 3).

## 7. What exists and what is missing

| Class | Exists | Missing |
|---|---|---|
| M | frequency sampler (draft colmat-benchmark#262), idle checks in `pinned.sh` | member state probe; first-call probe as a standing grid |
| K1 | colmat-rs#278 probe (x86 f64, local TSV) | port to the runner and schema; E1 to E4 of colmat-rs#253; aarch64 |
| K2, K3 | ad hoc ns comparisons in PRs | standing leaf and copy grids |
| S | `trace-plans`; colmat-rs#274 route probe | `COLMAT_FORCE_KERNEL` (§5.6); generated tables |
| B | tune runner (forced widths only, #152) | run-time override of packing and blocking (in t4a-private-gemm-x86, t4a-gemm, then colmat-rs and colmat-next-rs); stride grid |
| F | sampling profile breakdown of #83 | counters feature; per-call grid; CI call-count gate |
| T | forced-width GEMM sweep (#152) | sync probe; decomposition and width-choice grids; placement |
| D | none (constants are compile-time) | run-time override of §11.11 constants; sweep grid |
| O | stage timers in colmat-rs worklogs | stage timers as a `trace` feature in colmat-lapack |
| C | parity tests, bitwise tests | allocation and high-water counters in the conformance suite |
| V | public suites, `driver-bench` | probe prediction and residual column |
| collect (§6) | none | one-command run, adaptive grid, measurement sets with a plan estimate, self-check, bundle and import |

## 8. First steps

1. **F counters in colmat-next-rs:** a `probe-counters` feature that counts plan builds, scratch
   queries, validations and dispatches per entry; an F1 CI test over LLT and LU at a few n; an F2
   grid for `matmul_with_scratch`, `trsm`, `gemmt`, `swap_rows`, `lu_leaf`. This replaces the
   repeated #83 tables.
2. **Rewrite the #83 gate:** fixed cost per call within a stated margin of colmat-rs per primitive
   (F2), call counts linear in panels (F1), then one V table for the ±5 % check.
3. **T1 and T2:** sync probe and the colmat-rs#262 small-GEMM cells on the runner.
4. **S2:** implement `COLMAT_FORCE_KERNEL` and the `tuning` feature.
5. **K1:** move the colmat-rs#278 microkernel probe into colmat-benchmark with this schema.
6. **B and D:** run-time override of the packing rule and blocking parameters (starting with
   `pack_rhs` for colmat-rs#253 E1) and of the §11.11 constants (starting with the LLT block, #99).
7. **O:** stage timers for LU look-ahead.
8. **collect:** the one-command run of §6 on top of the runner and the overrides, tried first on a
   host of our own, then sent to collaborators.

## 9. Open questions

- Where the run-time overrides of B, D and S live (environment, a `tuning` struct, or both), and how
  they are kept out of release builds.
- Whether counting probes go into colmat-next-rs CI or into colmat-benchmark CI.
- Whether F2 needs a no-op backend (a `Backend<T>` whose kernels return at once) to isolate glue
  exactly, instead of tiny shapes.
- How the probe prediction of §2 is computed for team runs, where sync and decomposition interact.
