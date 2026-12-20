# CPU hardware profiles for tensor4all cost models

Survey and design proposal, 2026-12-20. Scope: CPU measurements for development-time calibration.
The Linux collection plan is [colmat benchmark probes, §6](./colmat-benchmark-probes.md#6-one-run-on-a-collaborators-host).
[Colmat-benchmark #274](https://github.com/tensor4all/colmat-benchmark/issues/274) tracks the first
collaborator run and [#319](https://github.com/tensor4all/colmat-benchmark/issues/319) tracks adoption.

**Recommendation.** Start with Kerncraft's machine files as a reference for representing hardware
and scaling curves. Keep the evidence used to choose Rust defaults tied to measured tensor4all
implementations. Ship reviewed defaults with the library. Users need no downloaded database,
installation benchmark or startup calibration.

**When to stop.** Keep the current defaults wherever they meet workload goals. Start with
existing probes and investigate only reproducible gaps that matter to users. Add a parameter
or a measurement step only when it changes a decision. The Cholesky pilot can proceed with
the existing benchmark repository and a small set of cases.

## What existing data can answer

| Source | Useful evidence | Limit for this project |
| --- | --- | --- |
| [Kerncraft machine files](https://github.com/RRZE-HPC/kerncraft/tree/66433e629256bb3d0550a630de77ff23e2257006/examples/machine-files) | Cache hierarchy, clock, sharing domains and bandwidth curves. The closest match for the data model. | Coverage depends on the machine file. A stated clock does not establish the effective clock during every sample. |
| [LIKWID empirical Roofline tutorial](https://github.com/RRZE-HPC/likwid/wiki/Tutorial%3A-Empirical-Roofline-Model) | Methods and tools for measuring compute and bandwidth ceilings. | Measurements still need a defined workload and placement. |
| [STREAM results and raw data](https://www.cs.virginia.edu/stream/) | Sustained bandwidth for streaming kernels. Compare the same kernel and byte-count convention. | A peak Triad result cannot predict a strided transpose or bandwidth at each width. |
| [stream-scaling](https://github.com/gregs1104/stream-scaling) | A tool for repeating STREAM at different core counts. | Check the actual CPU sets and memory placement before interpreting a curve. |
| [uops.info](https://www.uops.info/) | Machine-readable x86 instruction latency, throughput and port usage. Useful for hypotheses about register tiles. | Instruction data alone cannot predict a packed GEMM call. |
| [OpenBenchmarking.org](https://openbenchmarking.org/) and [Phoronix Test Suite](https://github.com/phoronix-test-suite/phoronix-test-suite) | A precedent for contributor-run benchmarks and result exchange. | Check versions, flags and execution conditions for each submission. |
| [SPEC CPU 2017 results](https://www.spec.org/cpu2017/results/) | System configurations and application-level comparisons. | Throughput copies and enabled cores have different meanings. Observe SPEC's publication terms. |

The pinned Kerncraft directory contains 17 YAML examples, including A64FX, ThunderX2, Zen,
Zen 2 and several Intel generations. The [Sandy Bridge example](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/examples/machine-files/SandyBridgeEP_E5-2680.yml)
records a 2.7 GHz clock and measurements indexed by one through eight cores. This is a useful
example of a width sweep at a stated clock. A frequency sweep would require additional runs on
the same machine. The survey found no single source covering the joint effects of frequency,
width and placement for the kernels we ship. This is a coverage finding, not an exhaustive census.

Use external sources to choose experiments and check plausibility. Record the source, revision,
units, kernel definition and reuse terms before importing any data. This note links to the
sources and does not redistribute their datasets.

## What to preserve per contribution

Keep three records linked by a bundle digest and measurement-set ID. Preserve the original
[probe records](https://github.com/tensor4all/colmat-benchmark/blob/main/scripts/probe_record.py).
These are proposed semantics for the index and importer, not new mandatory fields in version 1.

| Record | Contents |
| --- | --- |
| Hardware | CPU model and core types, ISA, physical and logical counts, caches and sharing groups, sockets, NUMA nodes, memory configuration where available. |
| Requested configuration | Allowed CPU set, requested workers, affinity policy, SMT, first touch, frequency policy, boost and power limits where known. |
| Observation per cell | Actual CPU set and physical cores, active workers, L3 domains and NUMA nodes used, effective frequency distribution and measurement method, timings, noise checks, correctness, selected kernel and effective knob. |

Record library, baseline, kernel, harness and grid revisions, compiler, flags, dtype, layout,
shape and vendor arm alongside the measurements. Distinguish the library's detected host class
from the benchmark profile name. Mark unavailable facts as unknown. Omit hostnames, user names
and local paths. Let the contributor inspect the bundle before sharing.

For example, eight workers on one L3 domain and four workers on each of two domains are separate
observations even at the same requested clock. Keep elapsed time and measured cycles separately.
Do not derive cycles from nominal GHz. Compare cycles per MAC across frequencies only where
the counter measures the intended work and the MAC convention agrees. For bandwidth-bound work
plot bytes per second against physical core count separately for each placement.

## From measurements to a shipped decision

1. Collect a baseline on the contributor's normal Linux setup without requiring privileged changes.
   Sample powers of two and topology boundaries within the allowed CPU set. Deduplicate equivalent
   placements. On controlled machines vary frequency or boost while holding placement and work fixed.
2. Retain immutable bundles in durable storage. Version a small index with checksums, retrieval
   references, validation status and measured revisions. Start with the benchmark repositories.
   A dedicated shared repository remains an option. Keep data retrieval out of Cargo builds.
3. Compare the current rule with a hardware-derived rule and measured exceptions. Use independent
   evaluation sets and hold out whole machines for transfer claims. Report coverage, skipped cases,
   noise and the distribution of `selected time / best valid measured time - 1`. Never extrapolate
   a winner from a missing candidate. Retaining the current default is a valid outcome.
4. Generate a deterministic Rust diff with input digests and a regeneration command. Validate
   independently under the [paired experiment protocol](https://github.com/tensor4all/tensor4all-agent-rules/blob/main/rules/common/performance.md).
   Preserve runtime ISA checks and the fallback for unknown hardware.
5. Track which kernel and dispatch revisions each rule used. When those change, flag affected
   observations for review. Reuse archived data to compare rules only where the candidate
   implementations and measurement conditions remain comparable.

Keep the cost of a primitive with its provider. For example, threadteam measures dispatch,
strided measures copy and permutation, and colmat measures its GEMM kernels. Document whether
each estimate includes packing, synchronization and setup so tcontract and tlinalg can compose
estimates without counting the same work twice. [t4a-cost](https://github.com/tensor4all/tcontract-rs/tree/main/crates/t4a-cost)
already provides shared cost types. This proposal requires no new runtime dependency.

## First test of the proposal

Use [Cholesky blocking #99](https://github.com/tensor4all/colmat-next-rs/issues/99). On one thread,
hold the f64 leaf size fixed and sweep block widths 16, 32, 64 and 128. Include matrix sizes
on both sides of the hypothesized L2 boundary `n × block × sizeof(T)`. A large-L2 AVX2 host
helps distinguish an ISA-based rule from a cache-based rule. Check the effective parameter
on each backend. Use separate whole-driver validation cells to test the prediction. If the
trailing update explains the loss, investigate GEMMT blocking before adding a CPU-specific
Cholesky exception. No new performance measurements were made for this survey.

## Reusing host classification and L2 detection for strided

Issue [#209](https://github.com/tensor4all/tensor4all-meta/issues/209) asks which existing
classification and cache-detection pieces strided should reuse. The evidence is the probe recorded
in [#209 comment 7886670203](https://github.com/tensor4all/tensor4all-meta/issues/209#issuecomment-7886670203).
No new probe was run for this section, and the 1 MiB working-set cutoff stays as given.

**Conclusion.** Reuse threadteam's dispatch class (`HostClass`) and its per-CPU L2 reader
(`Topology::l2_bytes`). Do not reuse last-level-cache sizes, single-snapshot hierarchy probes, or
CPU-model keys. The missing piece is a small, new, pure reduction that turns a topology's
represented CPUs into one candidate L2 hint only when all represented CPUs report the same
positive size. Keep the 1 MiB cutoff until real-host evidence justifies a change.

**Dependency direction.** `strided-perm` and `strided-basic` already depend on `threadteam`
(manifests accept `^0.7.1` with default features off, and the post-[#598](https://github.com/tensor4all/strided-rs/pull/598)
lock resolves 0.7.1). Reusing `threadteam::HostClass` and `Topology::l2_bytes` adds no dependency
edge. The tenferro lock at `a3e67ee` pairs threadteam 0.7.4 with released strided 0.19.0, whose
plans price with the older per-layout model in
[`strided-basic/src/cost.rs`](https://github.com/tensor4all/strided-rs/blob/7f57d009618ceff064a0a964c50328ea505dbad7/strided-basic/src/cost.rs#L145).
The post-#598 source at `c10b869` re-exports `threadteam::HostClass` in
[`strided-perm/src/host.rs`](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-perm/src/host.rs)
and holds the combined-span cutoff in
[`strided-perm/src/cost.rs`](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-perm/src/cost.rs#L66-L79).
The probe built both threadteam 0.7.1 and 0.7.4 against `c10b869`, with `parallel` off and on;
all four runs produced identical stdout.

### Reuse decisions

| Piece | Owner, scope and lifetime | Platform and feature limits | Decision | Reason |
| --- | --- | --- | --- | --- |
| [`threadteam::HostClass`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/cost.rs#L369-L448) | threadteam; kernel-dispatch class (AVX-512, AVX2+FMA, scalar, Apple aarch64, other aarch64, generic); detected once per process in a `OnceLock`. | x86-64 runtime feature check; aarch64 by OS target; no CPU model, core count or CPU set. | Reused | Post-#598 strided already re-exports this exact type, so its rate table and the placement token cannot drift. |
| [`Topology::l2_bytes(CoreId)`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/topology.rs#L555-L564) | threadteam; L2 bytes per OS CPU ID, read from sysfs `detect` (prefers Unified then Data at level 2, [parser](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/topology.rs#L1116-L1138)) or supplied by `with_l2_bytes`; lifetime of the `Topology`. | Linux sysfs detection; off Linux detection leaves L2 unknown. Rejects zero and unknown CPU IDs in `with_l2_bytes`. | Reused at setup | It is the only existing public per-CPU L2 reader scoped to a known CPU set. Never call detection during pricing or replay. |
| [`Topology::cache_bytes(CoreId)`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/topology.rs#L496) | threadteam; last-level cache per CPU. | May return L3. | Not reused | A last-level-cache value is not L2; the parser can return L3 on a host with a large L3. |
| [`Topology::detect()`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/topology.rs#L181-L216) | threadteam; full topology snapshot, once per process for the default pool. | Linux reads sysfs and allocates; the [hybrid x86 fallback](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/topology.rs#L1250) can temporarily change affinity. | Not reused in cost queries or replay | Detection reads files, allocates and may touch affinity; keep it at setup, including first use. |
| [`Pool::topology()`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/pool.rs#L233-L238) | threadteam; topology owned by an existing pool, possibly restricted to a [CPU set](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/pool.rs#L839) or supplied by the builder; lifetime of the pool. | The [default snapshot](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/pool.rs#L1185-L1190) is private; only an explicit topology or pool exposes one. | Reused when the pool's CPU set is known and complete | It is the existing setup owner with both a topology and a known execution set; its value stays local to that pool. |
| [`Exec`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/exec.rs#L134-L141) and [`Exec::places()`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/exec.rs#L760-L762) | threadteam; execution token with a budget. The pool is private, and only [`Exec::serial()`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/exec.rs#L247) has no pool (`Exec::new(&pool, 1)` and `limit` to budget 1 also satisfy [`is_serial()`](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/exec.rs#L610-L612) while keeping `pool: Some(pool)`). | `places()` returns [placement metadata](https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/domain_map.rs#L127-L141) without an OS CPU ID. | Not reused to identify CPUs | A domain rank cannot identify a CPU, and `Exec` exposes neither its pool nor CPU IDs. |
| Uniform-L2 reduction over `nodes()` | New pure calculation over a `Topology`; takes the represented CPU IDs, looks up `l2_bytes` per ID, and returns a size only when the set is nonempty, all sizes are known, equal and positive. | Any topology; no detection, allocation or affinity change. | New | No existing API performs this check; it can be tested with an explicit topology and kept out of cost queries. |
| `COPY_L2_BYTES` 1 MiB cutoff | strided-perm cost model; policy threshold for the resident versus beyond-L2 per-run term. | Applies only to AVX2 and AVX-512 multi-run copies. | Kept as given | The probe observed `Unknown` in the fixtures and on macOS, so retaining the 1 MiB cutoff is a policy rule, not a measured result. |
| [`t4a_cost::host::CpuClass`](https://github.com/tensor4all/tcontract-rs/blob/ca44b476aaa7f017f59afb2807fa1fe0d4939a27/crates/t4a-cost/src/host.rs) | tcontract-rs; offline fitted-row key from `/proc/cpuinfo`: vendor, family and model of the first CPU, and logical CPU count as the number of all `processor` entries; cached once per process. | Linux only; `None` off Linux or on parse failure; logical CPU count is not available execution width. | Not reused | It keys fitted rows to a CPU model and logical count, reports no cache sizes, and is not the dispatch class. |
| [`t4a_gemm_common::cache::CacheInfo`](https://github.com/tensor4all/t4a-gemm/blob/00404e48b9690cc1ceb01c0941c6168d4e598a12/gemm-common/src/cache.rs) (`CACHE_INFO`) | t4a-gemm (pinned at `00404e4`); process-wide `[L1, L2, L3]` GEMM blocking sizes, cached per process (`OnceCell` with `std`, `OnceBox` without `std`); if the whole probe returns `None`, all three levels fall back to `CACHE_INFO_DEFAULT` ([`cache.rs:610-624`](https://github.com/tensor4all/t4a-gemm/blob/00404e48b9690cc1ceb01c0941c6168d4e598a12/gemm-common/src/cache.rs#L610-L624)). | Per-level behavior at `00404e4`: only the Linux `std` sysfs ([`cache.rs:365-369`](https://github.com/tensor4all/t4a-gemm/blob/00404e48b9690cc1ceb01c0941c6168d4e598a12/gemm-common/src/cache.rs#L365-L369)) and `lscpu` ([`cache.rs:384-407`](https://github.com/tensor4all/t4a-gemm/blob/00404e48b9690cc1ceb01c0941c6168d4e598a12/gemm-common/src/cache.rs#L384-L407)) paths fill `CACHE_INFO_DEFAULT` per missing level across L1–L3; the Apple `std` `sysctl` path starts from `CACHE_INFO_DEFAULT` for L1 and L2 (overwriting `cache_bytes` only when `hw.perflevel0.*` parses) and unconditionally forces L3 `cache_bytes` to `0` ([`cache.rs:417-439`](https://github.com/tensor4all/t4a-gemm/blob/00404e48b9690cc1ceb01c0941c6168d4e598a12/gemm-common/src/cache.rs#L417-L439), L3 at [`cache.rs:438`](https://github.com/tensor4all/t4a-gemm/blob/00404e48b9690cc1ceb01c0941c6168d4e598a12/gemm-common/src/cache.rs#L438)); the x86/x86-64 Intel ([`cache.rs:456-480`](https://github.com/tensor4all/t4a-gemm/blob/00404e48b9690cc1ceb01c0941c6168d4e598a12/gemm-common/src/cache.rs#L456-L480)) and AMD ([`cache.rs:484-530`](https://github.com/tensor4all/t4a-gemm/blob/00404e48b9690cc1ceb01c0941c6168d4e598a12/gemm-common/src/cache.rs#L484-L530)) CPUID paths leave missing, unknown or disabled levels at `0` (`cache_bytes: 0`, without substituting `CACHE_INFO_DEFAULT`). Not per-CPU or pool-scoped. | Not reused | It is a GEMM blocking input that mixes silent defaults and zero-filled levels across probe paths, not a per-CPU L2 fact scoped to the caller's CPU set. |
| [`tcontract_kernel::blocking::probe::CacheHierarchy`](https://github.com/tensor4all/tcontract-rs/blob/b2fcdb7975af236ad4ba4043c19fef945a9b0ece/crates/tcontract-kernel/src/blocking/probe.rs) (`hierarchy`) | tcontract-kernel; one core's hierarchy for its analytical blocking model (sysfs, then CPUID, sysctl, then `BUILTIN`); cached once per process in a `OnceLock` under `#[cfg(feature = "std")]`, while without `std` every call runs `probe()` ([`hierarchy`](https://github.com/tensor4all/tcontract-rs/blob/b2fcdb7975af236ad4ba4043c19fef945a9b0ece/crates/tcontract-kernel/src/blocking/probe.rs#L204-L215)). | Not per-CPU or pool-scoped: [`probe_sysfs`](https://github.com/tensor4all/tcontract-rs/blob/b2fcdb7975af236ad4ba4043c19fef945a9b0ece/crates/tcontract-kernel/src/blocking/probe.rs#L386-L402) reads one CPU at probe time (first allowed CPU from `Cpus_allowed_list` or CPU0), the CPUID fallback reads the calling CPU, and macOS `sysctl` is host-wide; the built-in fallback substitutes a 256 KiB L2 and is reported through `CacheSource`. | Not reused | It mixes detected and substituted data and does not represent the executing CPU set. |
| [`colmat_base::host::HostInfo`](https://github.com/tensor4all/colmat-next-rs/blob/00e48c9575e272853510a1635369df6f6c271ddd/crates/colmat-base/src/host.rs) | colmat-next; experimental process-wide feature and cache summary, decided once at first call. | `gemm_caches` comes from `t4a-gemm` and includes its fallbacks, and is `None` without `std` or under Miri; not per-CPU or pool-scoped. | Not reused | It is an experimental colmat view built on the GEMM cache probe, with the same fallback and scope limits. |

### Expected results and scope

The reduction checks agreement only across CPU IDs the topology represents. That is weaker than proof
that every CPU which can execute the work is represented. A host-wide value is valid only when the
topology covers every CPU in the execution set, for example a full-host topology with no restriction
or a pool whose restricted CPU set is exactly the execution set. Do not assume CPU 0, do not sum
siblings, and do not treat a last-level cache as L2. If coverage is missing, sizes are mixed, or a
size is zero or unknown, keep the 1 MiB cutoff.

| Topology case | Reduction result | Evidence |
| --- | --- | --- |
| Uniform L2, 256 KiB on both represented CPUs or 2 MiB on both | 256 KiB or 2 MiB | Measured: synthetic sysfs fixture in the #209 probe. |
| Mixed 2 MiB / 256 KiB, 2 MiB / missing, or zero / zero | Unknown | Measured (`Unknown`): synthetic sysfs fixture in the #209 probe; keeping 1 MiB is a policy rule, not measured. |
| Data-only level-2 cache on both CPUs | 128 KiB | Measured: synthetic sysfs fixture in the #209 probe. |
| Restricted pool, metadata-only fixture on macOS | 2 MiB on CPU 2, 256 KiB on CPU 7, local to the pool | Measured on macOS metadata only; Linux validates the real allowed mask, so real Linux restriction is unverified. |
| Unsupported host (actual macOS aarch64) | Host class `Aarch64Apple`, uniform L2 unknown | Measured (host class and unknown L2): host detection in the #209 probe; keeping 1 MiB is a policy rule, not measured. |
| Off Linux where detection leaves L2 unknown | Unknown | Rule from the probe and `Topology::detect` source (not a timed measurement); keeping 1 MiB is a policy rule. |

### Pure cutoff calculation

Keep the rates unchanged and make the cutoff explicit for testing. For AVX2 and AVX-512 copies with
more than one run, compare the **combined source and destination byte spans** with the cutoff: use the
resident per-run term at or below the cutoff and the beyond-L2 term strictly above it. A single
contiguous run and every other host class keep the base `Copy` row; that one-run check is on the
caller side, not inside `copy_ns_per_element_for_plan`:
[`serial_cost_for_layout`](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-perm/src/cost.rs#L91-L111)
and [`plan_ns_per_element`](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-basic/src/copy_plan.rs#L600-L615)
return the `Copy` row when `one_run` holds and call `copy_ns_per_element_for_plan` only otherwise.
The cutoff calculation is
[`copy_ns_per_element_for_plan`](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-perm/src/cost.rs#L66-L79)
with its 1 MiB constant; the cutoff can be passed explicitly without changing behavior.

All three callers need the same hint. [Standalone copy](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-perm/src/copy.rs#L120-L137)
estimates before `exec.width_for`; [`CopyPlan::serial_cost`](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-basic/src/copy_plan.rs#L340-L348)
and [`UpdatePlan::serial_cost`](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-basic/src/copy_plan.rs#L766-L774)
take no `Exec`; [copy replay](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-basic/src/copy_plan.rs#L415-L424)
and [update replay](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-basic/src/copy_plan.rs#L823-L830)
take an `Exec` and use the same [plan rate](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-basic/src/copy_plan.rs#L596-L615).
Changing only replay could make its decision disagree with the caller's estimate. If a caller lacks a
shared hint, keep existing behavior and record the gap; preserve the
[allocation tests](https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-basic/tests/alloc_matrix.rs).

### Predicted sensitivity to the cutoff

These are **model predictions**, not measurements: no x86 kernel ran and no copy was timed. They use
the rate function above on an `f64` square transpose (source strides `[n, 1]`, destination `[1, n]`,
run length 1, combined span `16 n²` bytes), `width_for_by` with single-node dispatch costs, one
section and budget 8, and the 1 MiB case is cross-checked against the real span. Source: arithmetic
sensitivity study in the #209 probe comment.

| Host class | n | Combined bytes | Cutoff change | Estimated serial time (µs) | Outside width | Team width |
| --- | ---: | ---: | --- | --- | --- | --- |
| AVX2 | 192 | 589,824 | 1 MiB to 256 KiB | 25.805 to 110.592 | 1 to 1 | 8 to 8 |
| AVX2 | 256 | 1,048,576 | 1 MiB to 256 KiB | 45.875 to 196.608 | 1 to 6 | 8 to 8 |
| AVX2 | 320 | 1,638,400 | 1 MiB to 2 MiB | 307.200 to 71.680 | 7 to 1 | 8 to 8 |

The first row is a control where the estimated cost changes but the width stays fixed. Physical
capacity alone cannot establish the best cutoff. Real Linux affinity, cache sharing, elapsed times
and speedups remain unverified; changing defaults still needs real-host evidence alongside
[strided #599](https://github.com/tensor4all/strided-rs/issues/599).
