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
