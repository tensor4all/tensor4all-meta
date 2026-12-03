# NUMA placement and the ownership of working memory

**Status:** Proposal (2026-12-03; section 6 amended the same day; section 5.1 added 2026-12-04). Nothing here is implemented. Placement on a 4-node host has been measured downstream (section 2.1). The working-memory proposals have not been measured.
**Scope:** [threadteam-rs](https://github.com/tensor4all/threadteam-rs), [colmat-next-rs](https://github.com/tensor4all/colmat-next-rs), [tenferro-rs](https://github.com/tensor4all/tenferro-rs) and the providers under it (tcontract-exec, cpueinsum, tlinalg).
**Checked against:** threadteam-rs `main` `618e08b`, colmat-next-rs `main` `03d90c5`, tenferro-rs `main` `d3c2672`, tcontract-exec 0.13.0, tlinalg 0.12.0, t4a-gemm rev `745c4a7`, t4a-private-gemm-x86 0.1.30 (all on 2026-12-03).
**v1 interface specification:** [numa-workspace-v1.md](./numa-workspace-v1.md).
**Explainer with figures:** [numa-memory-explainer.md](./numa-memory-explainer.md), which also reflects the revised v1 scope on tensor4all/tensor4all-meta#169.
**Reads first:** [core-boundary-and-execution-ownership.md](./core-boundary-and-execution-ownership.md) (the caller owns pools, an engine owns its workspace) and [threading-substrate.md](./threading-substrate.md).
**Issues:** tensor4all/threadteam-rs#103, tensor4all/colmat-next-rs#79 (filed before this document, with a narrower framing; see section 8).

## 1. Proposal in one paragraph

**Deployment.** tenferro runs by default with each team confined to one NUMA node (**A**). Concretely, the caller builds one pool, and so one engine, per node. One engine whose team spans several nodes (**B**) is also a supported configuration, not merely tolerated, once the conditions of section 6 hold: placement per region in threadteam, per-member working memory, partitions aligned to node boundaries in the providers, and a stated rule for shared data.

**Working memory.** A buffer that one team member writes is owned by **threadteam**. It is kept per NUMA node, and each member allocates and first-touches its part itself. This is the one place in the stack where such memory lives. colmat-next, tcontract-exec and tlinalg take their per-member scratch from it.

**Libraries.** colmat-next-rs stays usable when one team spans several nodes (**B**), as MKL is. Its interface does not rule B out, and it costs A nothing. Optimisations that only B needs wait until a multi-node host can measure them.

## 2. Background: where a page lives

On a host with several NUMA nodes, each socket (or each die, on some parts) has its own memory controllers. Remote memory is reachable, but with more latency and over a shared link. Linux places a page on the node of the thread that **first writes it** (first touch), and it stays there until it is freed, unless automatic NUMA balancing moves it. Three consequences follow:

- **A fresh buffer** lands where its writers run.
- **A reused buffer** stays where its *first* writer ran, whoever writes it now.
- **A zero-fill by one thread** puts every page on that thread's node. Initialisation that is not needed costs time and also decides placement.

How much a remote page costs depends on how the buffer is used:

| buffer | size | cost of a remote home node |
| --- | --- | --- |
| GEMM packed A, rewritten every block | about L2 | small: after the first pass it stays in the member's cache |
| row-major staging of LU, QR, `Llt`; TRSM staging; panel copies | proportional to the row count | large: streamed and bandwidth-bound |
| tensors and work matrices read by every member | any | depends on the next operation's partition (section 6) |

The project's own hosts have one NUMA node each (threadteam `src/pin.rs`). A downstream maintainer (Ryo-wtnb11) has measured placement on a multi-node host. The working-memory costs above have not been measured anywhere.

### 2.1 Measured placement on a 4-node Xeon

All rows below come from one host class, measured by the reporter of each issue: 2 × Xeon Platinum 9242, 96 cores in 4 nodes of 24, an exclusive node, threadteam 0.6.0 or 0.6.1.

| issue | what was measured | result |
| --- | --- | --- |
| threadteam-rs#57 (closed) | wide root scopes (48, 96) writing a fresh destination | spreading over nodes wins, because first touch uses every memory controller. This is the reason `Spread` is the default since 0.6.0 |
| threadteam-rs#84 | narrow tokens (2–8) of a 96-wide `Team` under `Spread` | each participant sits on its own node; empty sections and 64³ GEMM are 2–4× slower than `Pack`. A node-major order fixes them but regresses #57's warm `c64_96` row from 2035 to 12269 µs: automatic NUMA balancing migrates pages once the order is node-compact (`/proc/vmstat`). **One participant order cannot serve both cases.** |
| threadteam-rs#101 | tlinalg factorizations (svd, eigh, qr) at p = 8; a block-sparse permute and contract at p = 1–16; one c128 GEMM through tcontract's packed driver | inside one node (`numactl --cpunodebind=0 --membind=0`), speedups are 1.4–2.1× against 0.85–1.3× under `Spread`. A small permute under `Spread` is slower at every width than serially. **At p = 96, on the same 96 CPUs, `Spread` is 4–6.7× slower than `Pack` for GEMM**. `numactl --interleave=all` recovers part of it. End to end, 95 threads take 2.24 s against 0.51 s at 48 |
| tlinalg-rs#119 (via #84) | colmat factorizations at forced width | under `Spread` the best width of `lu f64 512` and `eig c64 133` is 1; under `Pack` it is 8. A share of warm leader-cached data runs 2–4× slower on another node, and the serial code between regions slows too |
| threadteam-rs#68 | dispatch cost against width and node count | the first node crossing costs 1.7–1.8×, and the step is close to flat after that. An installable node term landed (#70), with default 0 until a second topology confirms it |
| threadteam-rs#27 | splitting work whose data sit in the caller's caches | moving caller-resident lines to workers can cost more than it saves. A transfer rate of 43 ns/KiB within a die and about 70 ns/KiB across dies entered the width model (#73) |

What this means for this document:

- **The data support A** for teams up to one node wide, including latency-bound and warm-data work. That covers every factorization measured.
- **The data support spreading** only for wide, bandwidth-bound work on fresh destinations (#57; #101's largest contraction from 16 threads).
- **Participant order matters as much as the CPU set.** That is the B problem of section 7: adjacent participants that share a panel should share a node. Whether the GEMM row of #101 comes from threadteam's order or from how tcontract maps partitions onto participant indices is not yet established.
- **Automatic NUMA balancing interacts with node-compact placement** (#84). A per-node workspace keyed by the member's node (section 5) is the shape the balancer leaves alone. Shared pages touched from one node are the shape it migrates.

## 3. Three deployment shapes

| | **A**: a team stays on one node | **B**: one team spans the nodes | **A + distributed** |
| --- | --- | --- | --- |
| example | PyTorch's `torch.backends.xeon.run_cpu` (`numactl -C … -m …`, one instance per node); MPI+X with one rank per socket | one process of MKL running `dsyevd` on every socket | ELPA, ScaLAPACK, DLA-Future: a rank per socket, the matrix distributed explicitly ([distributed-eigensolver.md](./distributed-eigensolver.md)) |
| per-member scratch | any scheme works: every member is on the same node | must follow the member's node | as A, inside each rank |
| shared data (tensors, work matrices) | local by construction | the partition of every operation decides; interleaving is the usual fallback | local by construction; communication is explicit |
| cost | one operation uses one node's cores and bandwidth | complexity in every layer; scaling across sockets is sublinear | a distributed algorithm per operation |

Checked on 2026-12-03:

- **PyTorch.** The CPU allocator `c10/core/impl/alloc_cpu.cpp` calls `NUMAMove(data, nbytes, GetCurrentNUMANode())` after every allocation. That binds the pages to the *allocating* thread's node. It is behind the flag `caffe2_cpu_numa_enabled`, which defaults to false (`c10/util/numa.cpp`). PyTorch's practical answer is A, through the launcher.
- **oneMKL.** It keeps per-thread memory pools for its internal buffers: `mkl_free_buffers`, `mkl_thread_free_buffers`, `MKL_DISABLE_FAST_MM`. Its Developer Guide asks the user to pin threads (`KMP_AFFINITY`, `sched_setaffinity`). It says nothing found about first touch or interleaving: the placement of the user's matrices is left to the user.

## 4. Three levels of working memory, three owners

Numerical libraries and runtimes divide working memory by hardware level. In each case, the runtime that decides placement owns the per-thread memory, and each thread allocates and first-touches its own part.

| level | what | owner (proposed) |
| --- | --- | --- |
| **caller** (shared) | a driver's work matrices; LAPACK's `WORK` | the caller, through `MemStack` or the engine's workspace, as today |
| **domain** (L3) | a packed B panel shared by the members of one L3 domain | **threadteam**, one panel per L3 domain per invocation (section 5.1, decided 2026-12-04) |
| **member** (L2) | packed A, accumulator tiles, staging, leaf buffers | **threadteam**, keyed by node (section 5) |

How others do it (from the maintainers' knowledge unless marked):

- **Threaded BLAS (MKL [checked], OpenBLAS):** per-thread buffers owned by the library and reused across calls.
- **BLIS:** packed blocks from a pool. A is per thread, B is shared per L3. On several sockets the `jc` loop is split across sockets, so that each socket has its own packed B.
- **OpenMP 5:** `omp_alloc` with `partition = nearest`.
- **oneTBB:** `enumerable_thread_specific`, built lazily by the thread that uses it, and `task_arena` constrained to a `numa_id`.
- **Kokkos:** per-thread team scratch owned by the runtime.
- **tcontract-exec's `ArenaProvider`** ([checked], below) already does it inside tenferro.

## 5. Decision: threadteam owns per-member working memory

**What.** A byte-oriented, type-agnostic workspace held by the `Team` (the unit an engine owns):

- **Keyed by NUMA node, not by worker or participant index.** threadteam re-pins workers at each root scope relative to that scope's leader, and a default pool hands its idle workers to the next pool of the same width (`docs/design/placement.md`). A buffer keyed by thread therefore outlives its node. A member takes its part from the arena of the node it is pinned on, which threadteam already records per slot.
- **Allocated and first-touched by the member, on its own thread,** after its pin. The arena grows only, so a steady state allocates nothing. A `reserve` step lets a caller pay the growth before the first timed call.
- **Bounded, clearable and observable**, as the Cache Ownership rule (tensor4all-agent-rules `common/performance.md`) asks: a default cap, a setter, `clear`, and retained bytes.
- **Never initialised by threadteam.** A section receives an aligned `&mut [MaybeUninit<u8>]` per participant, and the consumer wraps it in its own `MemStack`.

**Why threadteam, and not each library.**

1. **The placement decider owns placement-dependent memory.** threadteam alone knows when a member moves, as OpenMP and Kokkos do for their own threads.
2. **One copy.** colmat-next and tcontract-exec run on the same `Team` inside one tenferro engine. Separate arenas would retain L2- to L3-sized buffers × members × libraries, and would need separate bounds and stats.
3. **One implementation.** tcontract-exec's `ArenaProvider` moves onto it instead of keeping its own.

**Under A** a team has one node, so the workspace is one arena: the same code, and no NUMA logic is exercised. **Under B** it is what makes per-member memory local.

**Consumers:**

| consumer | today | change |
| --- | --- | --- |
| colmat-next-rs | plan scratch cut from the caller's `MemStack`, one part per tile or member (`NativeBackend::gemm_run`, TRSM's `part · jobs`); `gemm_run_alloc` uses `t4a-gemm`'s and `t4a-private-gemm-x86`'s thread-locals | colmat-next-rs#79: plans report `shared` and `per_member` scratch separately; on a team, the per-member part comes from threadteam's workspace. This also removes the "largest part × parts" pre-sizing behind colmat-next-rs#72. The thread-local exception goes last |
| tcontract-exec `ArenaProvider` | worker buffers allocated by the worker (first touch correct), page-aligned, grow-only, `trim`; keyed by `ThreadId`; one shared B panel per team | moves onto threadteam's workspace, or re-keys by node |
| tlinalg | caller-owned bytes cut into "one lane × lanes" (`src/workspace.rs`) | as colmat-next: shared and per-lane parts, per-lane from the workspace |

### 5.1 Decision (2026-12-04): GEMM's packed B is shared per L3 domain

**The problem.** Every member packs its own B today.

- **Where it comes from.**
  - colmat-next splits the output into one tile per member and runs a single-threaded packed GEMM on each.
  - `t4a-private-gemm-x86` 0.1.30 asks every such call for one L3 for the packed A and one L3 for the packed B, whatever the shape: `pack_pages` and `gemm_stack_bytes`, sized from `CACHE_INFO[2]`.
- **Memory.** A 24-member team on one node retains 24 × 2 × L3 of member scratch: gigabytes on a Xeon of the 9242 class. That is far beyond the 100 MiB cap of the revised v1 scope on #169.
- **Cache.** The 24 copies of B also compete for the one L3 they share, so each member effectively gets 1/24 of it.

**The decision.** A packed B panel is shared by the members of one L3 domain, as BLIS does.

- **Packing is cooperative.** The members of a domain pack it together, each packing a slice. A barrier publishes it. Then each member packs its own A block (L2, in its slot) and runs its share of the macro-kernel.
- **Sizes.**
  - Member scratch shrinks to the A block and the accumulator: about L2 per member, as section 4 assumed.
  - The panel is one L3-sized region per domain.
- **Owner.** threadteam's `Team`: the L3 domain is a placement unit, and only threadteam knows which members share one. The panel counts against the Team's cap.
- **Placement of the panel.**
  - It is grow-only and uninitialised, like a slot.
  - Its pages are first written by the domain's members while they pack, so they land on the domain's node.
  - A domain is cut at node boundaries: where the reported L3 spans several nodes (SNC on Xeon), the domain is the intersection with one node. The panel is therefore always local to its readers ([numa-memory-explainer.md](./numa-memory-explainer.md), section 2).
- **Domains by deployment shape.**
  - **A, on a Xeon without SNC:** one domain is the whole team.
  - **A, on EPYC:** one domain per CCX.
  - **B:** at least one domain per socket, which is BLIS's `jc` split across sockets.

**Precedents in our own stack:**

- tcontract-exec 0.13.0 already shares one packed B per team (`TeamSet`: panel, scatter and one barrier per column group). Under this decision its panel becomes per L3 domain.
- `t4a-private-gemm-x86` already packs cooperatively inside its own threaded `gemm` (`millikernel_par`, with per-block claim flags for the packed A and B). What is missing is an entry that lets a team's members drive it, with the shared panel and each member's A block passed in, instead of one single-threaded call per tile.

**What changes:**

- **threadteam-rs#103:** the workspace holds per-domain panels next to per-member slots. #88's topology gives the L3 domains.
- **colmat-next-rs#79:**
  - GEMM's requirement becomes three classes: `shared` (driver), `per_domain` (panel) and `per_member` (A block, accumulator).
  - `split_product`'s one-independent-tile-per-member scheme gives way to cooperative packing inside each domain.
- **The kernels:**
  - `t4a-private-gemm-x86` and `t4a-gemm` need a team-driven entry, with packing split from the macro-kernel.
  - `gemm_stack_bytes` should stop asking for L3-sized buffers per thread.
- **Until those entries exist,** the x86 per-member request cannot fit the cap. That path stays on the allocating entry, the documented exception.

## 6. Decision: tenferro runs A by default, and supports one engine across nodes (B)

- **Shape.** One engine per NUMA node, each built from a pool confined to that node's CPUs. This is already allowed by [core-boundary-and-execution-ownership.md](./core-boundary-and-execution-ownership.md) ("Several engines": tenferro never subdivides a pool; parallelism above one operation is more engines). [threading-substrate.md](./threading-substrate.md) already calls one pool per NUMA domain "the closest shape" to OpenMP `teams`.
- **Placement strategy.** For A in separate processes, threadteam needs no change: on a one-node mask, `PinStrategy::Spread` places exactly as `Pack`. For A inside one process, two pieces are missing:
  - **Disjoint CPU sets for several pools built from one thread.** Today they all take `S[1..B]`. Decided in threadteam-rs#76 but not implemented: `PoolBuilder::cpus(&[CoreId])`, plus a helper that slices the caller's mask into `p` disjoint, locality-ordered slices.
  - **A per-region default that keeps a narrow region on the leader's node and spreads a wide one.** Proposed in threadteam-rs#88: OpenMP places and `proc_bind`, with a default `[Auto, Close]`, where `Auto` resolves to `close` when the region fits in the leader's NUMA domain and to `spread` otherwise. That is A inside one team for every narrow region, and B only where #57 shows B pays.
- **Work above one node, under A.** Cross-node parallelism is expressed above the engine: either several engines driven by the caller's own threads, or one rank per node through tenferro-mpi.
- **Buffer pool.** `BufferPool` stays engine-owned. Under A, reuse never leaves the engine and so never leaves the node. A process-global allocator could hand node 1's freed pages to node 0's engine.
- **What tenferro adds:**
  - a documented recipe, the analogue of PyTorch's launcher: `numactl`/`taskset` per process, or per-node pools in one process;
  - possibly a helper that builds one engine per node.

**Shared tensor data under B** (pooled outputs, work matrices read by every member) has no single owner, so per-member memory does not solve it. The options are:

- the same partition across consecutive operations (owner computes);
- page interleaving (`numactl --interleave`);
- node-aware reuse.

**One engine across nodes (B) is supported, under four conditions.** A is the default because it needs nothing beyond what exists today. B is not ruled out: a caller may build one engine on a pool whose mask spans several nodes, and tenferro treats that as a supported configuration once the following hold. Until then such an engine runs, but it is not recommended, and the documentation says to interleave.

1. **Placement per region in threadteam (threadteam-rs#88).** With the default `[Auto, Close]`, a region that fits in the leader's node is placed on that node (`close`), and only a region wider than a node is spread. Children of `fork_sized` and `split` pack inside the subpartition they inherit. So one engine across nodes behaves as A for every narrow operation, and as B only for the wide, bandwidth-bound operations where #57 shows spreading pays.
2. **Per-member working memory on the member's node (threadteam-rs#103, section 5).**
3. **Partitions aligned to node boundaries in the providers.** tcontract-exec and tlinalg assign partitions so that participants sharing a panel or a block share a node, using the read-only boundary query of #88. The evidence is the GEMM row of section 2.1 (threadteam-rs#101): at p = 96, on the same 96 CPUs, `Spread` is 4–6.7× slower than `Pack`. Whether that comes from threadteam's order or from tcontract's mapping of partitions onto participant indices is not yet established; if it is the latter, this condition is what fixes it.
4. **A stated rule for shared data.** The first rule is interleaving (`numactl --interleave`), as for MKL. Node-aware reuse in `BufferPool`, or keeping the same partition across consecutive operations, is decided only after measurement on a multi-node host.

What stays as it is under B: the engine still owns its `BufferPool` and workspaces, and tenferro still never subdivides a pool.

## 7. Decision: colmat-next-rs is usable under B, and optimised for it only after measurement

**Now.** These are interface and contract changes. They cost A nothing.

- **Two scratch classes per plan (colmat-next-rs#79).**
  - On `Par::Seq` both come from the caller's `MemStack`.
  - On a team the per-member part comes from threadteam's workspace. Until that exists, it comes from the caller's stack as today.
- **No initialisation that is not needed.**
  - Scratch that is written before it is read is taken uninitialised (`make_aligned_uninit`).
  - Scratch that must start from a value is initialised by the member that uses it.
  - A colmat-rs zero-fill that is overwritten anyway is not carried over, for example `row_major_leaf_buffer` in `faer/src/linalg/lu/partial_pivoting/factor.rs` at `45a5be2`.
- **Driver-owned shared work matrices** (SVD and `eigh` work matrices, staging) are not filled by the leader. When a value is needed, they are initialised in parallel with the partition of the computation that follows.
- **Placement of user matrices is the user's responsibility,** as in MKL. The documentation says how to run B: interleave, or initialise in parallel.
- **The contract text** goes into `kernel-selection.md` §11.5 and `colmat-base/src/workspace.rs`, and into colmat-next-rs `AGENTS.md` for implementers:
  - shared scratch is owned by the caller;
  - per-member scratch is owned by the team runtime;
  - no heap and no hidden thread-local inside a call;
  - the allocating entries (`*_alloc`) remain the documented exception until the GEMM kernels take workspace.

**After measurement on a multi-node host.** These are only for B.

- **A packed B per L3 domain** for GEMM is no longer deferred: it is decided in section 5.1 and applies under A as well. What remains for B is to measure the cost of the per-domain barrier across sockets.
- **A node-count dimension** in the selection tables (colmat-next-rs#52). threadteam's cost model already prices multi-node sections separately.
- **Whether cross-node synchronisation pays** in bandwidth-bound phases such as tridiagonal reduction. If it does not, A + distributed is the answer for one large `eigh`, not B.

## 8. Changes to the issues already filed

- **threadteam-rs#103.** It proposed both a per-node arena and per-slot buffers. This document chooses the **per-node arena owned by `Team`**, with tcontract-exec as a second consumer and A as the default deployment.
- **colmat-next-rs#79.** Its motivation becomes "usable under B, and no pre-sized `parts × largest`" rather than "B is the default". The per-member source is threadteam's workspace.

## 9. Open questions

1. **Key granularity.** Partly answered by section 5.1: member slots are keyed by NUMA node, and GEMM's packed B panel by L3 domain. It is still open whether the planned "one pool per cache domain" (core-boundary, "Planned work") changes that. A Zen 2 node holds several L3 domains.
2. **Owner.** `Team` (proposed) or `Pool`? A plain `Pool` without a `Team` mints tokens per call. It is open whether such tokens get a workspace at all, or whether the caller's stack serves.
3. **The `reserve` API.** Its shape, and whether a section may grow the arena at all, given threadteam's "nothing is allocated per dispatch".
4. **A in one process or per process.**
   - **In one process:** several engines need disjoint pools (threadteam-rs#76) and a caller that distributes work across them.
   - **Per process:** tenferro-mpi gives one rank per node with existing tools.
   - **Inside one engine:** threadteam-rs#88's `Auto` would give A for every narrow region without the caller choosing.
5. **The allocator.** `BufferPool` exists to avoid the page faults of fresh large outputs: glibc's `mmap` above its dynamic threshold. See tenferro-rs `PERFORMANCE_TIPS.md`, and the v0.8.0 release notes: 58,535 to 25,767 minor faults on 2048² matmul.
   - A replacement allocator may do the same. Rust libraries cannot choose the global allocator, but tenferro's own cdylibs can. The pool also keeps reuse inside one engine.
   - To decide: measure glibc, jemalloc and mimalloc, each with the pool on and off, on Linux.
6. **Measurement host.** A 2-socket (or multi-node) x86-64 machine for sections 5 to 7.

## 10. Not verified

- The placement rows of section 2.1 are the reporters' measurements on one host class. They were not re-run for this document.
- Every statement about the cost of remote *working memory* is reasoning, not measurement.
- The descriptions of BLIS, OpenBLAS, OpenMP 5, oneTBB and Kokkos are from the maintainers' knowledge. Only PyTorch's allocator and launcher, and oneMKL's buffer and affinity documentation, were read for this document.
- Whether `t4a-gemm`'s `gemm_with_stack` at rev `745c4a7` never touches its `L2_SLAB` thread-local was taken from colmat-next-rs's `native.rs` documentation, not from the t4a-gemm source.
