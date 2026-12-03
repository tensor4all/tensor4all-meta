# NUMA placement and working memory: v1 interface specification

**Status:** Detailed design, proposed (2026-12-04). Nothing here is implemented. Nothing here has been measured; verification on a multi-node host comes later and does not block this specification.
**Implements:** [numa-and-workspace-ownership.md](./numa-and-workspace-ownership.md) (the decisions and their reasons). Explained with figures in [numa-memory-explainer.md](./numa-memory-explainer.md).
**Supersedes:** where this page and the earlier records on tensor4all/tensor4all-meta#169, tensor4all/threadteam-rs#103 and tensor4all/colmat-next-rs#79 differ, this page wins. Section 10 lists the replaced statements.
**Tracking:** tensor4all/tensor4all-meta#169 (decisions). **Implementation instructions:** tensor4all/tensor4all-meta#178.

The aim is a specification precise enough that each repository's part can be implemented and reviewed on its own. Names are proposals: an implementation may rename them, but not change what they mean.

## 1. Decisions

| # | decision | date, by |
| --- | --- | --- |
| D1 | tenferro runs one engine per NUMA node by default (A). One engine across nodes (B) is supported once the conditions of the design's section 6 hold | 2026-12-03, Hiroshi |
| D2 | The numerical driver owns shared work memory. threadteam's `Team` owns only memory that follows placement | 2026-12-03, Hiroshi (#169 revision) |
| D3 | Member scratch is allocated and first-written by each member on its own thread. It is grow-only, uninitialised and capped. There is no transactional rollback, no LRU and no per-buffer eviction | 2026-12-03, Hiroshi (#169 revision) |
| D4 | GEMM's packed B (the operand all members read) is shared per L3 domain, packed cooperatively, and owned by the `Team` | 2026-12-04, Hiroshi |
| D5 | threadteam-rs#88 is part of v1 in full: topology, places, `proc_bind` with the default `[Auto, Close]`, partitions, and the domain query | 2026-12-04, Hiroshi |
| D6 | Kernels receive the domain structure as a **per-participant map** `(domain, rank in domain, domain width)`, never as contiguous index ranges. No participant order is imposed | 2026-12-04, Hiroshi |
| D7 | Synchronisation inside a domain (waiting for a packed block) is the kernel's own. It uses flags it keeps in the per-domain storage the caller supplies. threadteam adds no barrier API | 2026-12-04, Hiroshi |
| D8 | The standard A recipe for tenferro is one process with one engine per node, built from explicit CPU sets (threadteam-rs#76). One rank per node through tenferro-mpi is documented as the alternative | 2026-12-04, Hiroshi |
| D9 | The Team's default cap follows the topology, with a 100 MiB floor (section 4.5) | 2026-12-04, Hiroshi |

## 2. Order of work

Each step depends only on the steps above it.

1. **threadteam: topology and placement.** threadteam-rs#88 (sections 3.1–3.3).
2. **threadteam: explicit CPU sets.** threadteam-rs#76 (section 3.4).
3. **threadteam: workspace.** threadteam-rs#103 (section 4).
4. **Kernels: team-driven GEMM entries.** tensor4all/t4a-private-gemm-x86#37 and tensor4all/t4a-gemm#31 (section 5). These can proceed in parallel with steps 1–3, against a test fork and test topology.
5. **colmat-next: three-class scratch contract.** colmat-next-rs#79 (section 6).
6. **tcontract-exec: per-domain panel and member slots.** tensor4all/tcontract-rs#239 (section 7).
7. **tenferro: per-node engines and the recipe.** tensor4all/tenferro-rs#2900 (section 8).

tlinalg keeps its current colmat dependency and caller-buffer scheme until it migrates to colmat-next. That migration is not part of v1.

## 3. threadteam: topology and placement

### 3.1 Topology

`Topology` is a plain value describing the CPUs a process may use:

- for each CPU: its NUMA node, its last-level-cache domain, its socket and its core;
- the size in bytes of each cache level per CPU (L1d, L2, L3).

Rules:

- **Read once per process from sysfs:**
  - `node*/cpulist`;
  - `cpu*/topology/physical_package_id` and `core_cpus_list`;
  - `cpu*/cache/index*/{level,type,shared_cpu_list,size}`.
- **Missing levels.** A missing level collapses into the next coarser one. On non-Linux targets the whole mask is one node, one domain and one socket.
- **Override.** `PoolBuilder::topology(Topology)` replaces the detected value. Tests inject topologies this way. threadteam reads no environment variable.
- **Domain.** A **domain** is the intersection of one L3 sharing set with one NUMA node. Under SNC, where the reported L3 spans several nodes, the domain is therefore cut at the node boundary. `PoolBuilder::auto_domain(DomainLevel)` (from #88) chooses what `ProcBind::Auto` tests against. It does not change the definition of a domain used for working memory.

### 3.2 Placement

threadteam-rs#88's proposal is adopted as written:

- `Places`;
- `ProcBind::{Primary, Close, Spread, Auto}` plus the unpinned variant;
- the per-level list with the default `[Auto, Close]`;
- place partitions inherited by `fork`, `fork_sized` and `split`;
- topology-aware `dispatch_cost`;
- the non-goals: no environment variables, no OS CPU ids in the API, no re-binding of members per region.

It replaces `PinStrategy` in 0.7.

### 3.3 The domain map of a region

Every token and scope can report, for each of its participants `p` in `0..width`:

```text
struct ParticipantPlace { node: NodeKey, domain: DomainKey, domain_rank: usize, domain_width: usize }
```

Rules:

- `NodeKey` and `DomainKey` are opaque, `Copy` and `Eq`. Each has an `Unknown` value for a participant that is not pinned, or whose CPU the topology does not classify.
- `domain_rank` numbers the region's participants inside one domain as `0..domain_width`, in participant order.
- A region also reports its domains in a fixed order, `domains() -> &[DomainKey]`, and `domain_index(p)` into that list. Kernels use the index (section 5).
- The map is computed when the region's placement is resolved (#88), not by asking the members. Reading it costs no dispatch.
- Participant order is not constrained (D6). Under `Spread`, the members of one domain may have non-adjacent participant indices.

### 3.4 Explicit CPU sets (threadteam-rs#76)

As decided on #76:

- **`PoolBuilder::cpus(&[CoreId])`** is a hard constraint, including at width one.
- **Errors.** An empty set, a duplicate, a CPU outside the creator's mask, or a width larger than the set is an error before any callback.
- **Masks.** The pool restores its members' masks when it ends.
- **Topology query.** `Topology::nodes() -> impl Iterator<Item = (NodeKey, &[CoreId])>` gives the allowed CPUs of each node, in locality order. tenferro builds its engines from it (section 8).

The equal-width `Pack`-ordered splitter decided on #76 is independent of this milestone.

## 4. threadteam: the workspace (threadteam-rs#103)

### 4.1 What it holds

A `Team` owns one **arena per `NodeKey`**, including `Unknown`. An arena holds two kinds of entry:

- **slots**, keyed by `(node, local index)`, where `local index` is the participant's rank among the region's participants on that node;
- **panels**, keyed by `DomainKey`.

Each entry is one grow-only buffer:

- page-aligned;
- uninitialised;
- obtained from the OS as fresh pages: `mmap` on Linux and macOS, `VirtualAlloc` on Windows, and `std::alloc` with page alignment elsewhere.

Fresh pages mean the first write decides placement. That is the purpose of D3, and it does not depend on the allocator's free lists. A plain `Pool` has no workspace.

### 4.2 The request

A consumer states one request per invocation:

```text
struct WorkspaceReq { per_member: Layout, per_domain: Layout }   // size and alignment
```

- `per_domain` is the storage of **one** domain, whatever its width. The kernel's size query computes it for the largest domain width the region has (section 5).
- The Team multiplies the request by the region's shape.
- `align` never exceeds the page size.

### 4.3 Reserve and borrow

**Cold path, once per new shape.**

1. **Reserve.** `token.reserve(&req) -> Result<Reservation<'_>, WorkspaceError>`, on the leader:
   - It computes `width × per_member + domains × per_domain` against the cap (section 4.5).
   - It records the region's placement and the request in the reservation metadata.
   - It allocates nothing.
2. **Grow.** The first section run under a reservation whose entries are too small starts with a **grow phase**, before any consumer code:
   - every participant grows its own slot on its own thread;
   - the participant with `domain_rank == 0` grows its domain's panel;
   - one barrier, internal to threadteam, closes the phase.
   An allocation failure in any participant makes the section return `Err` before consumer code runs, so the output is untouched.

**Warm path.** `token.reserve(&req)` compares the request and the region's placement with the metadata. It is a check on the leader only: no dispatch and no allocation. If nothing grew, the section starts directly.

**Borrowing inside the section.** Each participant's context gives:

- `ctx.member_scratch() -> &mut [MaybeUninit<u8>]`: exclusive, at least `per_member.size()` long, aligned;
- `ctx.place() -> ParticipantPlace`: from section 3.3;
- `ctx.domain_panel() -> DomainPanel`: a `Sync` handle to the domain's storage, with `as_ptr() -> *mut u8` and `len()`. All members of a domain receive the same region. Writes into it are coordinated by the consumer (D7), so the handle is the only `unsafe` contract: the consumer promises that its writes do not race.

**Nesting.** A nested reservation made inside a section (`fork`, `split`) gets entries disjoint from every live entry of its ancestors. An ancestor's slots and panels stay valid and untouched while children run.

**Choosing the route.** The route is chosen before sizing. With a plain `Pool` token, `reserve` returns `Err(WorkspaceError::NoWorkspace)`, and the caller uses the caller-backed route (section 6.3). It never switches routes after a failure.

### 4.4 Errors

```text
enum WorkspaceError {
    NoWorkspace,
    ExceedsCap { configured: usize, retained: usize, required: usize },
    Alloc { bytes: usize },
}
```

All three are returned before any consumer code runs.

### 4.5 Cap, clear and statistics

- **Default cap (D9).** The larger of 100 MiB and `2 × (Σ over the team's domains of L3 bytes) + 2 × width × L2 bytes`.
  - The second term is twice the steady-state need of one full-team GEMM: one L3-sized panel per domain plus an L2-sized slot per member.
  - A fixed 100 MiB cannot hold one panel per die on a Xeon of the 9242 class (four nodes of about 36 MiB L3).
  - `PoolBuilder::workspace_limit(bytes)` and `Team::set_workspace_limit(&mut self, bytes)` override it. A limit below the retained bytes is clamped by clearing idle entries first.
- **Over the cap.** If a reservation would exceed the cap, the Team frees every entry not borrowed by a live reservation and retries once. Then it returns `ExceedsCap`.
- **Clear.** `Team::clear_workspace(&mut self)` frees every entry and keeps the limit.
- **Statistics.** `Team::workspace_stats() -> WorkspaceStats { entries, retained_bytes, limit }`.

## 5. Kernels: team-driven GEMM entries (t4a-private-gemm-x86#37, t4a-gemm#31)

These correct the earlier wording of those issues: domains are passed as a map (D6), not as index ranges.

- **Fork.**
  - The existing `t4a-private-gemm-x86` trait: `width()` and `run(&dyn Fn(usize) + Sync)`.
  - t4a-gemm adds the same trait.
  - The kernel never spawns threads.
- **Domain map.** `&[DomainSlot]` of length `width`, with `DomainSlot { domain: usize, rank: usize, width: usize }`, where `domain` indexes the storage list below.
- **Storage.**
  - `per_domain: &[*mut u8]` (one per domain, each `per_domain_bytes` long, uninitialised);
  - per-member storage, `per_member_bytes` each, uninitialised.
  - In threadteam's route each participant passes its own `member_scratch()`. The kernel therefore takes its member storage from inside `run`, through a closure argument `member_storage(p) -> *mut u8`, so that no participant touches another's slot.
- **Size query.** `team_gemm_bytes(dtype, instr, m, n, k, max_domain_width) -> (per_domain_bytes, per_member_bytes)`.
  - It depends on the shape.
  - It covers the packed B panel and the synchronisation flags (D7) in `per_domain`, and the packed A block and the accumulator in `per_member`.
- **Work split.**
  - The kernel splits the output's columns across domains, in proportion to their widths: BLIS's `jc` split.
  - Inside a domain, its members pack the domain's B panel together, wait on the flags, and then each packs its own A block and computes its share.
  - A participant only writes its own member storage, its share of its domain's panel, and its part of the output.
- **No allocation, no thread-local, no zero-fill** on this entry.
- **One domain** gives results bit-for-bit those of today's parallel entry (x86) or, for t4a-gemm, within the documented tolerance of the serial entry.
- **`gemm_stack_bytes`** (single-threaded entry) also becomes shape-dependent (#37).

**Until these entries exist:**

- colmat-next's x86 path stays on the allocating entry, the documented exception. Its per-member request cannot fit the cap.
- The t4a-gemm path keeps one single-threaded call per member tile, with its packing in `per_member`.

## 6. colmat-next: the three-class scratch contract (colmat-next-rs#79)

### 6.1 Queries

The scratch queries of the four backend families (GEMM, GEMMT, TRSM, the POTRF leaf), and of the LU leaf when it lands, return:

```text
struct ScratchReq { shared: StackReq, per_domain: StackReq, per_member: StackReq }
```

- `shared` is once per invocation and comes from the driver.
- `per_domain` is non-empty only for GEMM on a team-driven kernel (section 5).
- `per_member` is once per participant.
- **Placement-free.** The query takes the plan, which already carries the width. It does not see the topology. For `per_domain` it is told the largest domain width of the region, which the driver reads from `ParticipantPlace`.

### 6.2 The team route

`*_run(plan, exec, shared: &mut MemStack, …)`:

1. The driver calls `exec.reserve(&WorkspaceReq { per_member, per_domain })`.
2. Inside the section, each participant wraps `ctx.member_scratch()` in its own `MemStack`, and GEMM receives `ctx.domain_panel()` and `ctx.place()`.
3. The driver's `shared` comes from the caller's stack, as today.

### 6.3 The serial and caller-backed routes

On `Par::Seq`, and with a plain `Pool` token, the caller's stack supplies all three classes:

- `shared`;
- then `per_domain` once, treating the region as one domain;
- then `per_member × width`.

The sizes are the same as on the team route.

### 6.4 Rules carried over

- **Initialisation.** Scratch written before it is read is uninitialised. Scratch that must start from a value is initialised by the participant that uses it.
- **Leader-filled matrices.** No work matrix is filled by the leader for the others.
- **Concurrent children.** Two children running at once are two invocations, each with its own `shared` region and its own reservation.
- **The allocating entries (`*_alloc`)** remain the documented exception until section 5's entries exist.

## 7. tcontract-exec (tensor4all/tcontract-rs#239)

- **`TeamSet`.** Its packed B panel moves to the Team's per-domain storage. Its column groups become domains: the panel is packed per domain, and each domain's members read only their own.
- **`WorkerSlot`.** `a`, `tile` and `scatter` move to `per_member`. The `ThreadId`-keyed `ArenaProvider` is removed on the persistent-Team path.
- **Shared scatter vectors and barriers** stay in `TeamLease`, owned by tcontract-exec (D2, D7).
- **No allocation on a warm call.** Repeated prepared execution creates no `WorkerSlot` and grows nothing.

## 8. tenferro (tensor4all/tenferro-rs#2900)

- **Helper.** `CpuEngine::per_numa_node(options) -> Result<Vec<(NodeKey, CpuEngine)>>`.
  - It builds one engine per node from `Topology::nodes()` and `PoolBuilder::cpus`.
  - Engines may have unequal widths.
  - It fails as a whole, naming unclassified CPUs.
- **Work distribution.** Spreading work across the engines is the caller's job.
- **Recipe** (documentation):
  - the in-process route above (D8);
  - the per-rank route: `numactl --cpunodebind=N --membind=N`, one rank per node through tenferro-mpi;
  - for a B engine: `numactl --interleave=all` for large shared data.
- **Unchanged.** `BufferPool` stays engine-owned and unchanged in v1.

## 9. Acceptance without a multi-node host

Every item below runs on one host with injected topologies and a recording test fork. Multi-node timing is deferred.

- **threadteam:**
  - the `Topology` read from captured sysfs trees: a Xeon with one L3 per socket, a Xeon with SNC2, and an EPYC with NPS1 and 8-core CCXs;
  - the domain map (section 3.3) for `Spread`, `Close` and `Auto` at widths 1, node size, node size + 1 and full;
  - the #88 acceptance tests.
- **Workspace:**
  - zero allocations and zero extra dispatches on a warm call;
  - a grow phase on a cold call only;
  - each slot written first by its own participant, and each panel by its own domain's members, checked by recording thread ids against entries;
  - `ExceedsCap` and `Alloc` returned before consumer code, with the output unchanged;
  - nested children disjoint from live parents;
  - the cap formula on injected topologies.
- **Kernels:**
  - results bit-for-bit for one domain;
  - two domains under a recording fork write only their own panel;
  - the size query is shape-dependent;
  - no allocation.
- **colmat-next:**
  - exact `ScratchReq` sizes, alignment included;
  - numerical equivalence across the serial, caller-backed and team routes;
  - unequal tiles, and more tiles than participants.

## 10. Statements this page replaces

| earlier statement | where | now |
| --- | --- | --- |
| Team owns shared storage; cross-node shared storage on the leader's node | #169 first record, #79, #103 (2026-12-03 14:07) | driver owns it (D2); withdrawn in the #169 revision |
| Team cap of a fixed 100 MiB | #169 revision, #103 revision | topology-derived default with a 100 MiB floor (D9, decided 2026-12-04) |
| GEMM scratch has two classes, `shared` and `per_member` | #169 revision, #79 revision | three classes with `per_domain` (D4) |
| Kernels receive domains as contiguous participant-index ranges | t4a-private-gemm-x86#37, t4a-gemm#31 | a per-participant map (D6) |
| #88's default change belongs to a later B stage | discussion of 2026-12-04 | #88 is in v1 in full (D5) |
| Slots are allocated by the member through the process allocator | explainer section 4 | fresh OS pages (section 4.1), so that the first write decides placement |
