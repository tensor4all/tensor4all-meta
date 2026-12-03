# Where working memory lives, with figures

This is a walkthrough of [numa-and-workspace-ownership.md](./numa-and-workspace-ownership.md) and of the
[revised v1 scope](https://github.com/tensor4all/tensor4all-meta/issues/169#issuecomment-7381093056) recorded on
tensor4all/tensor4all-meta#169. Those hold the decisions. This page explains them with pictures, for a
reader who has not followed the discussion. Nothing described here is implemented yet.

Regenerate the figures with `python3 docs/design/figures/make_numa_figures.py`.

## 1. Why the place of a page matters

On a machine with several sockets, each socket has its own memory controller and its own DRAM. Together
they form a **NUMA node**. A core reads its own node's DRAM directly. Reading another node's DRAM goes
over the socket interconnect, with lower bandwidth and higher latency.

![malloc reserves addresses; the first write places the page on the writer's node](figures/numa_first_touch.svg)

The operating system decides where a page lives at the moment it is **first written** ("first touch"),
not when `malloc` returns. A page stays where it was first written: reusing a buffer reuses its old
placement.

So the question "which node is this buffer on?" becomes "which thread wrote it first?". The design is
mostly about making sure the right thread is the first writer.

On the 4-node Xeon measured in tensor4all/threadteam-rs#84 and #101, getting this wrong costs 2–4× on
small sections and up to 4–6.7× on a full-width GEMM ([section 2.1](./numa-and-workspace-ownership.md)).

## 2. Caches, L3 and the DRAM home

![First touch fixes the DRAM home; caches hold copies of lines from any home](figures/numa_cache_hierarchy.svg)

First touch decides one thing only: **which node's DRAM is the home of a page**. Caches are not placed.
L1, L2 and L3 hold copies of the 64-byte lines a core has used, whatever node those lines' home is on.
A core on socket 0 that reads page P (home: node 1) misses, fetches the lines over the interconnect, and
then keeps copies in its own L2 and its socket's L3. While those copies stay, the home is not consulted.
The home is paid for each time lines must come from DRAM:

- the first fill;
- after an eviction (another operation used the cache in between, or the data did not fit);
- on every pass over data larger than the caches;
- when a dirty line is evicted, because it is written back to its home.

So whether placement matters depends on **how big the data is relative to the caches**:

| data | size | where it is during the computation | does the DRAM home matter? |
| --- | --- | --- | --- |
| member scratch: packed A, accumulator tile, staging | fits L1/L2 | the member's private L2 | **little in steady state**. It matters for the first fill, for refills when other work evicted the lines between calls, and for dirty write-backs |
| shared panel: packed B | fits L3 | the L3 of each socket that reads it | at the first fill. If readers sit on several sockets, each socket fetches and keeps its own copy |
| work matrices, tensors | larger than L3 | streamed from DRAM on every pass | **yes, on every pass**. This is where a remote home costs bandwidth |

That is why the design cares most about the large, shared data (section 6 below), and why member
scratch is keyed by node mainly because it is cheap to get right, not because L2-resident buffers are
hot spots. The cost of a remote home for L2-resident scratch has not been measured.

**An L3 domain is not always a NUMA node.**

![On Xeon a node has one L3; on EPYC a node has several L3 domains](figures/numa_l3_domains.svg)

- **Xeon without Sub-NUMA Clustering:** one socket is one NUMA node with one L3. The DRAM unit and the
  cache-sharing unit coincide.
- **EPYC with NPS1:** one socket is one NUMA node, but L3 is shared only within a CCX of about 8 cores.
  All cores have the same DRAM home, yet two members on different CCXs do not share an L3: a packed B
  read by both is fetched into each CCX's L3 separately.
- **SNC on Xeon, NPS2/NPS4 on EPYC:** one socket is split into several NUMA nodes, so a "node" is
  smaller than a socket.

The DRAM home follows the **node**. Cache sharing follows the **L3 domain**. threadteam-rs#88 proposes reading both
from sysfs; which of them a shared panel should be keyed by is open question 1 of the design.

**What this means for one engine per node (A).** All members run on one node, so every first touch
by a member lands on that node. The per-node arena degenerates to one arena, and member scratch is
local without any NUMA logic. Placement still needs care in three cases:

- **Data written outside the engine.** An input tensor first written by a thread on another node has
  its home there. Every pass over it is remote.
- **A node smaller than the engine** (SNC, NPS2/4). If the engine's CPU set is a socket but the socket
  is two nodes, the engine is really B.
- **Several L3 domains in one node** (EPYC). DRAM is local, but members on different CCXs share no L3.
  That is a cache-locality question, not a first-touch one.

## 3. Three kinds of memory, three owners

A numerical call touches three kinds of memory. Each has exactly one owner.

![Tensors, shared work memory and member scratch, with their owners](figures/numa_owners.svg)

| kind | example | owner | in the Team budget? |
| --- | --- | --- | --- |
| **tensors** | the matrix you pass in, the result you get back | the caller, or the tenferro engine through `BufferPool` | no |
| **shared work memory** | `eigh`'s work matrix, LAPACK's `WORK`, a packed B panel read by all members | the **numerical driver**: colmat-next's driver, tcontract-exec's `TeamLease` | no |
| **member scratch** | packed A, an accumulator tile, row-major staging for one participant | **threadteam's `Team`** | yes (100 MiB default) |

Two consequences:

- **A large work matrix never fails because of the Team budget.** A 256 MiB `eigh` work matrix belongs
  to the driver and costs the Team nothing.
- **threadteam owns only what is per participant.** That is the memory whose right place depends on
  where a member is pinned, and threadteam is the component that pins members.

## 4. How member scratch is allocated

![The Team keeps one arena per node; each member grows its own slot](figures/numa_member_scratch.svg)

The `Team` keeps one **arena per NUMA node**. Each arena has one **slot per member position** on that
node, and each slot is a grow-only, aligned, uninitialised buffer.

The steps:

1. **The root sums the request.** When an operation starts, the leader knows how many participants
   there are and how many bytes each one needs (`per_member` from the plan). It checks the total
   against the Team's cap. It does not allocate anything for the workers.
2. **Each member grows its own slot.** After it is pinned, on its own thread, a member looks up the
   arena of its node, takes its slot, and grows it if it is too small. The leader does the same for
   its own slot.
3. **The member writes its slot first.** There is no page sweep. The first useful write of the kernel
   is the first touch, and it happens on the member's node.
4. **Later calls reuse the slot.** A grow-only buffer that is already big enough is handed out as it
   is, so a warm call allocates nothing.

Why the leader must not allocate for the workers: `malloc` serves small and medium requests from the
calling thread's heap arena. glibc moves to fresh `mmap` pages only above a threshold that rises up to
32 MiB. A buffer the leader allocates may therefore be made of pages the leader has already touched,
on the leader's node. The member's first write would not move them.

Why per node and not per thread: threadteam re-pins workers at each root scope, and an idle worker can
serve the next pool. A buffer tied to a thread could outlive the node it was placed on. A buffer tied
to a node never moves.

Even with this rule, threadteam makes **no promise about pages recycled by the allocator**. A member's
own heap arena can hand back a page it touched while pinned elsewhere. What the design guarantees is
the ownership and the order of writes, not the physical residency.

## 5. One call, cold and warm

![First call reserves and grows; a warm call checks metadata and reuses](figures/numa_call_timeline.svg)

- **plan.** A colmat-next primitive (GEMM, GEMMT, TRSM, POTRF) reports two sizes for one invocation:
  `shared`, once per invocation, and `per_member`, once per participant including the leader. The
  query knows nothing about the topology.
- **reserve (first call).**
  - The driver carves `shared` from its own stack.
  - The Team checks `per_member × participants` against its cap.
  - If the request alone exceeds the cap, the call fails and reports the configured, retained and
    required bytes.
  - If idle buffers are in the way, the Team clears unused storage and retries once.
  - There is no LRU and no per-buffer eviction.
- **entry check (warm call).** The leader compares size, alignment and the current placement against
  the metadata recorded when the slots were reserved. It does this at entry, without an extra round
  trip to the members, so a warm call costs no extra dispatch.
- **fork and compute.** Members receive disjoint slices of their own slots. The numerical loop
  allocates nothing.
- **Failure happens before output.** Not enough scratch, an allocation failure, or a placement that
  differs from the reservation stops the call before the output is modified.

On the serial route, and on routes where the caller supplies the memory, the caller gives both classes
from its own stack. The sizes are the same.

## 6. Shared work memory when the team spans nodes

![Under A everything is local; under B the shared matrix has no single right node](figures/numa_shared_ab.svg)

- **A: the team stays on one node (tenferro's default).** Every member, every slot and the driver's
  shared matrix are on the same node. No NUMA logic runs. Member scratch is one arena.
- **B: one team spans nodes (supported under the conditions of section 6 of the design).** Member
  scratch is still local, because each member writes its own slot. The shared matrix is read by members
  on every node, so no single node is right for it.
  - The initial recipe is to interleave its pages (`numactl --interleave`), as MKL users do.
  - A driver may also supply separate shared buffers for operations running on different nodes.
  - Node-aware reuse or per-socket packing is decided only after measurement on a multi-node host.

## 7. Nested and concurrent work

When a driver runs two child operations at once on disjoint parts of the team, for example two
factorizations side by side:

- each child is its own invocation, with its own `shared` region from the driver and its own
  `per_member` slices;
- the children's member slices are disjoint, and a parent's live scratch stays untouched while the
  children run;
- tlinalg, which runs several factorizations at once, keeps its current caller-buffer scheme until it
  moves to colmat-next.

## 8. What this does not do

- No page sweeps, and no zero-fill of scratch that is written before it is read.
- No replication of shared data, and no per-socket packed B in v1.
- No promise of physical residency. The OS memory policy (for example `numactl`) still applies.
- `t4a-gemm`'s thread-local packing buffer used by the allocating GEMM entry stays a documented
  exception, moved later outside colmat-next-rs#79.
- No speed claim. Every number above comes from the measurements cited in the design document; this
  scheme itself has not been measured.

## Where each piece is tracked

| piece | issue |
| --- | --- |
| member scratch in `Team`, cap, `clear`, stats | tensor4all/threadteam-rs#103 |
| explicit CPU sets and the node → CPUs query, for one engine per node | tensor4all/threadteam-rs#76 |
| per-region placement (`[Auto, Close]`) | tensor4all/threadteam-rs#88 |
| `shared` and `per_member` sizes in four colmat-next primitives | tensor4all/colmat-next-rs#79 |
| the whole question | tensor4all/tensor4all-meta#169 |
