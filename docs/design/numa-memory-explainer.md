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
| domain panel: GEMM's packed B | fits L3 | the L3 of the domain that packed it | at the first fill. One panel per L3 domain keeps it local (section 4) |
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

## 3. Four kinds of memory, three owners

A numerical call touches four kinds of memory. Each has exactly one owner.

![Tensors, shared work memory, domain panels and member scratch, with their owners](figures/numa_owners.svg)

| kind | example | owner | in the Team budget? |
| --- | --- | --- | --- |
| **tensors** | the matrix you pass in, the result you get back | the caller, or the tenferro engine through `BufferPool` | no |
| **shared work memory** | `eigh`'s work matrix, LAPACK's `WORK`, a packed B panel read by all members | the **numerical driver**: colmat-next's driver, tcontract-exec's `TeamLease` | no |
| **domain panel** | GEMM's packed B, shared by the members of one L3 domain | **threadteam's `Team`**, one per L3 domain per invocation | yes |
| **member scratch** | the packed A block, an accumulator tile, row-major staging for one participant | **threadteam's `Team`** | yes (100 MiB default, panels included) |

Two consequences:

- **A large work matrix never fails because of the Team budget.** A 256 MiB `eigh` work matrix belongs
  to the driver and costs the Team nothing.
- **threadteam owns only what follows placement:** per participant, or per L3 domain. That is the
  memory whose right place depends on where members are pinned, and threadteam is the component that
  pins them.

## 4. How the Team's memory is allocated

![The Team keeps one arena per node: a slot per member and a panel per L3 domain](figures/numa_member_scratch.svg)

The `Team` keeps one **arena per NUMA node**. Each arena has one **slot per member position** on that
node and one **panel per L3 domain** in that node. Both are grow-only, aligned, uninitialised buffers.
A slot holds what one member alone uses: the packed A block and accumulator tile of a GEMM, TRSM's
staged right-hand side, a Cholesky or LU leaf staged in another layout, and tcontract-exec's packed A,
tile and scatter indices. Within one call the kernel cuts it into these pieces with a `MemStack`.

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

The v1 specification ([numa-workspace-v1.md](./numa-workspace-v1.md), section 4.1) goes one step further: slots and panels
are fresh pages from the OS (`mmap`), not from `malloc`, so the first write always decides the placement.

Even with this rule, threadteam makes **no promise about pages recycled by the allocator**. A member's
own heap arena can hand back a page it touched while pinned elsewhere. What the design guarantees is
the ownership and the order of writes, not the physical residency.

### Why GEMM's packed B is shared per L3 domain

A blocked GEMM packs two operands: a block of A that fits a core's L2, and a panel of B that fits L3.
Every member uses its own A block, but all members of a domain read the same B panel. BLIS therefore
packs B once per L3 and lets the members of that L3 share it.

Today colmat-next splits the output into one tile per member and runs a single-threaded GEMM on each,
so every member packs its own B. On x86-64, `t4a-private-gemm-x86` 0.1.30 sizes that request at one L3
for A plus one L3 for B per call, whatever the shape (`pack_pages`). A 24-member team retains
24 × 2 × L3 of scratch, gigabytes on a Xeon of the 9242 class, and the 24 copies of B fight over the one
L3 they share.

The decision (design document, section 5.1):

- **One panel per L3 domain.** The domain's members pack it together, each packing a slice, and a
  barrier publishes it. Each member then packs its own A block into its slot and computes its share.
- **First writes land locally.** The panel's pages are first written by the members that pack it, so
  they land on the domain's node. A domain is cut at node boundaries, so the panel is always local to
  its readers.
- **Shapes.** Under A on a Xeon, one domain is the whole team. On EPYC there is one per CCX. Under B
  there is at least one per socket, which is BLIS's split across sockets.
- **Precedents.** tcontract-exec already shares one packed B per team (`TeamSet`), and
  `t4a-private-gemm-x86` already packs cooperatively inside its own threaded `gemm`
  (`millikernel_par`). What is missing is an entry that a team's members can drive with the shared
  panel passed in.
- **Until then,** the x86 path stays on its allocating entry, the documented exception: its
  per-member request cannot fit the cap.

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
  - Node-aware reuse of large shared data is decided only after measurement on a multi-node host.
    GEMM's packed B is already handled by the per-domain panel.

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
- No replication of large shared data. GEMM's packed B is shared per L3 domain (section 4), not
  copied per member.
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
| GEMM's packed B per L3 domain: team-driven entries in `t4a-private-gemm-x86` and `t4a-gemm`, cooperative packing in colmat-next and tcontract-exec | tensor4all/t4a-private-gemm-x86#37, tensor4all/t4a-gemm#31 |
| the whole question | tensor4all/tensor4all-meta#169 |
