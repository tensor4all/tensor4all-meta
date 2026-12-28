# MACE and CCSD in tenferro-examples

**Roadmap · MACE first · Both examples are planned.**

We plan to add two runnable examples to the existing
[tenferro-examples workspace](https://github.com/tensor4all/tenferro-examples/tree/main/examples).
Start with energy and forces in `examples/mace/`, extend that model to training
on force labels, then build a memory-bounded coupled cluster calculation in
`examples/ccsd/`. **Quenloy is on hold.** This plan requires no separate
repository, framework, website or release cycle.

## Why share the kernels?

**We expect explicit differentiation to become increasingly important in
scientific computing. Our priority is to make optimized forward and derivative
kernels easy to combine in tenferro and the libraries beneath it.**

A scientist who knows how to compute a force should be able to write down
the sequence of derivative operations and call fast kernels for each step.
Finding an efficient layout, vectorizing the inner loops and tuning parallel
reductions across machines takes substantial work. Few users want to repeat
that work for every model. Library maintainers can do it once for a family
of operations and share the benefit across applications.

![AD for exploration and explicit derivatives for stable computations share a kernel library](figures/examples_strategy.svg)

*Figure 1. The application chooses how to connect derivatives. The library
owns the performance of each operation.*

**Automatic differentiation (AD) remains valuable during trial and error.**
When the model, loss or equations change daily, AD lets researchers test an
idea without revising the reverse pass after every edit. Once a calculation
stabilizes, they can express its derivatives explicitly where that gives
useful control over intermediate values, memory traffic or recomputation.
They can keep AD around the parts still changing. Both paths should use the
same optimized operations.

### What the two examples should demonstrate

The first test is a MACE machine-learned interatomic potential (MLIP). Can an application author build a fast,
explicit force calculation **without writing a new low-level kernel**?
The performance target is to beat both PyTorch and JAX at matched accuracy
on energy-and-force inference and, separately, training on force labels.

For example, a MACE author should be able to call a sparse tensor product,
apply its reverse operation, and pass the resulting radial-weight gradient
to the radial network. The library handles sparse traversal and parallel
accumulation. Changing the radial network should leave the sparse kernel
untouched. If this requires copying private kernel code into the example, the
library still lacks a reusable operation or a suitable interface.

Each example will contain its model or equations, input fixtures, correctness
checks and benchmark instructions. Reusable optimizations belong in the libraries
that execute them. This roadmap covers two workloads. MACE exercises
sparse, geometry-dependent operations. Coupled cluster with singles and
doubles (CCSD) tests dense contractions under a memory limit. A general ML
framework, model catalogue and new differentiation API are outside this plan.

## From a working example to a custom implementation

AI assistance makes it cheaper to rewrite an algorithm for a particular
problem. A working implementation is still the quickest way to find out
whether the existing solution is good enough. Give users a result they can
measure immediately, then let them replace as little or as much as they need.

Consider a researcher looking for an SVD that uses the Ozaki scheme for
matrix products. They might first run a Rust implementation on their own
matrices and check accuracy and time. If the result falls short, they might
adjust the splitting strategy, substitute their own GEMM, or rewrite the
factorization while keeping the tuned matrix products. The same residual
and orthogonality checks should follow them through every change. This is
a design analogy. The roadmap still covers only MACE and CCSD.

| How a user starts | MACE | CCSD |
| --- | --- | --- |
| Run the complete example | Load weights and reproduce energy and forces on a supplied structure. | Reproduce one amplitude update from supplied integrals and amplitudes. |
| Replace one component | Swap the radial network and its derivative while keeping the sparse CG kernel. | Change the tile schedule to fit a smaller memory budget while keeping GEMM. |
| Write an independent application | Call the forward and reverse CG kernels from a different interaction loop. | Call the packing and matrix kernels from a different contraction schedule. |

Keep the reference source short enough to follow from an equation to a
kernel call. Document the shapes, conventions and derivative inputs at that
call. Provide fixtures and checks that can run outside the original driver.
A researcher or coding agent can then change one component and test it in
isolation. Add a configuration option only when it simplifies a recurring
change. A clear example that calls public operations directly may be enough.

**If researchers replace the entire example and keep the underlying
kernels, we consider that a success.** Tuning kernels across machines, validating
numerical accuracy and maintaining regression cases are investments that
many independent applications can share.

## How the examples fit into the workspace

Follow the [existing contribution steps](https://github.com/tensor4all/tenferro-examples#adding-an-example).
Each example gets its own Cargo package, README, entry in the repository
index and short CPU run in the shared CI workflow. A reader should be able
to verify a small calculation before downloading model weights or setting
up comparison frameworks.

| Planned directory | Short run for CI | Full experiment, run separately |
| --- | --- | --- |
| `examples/mace/` | Start with a tiny fixed graph and check the message and gradients of all three inputs. Add energy and force checks in P1 and one parameter update in P2. | Run matched inference and training comparisons against PyTorch and JAX. |
| `examples/ccsd/` | Compare a tiled contraction with a dense result, then check one amplitude update against a small frozen fixture. | Compare convergence and memory use with PySCF and test residual derivatives. |

Follow [indexed-matvec](https://github.com/tensor4all/tenferro-examples/tree/main/examples/indexed-matvec)
for comparing alternative implementations and
[small-tn-ad](https://github.com/tensor4all/tenferro-examples/tree/main/examples/small-tn-ad)
for separating first-run and steady-state costs. Reuse
[sciml-kit](https://github.com/tensor4all/tenferro-examples/tree/main/crates/sciml-kit)
where its parameter or optimizer code fits. Keep the scientific equations
and tenferro calls visible in each example.

### From kernel experiments to runnable examples

Use the [workspace's released tenferro dependencies](https://github.com/tensor4all/tenferro-examples/blob/main/Cargo.toml).
If an example needs an unreleased tenferro API, keep that work on a branch
until the release. The separate upstream-main workflow checks compatibility
with ongoing development.

For MACE, first exercise the sparse forward and reverse paths in
[strided-rs](https://github.com/tensor4all/strided-rs/issues/626). At the
initial survey, `strided-multilinear` was unpublished. Pin it and
`strided-basic` to the same revision for those kernel experiments. Before
merging the full MACE example, verify that its dependencies build together
in the workspace and that the short run works from a clean checkout without
a sibling llmlip.rs repository. Record the versions used in the comparison.

For CCSD, use the [planned tcontract example](https://github.com/tensor4all/tcontract-rs/issues/289)
to check individual tiles. The scientific example adds integral conventions,
amplitude updates and convergence checks. Keep low-level kernel tests in
their owning repositories.

## Milestones

| Priority | Workload | Evidence required to finish |
| --- | --- | --- |
| P0 | MACE reference | Matched weights, frozen layer inputs, numerical tolerances and a benchmark protocol for PyTorch and JAX |
| P1 | MACE inference | An explicit force calculation built from shared kernels, verified in two callers and timed end to end |
| P2 | MACE training | A change from energy to force loss, verified mixed derivatives, time to target accuracy and a record of which kernels needed changes |
| P3 | CCSD | A memory-bounded contraction, amplitude updates and convergence checked against PySCF, then a residual derivative comparison |

**Finish P0–P2 before starting CCSD.** An independent reader should be able
to reproduce both MACE comparisons, see which approach we would keep and
trace performance problems to the responsible library. Publish losses and
unmet targets too. A speedup is a research goal, not a prerequisite for
reporting a completed experiment.

## P0 — Fix the MACE model and the comparison

Start with **MACE-MP-0b3 medium** for inference. Build the MACE model from
tenferro tensors, linear maps and activations. Use
[strided-multilinear](https://github.com/tensor4all/strided-rs/tree/eca7fca5984b56d49d7ed3c7f1d4d473d46450b8/strided-multilinear)
for sparse Clebsch–Gordan (CG) coupling from the first full model.
A small generic implementation suffices for independent checks.

![MACE forward and reverse passes through the sparse message kernel](figures/examples_mace.svg)

*Figure 2. One interaction inside the full model. Read the upper row from
left to right and follow the derivatives back along the lower row. The
radial weights depend on coordinates, so dropping their derivative changes
the forces.*

Construct the neighbor list from species, coordinates R and periodic cell
information. Apply the cutoff and radial basis before the radial network.
For each edge, combine the sender's features x, spherical harmonics Y and
radial network output W. Feed the aggregated messages through the symmetric
contraction, linear maps and residual connections. Sum atomic contributions
with the appropriate reference energies to obtain E. Compute forces as
**F = −∂E/∂R**, including dependencies through previous interactions.

### Why start with the second interaction?

The 23 December 2026 handover, *Integrating strided-multilinear into llmlip.rs*,
covers [llmlip.rs at 6bfb0418](https://github.com/mizukami-group/llmlip.rs/tree/6bfb0418cc5aba0a13416fd783994fa82552cc34)
and strided-rs at `7cf0f8cc`. These are historical observations.

| Measurement | Reported result | Implication |
| --- | --- | --- |
| Silicon, f32, one CPU thread, [profile](https://github.com/tensor4all/tenferro-rs/issues/2412) | The second interaction (`layer1`) spent about 49% of total time in forward and reverse messaging. Symmetric contraction accounted for about 34%. | Optimize both directions and profile the full model again. |
| M2, synthetic forward pass, 128 atoms and 5,888 edges | Median fell from 44.88 to 14.35 ms. Maximum absolute difference was 1.91 × 10⁻⁶. | This measures one prototype operation. Whole-model force accuracy remains open. |
| [Comparison harness](https://github.com/tensor4all/strided-rs/tree/eca7fca5984b56d49d7ed3c7f1d4d473d46450b8/benchmarks/strided-491-mace-ab), 1,024 Si atoms, f32, one thread | Forward and reverse time ratios (strided / llmlip) were 0.33 and 0.66 on M5 Max, 0.33 and 0.51 on Ryzen AI MAX+ 395. | The projected 1.15× overall speedup for forward changes alone and 1.3× including reverse remain estimates. The four-thread harness uses a different reverse path from the model. |

### Baselines and acceptance criteria

Use [ACEsuit/mace](https://github.com/ACEsuit/mace) for PyTorch and first
try converted weights with JIT in [ACEsuit/mace-jax](https://github.com/ACEsuit/mace-jax).
Record standard and recommended optimized paths, flags, versions and missing
features. Compare against the fastest validated configuration for each.
Check species order, cutoff, atomic energy offsets, output head, harmonics,
CG conventions, units and periodic images. Use the
[.e3rs conversion notes](https://github.com/shinaoka/llmlip.rs/issues/1)
for the llmlip.rs cross-check. If conversion fails parity, mark the comparison
unavailable. A smaller common model gets its own results.

For f64, adopt provisional absolute tolerances against the reference MACE
model of 10⁻⁵ eV per molecule and 2 × 10⁻⁵ eV per periodic structure for total
energy, and 5 × 10⁻⁵ eV/Å for the largest force-component error. Set and
publish f32 limits against f64 in P0 before timing. Check translation and
rotation invariance of energy, rotation covariance of forces and directional
finite differences away from neighbor-list discontinuities.

| Test | Controlled inputs | Primary measurement |
| --- | --- | --- |
| Inference | Periodic Si, 128 and 1,024 atoms separately, f32, one CPU thread, consecutive frames including neighbor rebuilds | Median steady-state time from coordinates, cell and species through neighbor updates to energy and forces |
| Diagnostics | Repeat with four threads and f64, add molecules and multi-element crystals, then freeze the graph to isolate model cost | p95, time per atom and edge, layer breakdown, peak memory and recompilations |
| Training | Small CPU MACE, same labeled structures, splits, initialization, batch order, optimizer and loss weights | Elapsed time until validation MAE meets both the energy-per-atom and force-component targets |

**Proposed win criterion.** Preselect the Rust implementation and validation targets.
For each primary case require a time ratio of **0.90 or less against each
baseline**, with the upper limit of a 95% confidence interval below 1 for
each ratio. Use independent runs and paired training seeds. Record failures
to reach either target within the budget. Keep cold startup, compilation,
warm-up and steady execution separate. Synchronize pending work before
stopping timers and match hardware, precision, thread budgets and input
residency. Report transfers and padding where required.

## P1 — Verify the kernels in two independent callers

Propose a collaboration with the Mizukami group around a
[single-layer comparison](https://github.com/shinaoka/llmlip.rs/issues/1#issuecomment-6599079830).
Roles and adoption remain open. Preserve the
[existing library boundary](https://github.com/tensor4all/tenferro-rs/issues/2412#issuecomment-6719358389).
llmlip.rs can call the kernels directly without depending on tenferro.
The MACE example will combine the same kernels with tenferro.

Ask the group to help select representative structures, reference weights,
layout conventions and realistic parallel paths. The tensor4all side would
supply execution plans, kernels, derivative checks and the benchmark model.
Start with shareable Si and synthetic fixtures. For both Si sizes, freeze
one layer's inputs and the same output cotangent. Compare every receiver's
output and gradients for x, Y and W across the handwritten llmlip.rs reverse
pass, automatic differentiation (AD) of primitive operations, and the
specialized kernel. Review numerical agreement together before comparing
full-model timings. Adoption and joint publication are separate decisions.

| Order | Kernel work | Check in the real model |
| --- | --- | --- |
| K1 | Fuse sender gather, sparse CG coupling and receiver accumulation in `layer1`. Start with 128 channels and 86 nonzero paths per channel. Keep both configurable. | Read strided features directly, avoid materializing all edge messages and charge for output reordering. Start with one thread and f32. |
| K2 | Compute all three input gradients in one traversal. Accumulate x gradients by sender. | Compare [split and fused reverse kernels](https://github.com/tensor4all/strided-rs/blob/eca7fca5984b56d49d7ed3c7f1d4d473d46450b8/benchmarks/strided-491-mace-ab/src/cg.rs). Trace W through the radial network and distances to forces. |
| K3 | Reuse the CG plan and scratch space. Refresh sender and receiver `RunIndex` when edges or their ordering change. | Separate plan construction from index updates. Count allocations and recompilations. At four threads compare with the actual tiled W-gradient path feeding the radial network. Avoid nested parallelism. |
| K4 | Specialize forward and reverse symmetric contraction if the new profile warrants it. Rerank `layer0`, harmonics and radial basis afterward. | Repeat accuracy and performance tests in f64. Move symmetric contraction earlier if it dominates at higher thread counts. |

The handover's section 8 suggests **20% less median time in the target
region and 10% less total energy-and-force time** against the existing
llmlip.rs path. Where a local gain disappears, inspect copies, allocations
and thread scheduling and retain the faster validated path. These thresholds
govern kernel adoption. The external PyTorch and JAX comparisons stand alone.

## P2 — Train on forces

A correct force calculation is only the first test. A force loss depends on
how **Fθ = −∂Eθ/∂R** changes with model parameters θ. That requires mixed
coordinate–parameter derivatives. Compute their action on the loss gradient
without forming a dense Hessian.

1. Reuse P1 components in a small MACE model. Compare all parameter gradients
   against PyTorch and JAX for energy alone, forces alone and a weighted sum.
   Check random directions independently by finite differences on small systems.
2. Supply mixed derivative rules or compose Jacobian–vector products (JVPs)
   and vector–Jacobian products (VJPs) for CG coupling and symmetric contraction.
   Identify any fallback to general AD as a hybrid path.
3. Fix atomic energy references, atom-count normalization, force reduction,
   loss weights and frozen layers. Compare one update, validation errors over
   multiple steps and the next update after resuming from a checkpoint.
4. Measure energy evaluation, force evaluation, backpropagation from the force
   loss and the optimizer separately. Report step time and peak memory as well
   as time to target. Test the trade-off between saving and recomputing values.

## A, B and C — What does it cost to change a model?

Use these experiments to decide which operations deserve library investment
and where users benefit from switching to explicit derivatives. Track the
cost of changing an application separately from the cost of tuning its
kernels. AI assistance may reduce the work of writing an explicit chain
rule. Its effect on review and maintenance is an empirical question.

![Three derivative implementations with shared kernels in B and C](figures/examples_abc.svg)

*Figure 3. B and C share the same local mathematics. Their first comparison
isolates how the chain rule is applied. A supplies a reference on small cases.*

| Path | How derivatives are built | What we learn |
| --- | --- | --- |
| A — General operations | Express the computation in tensor primitives and let tenferro AD differentiate it. | Cost and flexibility of the simplest reference |
| B — Custom rules with AD | Write local JVPs and VJPs for specialized kernels. Let AD connect them across operations. | Value of automatic composition when the expensive mathematics is already specialized |
| C — Explicit derivatives | Write the sequence of calls to shared forward and derivative kernels explicitly, by hand or with AI assistance. The selected path runs without general AD. | Cost of owning the chain rule, execution order, buffer reuse, fusion and recomputation in source |

**First compare equivalent work.** Use a single MACE layer, the small
training model and eventually a small CCSD residual. Match inputs, outputs,
differentiation variables and accuracy. A versus B changes both the kernels
and the local rules, so this difference cannot isolate AD overhead. For B
versus C, hold kernels, local rules, layouts, intermediate storage, operation
order and thread count fixed wherever possible. Document unavoidable differences.

**Then compare optimized versions.** Allow C to fuse operations, reorder
execution, reuse storage and recompute intermediates. Compare with the best
validated B, including optimizations available to its execution engine.
Report this gain separately from the controlled composition comparison.

| Cost | What to record for each path |
| --- | --- |
| Execution | Numerical errors first, then cold and steady timings, median, p95, peak memory, allocations, bytes copied and saved intermediate storage |
| Initial development | Human design, debugging and review time, agent wall time, model and tool versions, tokens, retries, failed attempts and shared kernel work |
| Maintenance | Time to restore correctness and performance, changed components, regressions, regeneration and review effort |

Allow AI assistance for all paths with the same specification, fixtures,
validators, component access and budget. Record trial order and knowledge
reused from earlier attempts. Charge shared work once and show it separately.
For each workload, time the first verified run of the unchanged example.
Then [replace one component](#from-a-working-example-to-a-custom-implementation) and check it against an
independent reference for the modified calculation. Record which public
operations and tests carried over, any private code copied, and whether
the new driver can run outside the examples workspace. For MACE, use the two P1 callers
to check independent reuse before introducing any new abstraction.

After the first measurements, change channel counts and CG paths, then add
the force loss to the energy-only case. For CCSD, change integral storage
and the scratch-memory budget.

Report two perspectives. For an application author starting with the
published kernels, count the time to try a new equation, verify it and
reach the performance target. For library maintainers, count the work to
build, tune and support each kernel across hardware. Record how many callers
reuse it unchanged and where a caller still needs custom low-level code.
An optimization that is too costly for one application may pay off across
many users.

For each expected run count and change frequency, compare initial cost plus
maintenance per change and execution per run. Keep raw units and state any
prices used to combine them. Choose C where savings survive the change
tests. Keep B where automatic composition reduces total effort, and A where
specialization has little payoff. Make the decision per operation.

## P3 — Test the conclusions on CCSD

Start with closed-shell molecular CCSD in real f64. Freeze molecular-orbital
integrals, orbital energies and starting amplitudes from
[PySCF v2.15.1](https://github.com/pyscf/pyscf/blob/v2.15.1/pyscf/cc/ccsd.py#L44-L280).
Exclude SCF and integral generation from timing. Record basis, frozen orbitals,
index order, amplitude symmetry, DIIS settings and convergence criteria.

### P3a — Four virtual indices under a memory limit

Compare a dense `ijcd,acbd->ijab` reference with a hand-written blocked
contraction built on tenferro. Follow PySCF's
[symmetry-aware contraction](https://github.com/pyscf/pyscf/blob/v2.15.1/pyscf/cc/ccsd.py#L473-L607)
and [integral unpacking](https://github.com/pyscf/pyscf/blob/v2.15.1/pyscf/lib/cc/ccsd_pack.c#L140-L175)
as design references. Expand only the current integral tile, arrange its
indices for GEMM, multiply by the corresponding amplitude block and accumulate
into the output. Reuse scratch storage within the stated budget.
Check every output on small cases. Measure integral reads, unpacking and
transposition, GEMM, accumulation and peak memory separately.

### P3b — One update and a converged solution

Keep the contraction order and blocking policy visible in `examples/ccsd/`. Call
shared unpacking, packing and matrix multiplication kernels. Changing the
memory limit should change the tile schedule without requiring a new GEMM
implementation. Compare one
update from identical T₁ and T₂, then iterate with DIIS. Check amplitudes,
correlation energy and residual norms against PySCF. Report time per
iteration, iteration count and total time to convergence.

### P3c — Derivatives of a fixed residual

Evaluate the same residual R(T) in A, B and C. Use independent amplitude
coordinates or an explicitly weighted inner product consistent with packed
symmetry. For fixed v and u, verify Jv by directional finite differences and
check **⟨u, Jv⟩ = ⟨Jᵀu, v⟩**. Repeat the cost and change tests above.

Derivatives of a converged solution are a separate experiment. If pursued,
check the adjoint equations against
[PySCF's Λ solver](https://github.com/pyscf/pyscf/blob/v2.15.1/pyscf/cc/ccsd_lambda.py).
Unrolling iterations and implicit differentiation perform different work.
Keep them out of the P3c composition comparison. Full nuclear gradients
and CCSD(T) are outside scope.

## How a benchmark leads to a library change

For each reusable kernel, document what it computes, accepted layouts,
which inputs its derivative needs, where gradients accumulate and what
scratch storage the caller can reuse. Expose the derivative directly so an
application can call it without recording an AD graph. An optional AD rule
can delegate to that same operation. Verify both uses against an independent
small reference.

1. Profile the full workload. Separate neighbor updates, radial network,
   CG coupling, symmetric contraction, readout and reverse work for MACE.
   Separate unpacking, contraction, amplitude updates and DIIS for CCSD.
   Account for copies and allocations exactly once.
2. Save a minimal reproducer with shapes, strides, edge distributions or
   symmetry, precision, thread count and memory limit. Preserve failing
   numerical inputs before optimizing.
3. Route sparse aggregation to strided-rs, tensor layout and AD execution
   to tenferro-rs, and dense contraction or GEMM to the actual provider,
   such as tcontract or colmat. Keep model choices and validation in the corresponding example.
4. Rerun the kernel, layer or update, and full workload. Publish before
   and after errors, median, p95 and peak memory together. Keep regression
   cases for both improvements and slowdowns. Use distribution builds with
   runtime CPU dispatch. Report machine-specific builds separately.

### Reproducibility and publication

Publish reproduction instructions and result summaries in each example's
README, linked from the tenferro-examples index. Include the mapping from
equations to kernels, input preparation, locked versions, execution settings,
raw errors and timings, A/B/C costs and links to upstream changes and reruns.
Keep upstream-main measurements separate from released-version results.
Respect redistribution terms for weights and partner data.

### Appendix — Evidence available at the initial survey

The 27 December 2026 survey tested each checkout with its own lockfile.
These 163 passing upstream tests and one ignored timing test cover individual
components. They establish neither cross-repository compatibility nor MACE
or CCSD performance.

| Checkout | Test selection | Historical outcome |
| --- | --- | --- |
| [tenferro-rs 0.17.0](https://github.com/tensor4all/tenferro-rs/tree/0d5644ee6a8946db557fee9973aa61b3d8875097) | `cargo test --locked -j 4 -p tenferro-ad --test integration -- nn_composites softmax_semantic_ops kdv_pinn` | 44 passed after deduplication |
| [tenferro-sci-rs 0.18.0](https://github.com/tensor4all/tenferro-sci-rs/tree/2ff8c8eaa5d56c03cb356af95fffabdfa8c38d15/crates) | `cargo test --locked -j 4 -p tenferro-nn --tests` | 16 GELU and 8 XLA lowering tests passed, one timing test ignored |
| [strided-rs 0.19.3](https://github.com/tensor4all/strided-rs/tree/eca7fca5984b56d49d7ed3c7f1d4d473d46450b8) | `cargo test --locked -j 4 -p strided-nn --lib` | 95 passed in strided-nn |

Before changing pins, check the type mismatch reported by
[upstream compatibility CI](https://github.com/tensor4all/tenferro-sci-rs/actions/runs/51990765870)
and the [proposed fix](https://github.com/tensor4all/tenferro-sci-rs/pull/340).
