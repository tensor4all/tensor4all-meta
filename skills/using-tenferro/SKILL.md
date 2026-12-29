---
name: using-tenferro
description: Find and reuse APIs in the resolved tenferro-rs source before implementing Rust tensor operations. Use for downstream implementation, review, debugging and benchmarking of tenferro-* tensor views, einsum and dot_general contractions, Cholesky solves, autodiff, FFTs, CPU parallelism, peak memory, CUDA transfers and numerical validation.
---

# Using tenferro-rs

## Identify the caller's constraints

- Start at the consuming crate. Inspect its manifest, lockfile, enabled features, target and existing imports. Check the resolved crate's public API and tests before choosing a method. API names below are search hints across versions.
- Establish the required shape, axis meanings, scalar type, layout, device, differentiation needs and error behavior. Trace one representative input from initial storage through its last consumer. Preserve the caller's math and public behavior when changing execution strategy.

## Search the resolved source before writing code

Before adding or replacing a tensor operation, follow [API discovery](references/api-discovery.md). Inspect existing caller helpers and read the actual dependency source Cargo selected for this build. Trace a candidate from its public entry point to the relevant backend. Check whether a public operation, a composition of existing operations or a thin adapter covers the task.

Prefer the smallest verified reuse path. Before writing a custom kernel, manual loop, conversion or cache, identify the closest existing API and the specific gap. Distinguish unavailable source, disabled features and unsupported behavior. If performance is the reason for custom code, measure the public path on representative inputs first. Keep independent test oracles independent.

## Choose the operation

Start with the caller's existing API and confirm its storage order before applying layout examples. Preserve derivative recording wherever gradients must flow. A detached fast path can return correct forward values while breaking derivatives. For repeated work outside the derivative path, benchmark a shared engine and direct traits such as `CoreOps` and `LinalgOps` if profiling shows significant setup, recording or copying costs.

Prefer a borrowed view of existing compatible storage. Check strides, lifetime, mutability, device ownership and whether the operation accepts the view. When packing is needed, try writing the producer's output in the final order once. For reusable destinations, verify overwrite versus accumulation semantics and permitted aliasing. Keep separate scratch if a failed operation must leave a published result intact.

Read the relevant notes for the task.

- [Tensor layout and numerical tests](references/numerics.md) for axis order, complex values, solves, gradients or incorrect results.
- [FFT correctness and reuse](references/fft.md) for transform conventions, aliasing, plans and repeated transforms.
- [Peak memory and batching](references/memory.md) for large intermediates, block sizing, concurrent scratch or out-of-memory failures.
- [Performance investigation](references/performance.md) for slow operations, allocation churn, parallelism, or a minimal performance reproducer.
- [CUDA ownership and completion](references/cuda.md) for device storage, asynchronous copies, custom kernels, or synchronization.

## Verify the change

Use the project's test workflow and the same backend and features as the affected caller. For a bug fix, reproduce the symptom and check the smallest distinguishing case against an independent expectation. For a speed claim, compare equivalent outputs and measure the affected workload before and after. State which configurations actually ran and distinguish compilation, host tests and device execution. Report any remaining untested behavior.

For fixture-based checks, verify that the comparison ran. Look for missing-data early returns, filtered or ignored tests and backend skips. Use the project's strict reference mode when available. If a comparison is required, treat missing data or zero compared cases as incomplete verification. Report agreement with the previous implementation separately from agreement with an independent reference. For mismatches, repeat the baseline on the same inputs to distinguish existing discrepancies from regressions.
