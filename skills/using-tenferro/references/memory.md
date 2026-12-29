# Peak memory and batching

## Estimate live storage before allocation

Model each phase separately. Count each allocation once, including retained capacity of idle workers, caches, live inputs, completed outputs, pending transfers and solver workspaces. A view can keep a much larger owner alive. Keep host and device limits separate.

For a simple phase with fixed storage F, active workers W, private scratch S per active worker and B independent items of P bytes per worker, estimate F + W × (S + B × P). Include retained idle storage in F. Use checked arithmetic for shape products, byte counts and sums. Take the largest concurrent total across phases and account for processes sharing the same node or device.

For example, a 40³ grid with 16 bytes per element occupies 1,024,000 bytes. At 16 workers, 64 such grids per worker require 1,000 MiB for the grids alone. Two grids per worker require 31.25 MiB. Neither number predicts total process RSS.

- Given a limit, reserve headroom and check fixed storage before subtracting. Reduce concurrency or block width until one legal block fits. If even the minimum cannot fit, use a supported streaming path or return an actionable error before large allocations.
- Compare estimates with measured peak resident memory or device usage. Distinguish per-process peaks from simultaneous node usage. Report allocator effects and other unmodeled overhead when known.

## Reduce the live set

Skipping arithmetic on masked entries saves little storage when the full Cartesian product is still allocated. If callers only need an aggregate, compact active indices and stream blocks. Preserve original indices for masks and output mapping. Keep coupled axes together, retain the required summation order, and apply global normalization or a final solve after combining all contributions. If callers require the full result, include it in the lower bound.

Check for an expanded input that stays live across every block. Consider borrowing compact input plus a small mapping and materializing only the columns needed by the current block. Measure recomputation costs. If scratch remains allocated during a subsequent solve, count it in that phase's memory total even if the solver never uses it.

When packing Rust buffers, use safe initialization such as iterator collection or extending a reserved Vec. Capacity alone does not initialize elements. Never use set_len to expose uninitialized values as a slice.

## Verify boundaries

Compare blocked and unblocked results on a small case with noncontiguous active indices, empty selections, a partial final block and multiple outputs. Test shrink then regrow, and budgets just below and above the minimum legal allocation. Check the actual selected concurrency. Sweep representative worker counts and batch widths with fixed total work before recommending a cutoff.
