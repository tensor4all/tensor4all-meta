# Performance investigation

## Separate the costs

Confirm the actual binary and optimization profile, resolved numerical backend (including BLAS/LAPACK provider if used), and thread environment settings. Compare the original and candidate on the same representative inputs. Keep build profile, features, target CPU, worker settings and hardware fixed unless deliberately varying one. Warm up, alternate runs and report a median and spread. Record cold setup separately when it matters.

Measure input preparation, the operation, its next consumer and total elapsed time. Compare the total with an uninstrumented run if the instrumentation adds synchronization. On accelerators, include completion in the measured interval and distinguish device execution from host submission.

Count calls reaching each execution path for the measured input. A configured pool can receive zero large operations. Check for a serial engine created inside each call, nested parallel regions and incompatible versions of the worker-pool crate `threadteam`. Prefer the pool types exposed by the resolved CPU crate when available. Budget active workers across processes (including MPI ranks), outer jobs and inner kernels. Report elapsed wall time separately from cumulative worker time and avoid summing overlapping parent and child timers.

| Observation | Discriminating experiment |
| --- | --- |
| Views reduced copies but total time grew | Measure allocation, zero-fill and gather before constructing the view. Keep scratch across iterations and overwrite the full active range. |
| A loop over tensor slices scales poorly | Check whether each slice gathers, repacks or decodes its entire parent. Measure bytes touched per slice and compare with the requested range. |
| Batching helps one thread but hurts many | Sweep batch width and worker count together at fixed total work. Include a width of one and a partial final batch. Record peak memory alongside elapsed time using [memory and batching](memory.md). |
| The second call is fast | Run A, A again, then B of identical shape with one value changed. Compare B with a fresh computation. Track allocations and repacking separately from resident memory. |
| A mathematically equivalent contraction is slow | Hold shape, strides and dtype fixed. Compare legal operand orders and verify axis order and values. Time any transpose or packing needed by each variant. |
| A later CPU loop slows down | Keep its inputs and code fixed. Replace only the preceding operation with a control producing the same input. Reduce to one thread and a small loop whose result is consumed. |
| More workers make things slower | Compare outer parallelism with a serial engine against serial outer work with a threaded engine, at a fixed CPU budget. Inspect actual pool acquisition and CPU affinity. |
| A faster microbenchmark loses in the application | Include setup, factor storage, output publication and downstream layout conversions. Vary representative shapes, batch sizes and dtypes before proposing a cutoff. |

For a later CPU slowdown, check compiler target features and CPU architecture. A historical x86 case was consistent with an AVX–SSE transition penalty from dirty upper vector state. Treat that as a hypothesis only after isolating the preceding operation. Avoid imposing CPU-specific instructions or global compiler flags on the caller based on timing alone.

## Prepare a minimal reproducer

For a shareable report, keep a deterministic input generator, the smallest operation sequence that still shows the symptom and a control differing in one respect. Include the relevant resolved crate versions and features, build command, hardware, thread counts, tensor shapes and strides, numerical error and timing boundaries. If reproducing a downstream slowdown, keep the downstream loop in the reproducer. Record what was observed separately from the proposed cause.
