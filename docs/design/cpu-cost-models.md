# CPU cost models in the locked tenferro stack

Baseline: [tenferro `a3e67ee`, `Cargo.lock`][lock]. The release versions below are registry entries in that lock; the source links use the revisions and crate paths from the published `.cargo_vcs_info.json` files. A lock entry is not proof that a particular strategy executes. The [hardware profile survey](hardware-profile-data.md) covers possible data sources, not these decisions.

## Who prices what

| Owner and source | Caller and decision | Estimate, inputs and fallback | Evidence and limits |
| --- | --- | --- | --- |
| threadteam 0.7.4: [dispatch tables and PAYS][tt], [`Exec::width_for`][exec] | Callers such as strided `copy_raw` and tcontract batch supply serial time and a section count; the token selects a participating width within the budget. | Time per section (tables in µs, returned as `Duration`), indexed by host, width and token kind: team, plain in-pool, plain outside. No dtype input. Width one has no parallel dispatch; other widths must clear `PAYS × sections × dispatch`, and the rule compares serial time divided by width plus dispatch. PAYS = 3 is policy, not latency. Unknown classes use the generic table; not all token kinds have measured rows on every host. | [Threshold record][thresholds] and table annotations identify measured anchors, interpolation and defaults. A section is scheduler overhead, not kernel work or pool construction. Do not treat all widths as independently measured. |
| strided-basic / strided-perm 0.19.0: [class rates][sb], [plan replay][copyplan], [permutation copy][perm] | Tenferro's [CPU session][session] asks strided for work widths; strided replay narrows the token before splitting. Reductions use the tree rule; released `strided-perm::copy_raw` asks for one section before running the copy engine. | Elements × serial ns/element (Copy, Map, Transcendental, Reduce); reductions count input elements. Rates use host class, not a dtype lookup. Basic copy/update replay additionally uses traversal runs and source + destination spans in bytes (dtype sizes); one contiguous run uses the base rate. Released perm uses a flat Copy rate regardless of runs. Unmeasured class rates are the fastest measured entries; basic's run correction is AVX-512 only in this release. | f64 Copy/Map/exp/sum on the Ryzen and Apple hosts, see records below. Rate is for the serial operation; section costs come from the token, not from the class table. See copy example for what is not calibrated. |
| colmat 0.37.0: [`Rates` and region policy][col], [triangular matmul][tri], [partial-pivot LU][lu] | Triangular matmul prices split/join regions; partial-pivot LU prices updates and swaps and caps region width. These decisions are inside the kernel, even if a caller has already granted an item width. | Work count × a region-specific rate: e.g. ns/MAC for updates, ns/row-swap per column, and coefficients for shape terms in decomposition regions. Host, dtype (including complex and single-precision GEMM), geometry, available width and section count matter. Dispatch is separate via threadteam for team paths; explicit thresholds can override derived ones. Generic rates are per-entry minima of calibrated rows; non-Apple AArch64 partially overrides them. | Source distinguishes Zen 5 and M5 measurements from historical Pi 5 GEMM/block-apply and generic entries. Do not treat one GEMM coefficient as the price of an entire factorization. |
| tcontract-exec 0.18.0: [host rates][host], [`WorkModel` and batch routes][tb] | tcontract 0.23.0 [packed driver][packed] and [faer strategy][faer] consume the batch decision. Packed Auto narrows the whole batch then tests tiny items and balanced lanes; the faer route can trade outer lanes for an inner team using a provider item-time curve. `contract_batched` also has an item-count route without a work threshold. | Item overhead in ns + weighted MACs / MAC per ns; default overhead zero. Packed legacy estimate uses two real flops per MAC. Auto prices the batch's outer section and the item's own sections through the token. Host class sets the default rate; geometry and caller work/policy inputs (including dtype weighting where supplied), item count and budget determine lanes and item threads. Unknown host uses the fastest known rate; forced routes are clamped or refused, not rerouted. | [Host table][host] cites measured serial GEMM; `WorkModel` lane minima are policy. Provider curves are route-specific, not an alternate dispatch table. [`t4a-cost` 0.1.0][t4ac] supplies CPU classes, fits and `ItemTime` representation; [`tcontract-kernel` 0.18.1 blocking][block] uses cache/packing geometry, not a wall-time estimate. |
| tlinalg 0.17.0: [QR][qr], [SVD][svd], [EIGH][eigh], [batch planner][lb] | Tenferro's [CPU colmat-backed linalg bridge][linalg] calls tlinalg. Each decomposition passes `Work` to the lane planner, which chooses outer lanes and caps inner width, then runs the items. | Weighted MAC proxies from shape, real ×1 or complex ×4; shared `WorkModel` turns these into ns. Host defaults are inherited, overridable by policy; nonpositive throughput in `item_ns` uses 1 MAC/ns. The Auto team cap uses discounted work, not discounted dispatch. Serial or forced routes are distinct from Auto; the [width helper][lw] falls back to token search if a cached curve cannot be validated. | [Team payback record][payback] motivates a family-specific discount; neither the work polynomial nor the discount is a measured per-call runtime. Inner colmat regions can make their own dispatch decisions. |
| cpueinsum 0.21.0: [grouped callers][group], [placement][place] | Tenferro's [CPU einsum bridge][einsum] calls `EinsumPlan`; grouped placement is a conditional grouped-GEMM route, not a stage of every einsum. The grouped lane decision supplies slots and a lane cap; `JobModel` supplies child estimates and grants to `place`, which compares job-holding lane assignments. | Reuses host ns/flop, but computes its own child serial proxy `2mnk × ns/flop` (×4 for complex). Uses each tcontract plan's `execution_width` at the candidate share; missing/refused width counts as one. At grant `g > 1`, placement estimates serial time / `g` + one token dispatch at `g`; at one it uses serial time. One lane needs no placement search. | Source-backed scheduling proxy, not measured makespan; no explicit packing, copies or child-region synchronization term in this proxy. A provider curve can influence the grant without being the placement time formula. |

These are CPU routes. Packed and colmat/faer are strategy-dependent, grouped placement requires the grouped route, and inner-team pricing requires a team where specified. Optional CUDA/ROCm and fused/NN feature paths are not covered by the lock-based CPU trace. Hardware facts (ISA/OS detection, cache size, placement) select or contextualize models; they are not rates. Measured rates come from timed kernels or dispatch probes. Unit conversions, interpolation, work counts and residual terms are derived. PAYS, lane minima, generic-row selection and payback caps are policy.

## Worked comparisons

### Serial real f64 GEMM

One real MAC counts as two flops. Multiply ns/flop by two or invert MAC/ns; the latter starts from a rounded throughput. Compare the [colmat table][col] and [tcontract host table][host], not parallel speedups:

| Host class | colmat ns/MAC | tcontract ns/MAC |
| --- | ---: | ---: |
| AVX-512 | 0.0641, Zen 5 measured | 2 × 0.032 = 0.064; 1 / 15.6 ≈ 0.06410 |
| Apple AArch64 | 0.037, M5 Max measured | 2 × 0.0185 = 0.037; 1 / 27 ≈ 0.03704 |
| Other AArch64 | 0.134, historical Cortex-A76/Pi 5 real f64 GEMM entry ([#261][pi5]); not the generic row | 2 × 0.0185 = 0.037; 1 / 27 ≈ 0.03704, **generic fallback**, not a Pi 5 measurement |

The [host source][host] traces the Zen 5 numbers to `faer-benchmark`'s `data/probes/20261026-awake-team-linux/tables-consts-exec3.md` on Ryzen AI 9 HX 470 at 2.0 GHz, boost off, and quotes a serial tcontract cross-check from `tables-confirm-exec3.md`. Those original table paths could not be verified in the current benchmark repository. Colmat describes its M5 fit as one thread, UserInitiated QoS, L2-resident shapes 96–768 across two processes; tcontract references the [threadteam calibration][thresholds]. These serial coefficients do not explicitly charge a team section. Whether the timed boundaries include identical packing, allocations or other synchronization across providers and historical records is unknown; a paired record of timed regions and build revisions is needed. The constants do not establish a measured slowdown.

### QR: from work to width

Let `k = min(m,n)`. QR's [work function][qr] passes the dtype-weighted `m n k − k³/3` to [batch.rs][lb]. SVD uses `m n min(m,n)` and EIGH uses `n³` before the same weighting. The planner converts work to serial ns via `item_overhead_ns + work / muladds_per_ns`; the batch decision uses total work to consider one outer fan-out. For an Auto inner team, QR uses `0.01 × work` as input to the same conversion for the cap; SVD and EIGH use `0.0006 × work`. These factors express how much work may justify entering an inner team, **not** a parallel fraction, scaling prediction or reduction in estimated batch work. Width remains bounded by the lane share or budget. The cap's width test charges the token's dispatch cost through PAYS; it does not add dispatch to `Work::total` first. Colmat subsequently pays for its own actual regions. The [record][payback] and [issue #88][payissue] give the width-curve evidence; extrapolation beyond those workloads and hosts is unknown.

### Copy: base rate versus run penalty

For a non-contiguous plan with `N` elements and `L` elements per run, basic estimates `N × (base + extra/L)` ns, equivalent to `N × base + (N/L) × extra`. The base comes from the serial Copy row (Zen 5 contiguous probes quoted in the [released class table][sb], M5 in [thresholds][thresholds]); the resident **additive** term is a residual derived from warm serial Xeon Platinum 9242 f64 transpose rows ([#363][s363]) after subtracting the AVX-512 base. Past the cutoff the `3.0 ns/element` constant is the **effective** rate for one-element runs, not a `3.0 ns` surcharge: the extra is `3.0 − base` ns/run. The [#364 worklog][s364log] and [#422 tiled replay][s422] document the footprint and change of replay regime behind this estimate.

The 1 MiB cutoff represents the per-core L2 of the two x86 calibration hosts, applied to the **sum of source and destination span bytes**, not logical elements, bytes per worker, or all host caches. It is a cutoff for non-single-run plans in the modeled classes, not a general DRAM bandwidth threshold. [Later #598 (`c10b8691`)][s598] moves the shared model into `strided-perm`, lets its copy callers price actual walk runs, preserves the base for a single run, and applies the run model to AVX2 as well; that is not the locked 0.19.0 behavior. [#599][s599] records that the quiet-host Xeon AVX-512 and AVX2 calibration is missing, particularly the AVX2 resident term. The existing constants are provisional; they are not evidence that the same per-run cost was measured on both classes.

## Evidence gaps and disposition

The records above identify workloads, host classes and some machine/clock/placement details. Exact affinity, active background cores, frequency/boost where not reported, timed boundaries and benchmark build revisions where not recorded are **unknown**; source permalinks identify the released code, not necessarily the binary measured. Establishing comparability would require the original per-run metadata (CPU set and active cores, clock/boost, workload, timed scope and build SHA).

- **GEMM — reuse** the unit conversion and common provenance; **keep** provider-specific fits and fallback labels until timed scopes are comparable.
- **Payback — keep** the decomposition-specific cap separate from the base throughput and dispatch table; **investigate** portability only with comparable per-family width curves.
- **Copy — reuse** the shared plan-aware model where #598 is present; **investigate** the missing quiet-host rows noted in #599 rather than promoting the cutoff or run penalty to universal hardware facts.

[lock]: https://github.com/tensor4all/tenferro-rs/blob/a3e67ee03e5b4bf0e117a46f1ed46ba7d4168b4d/Cargo.lock
[tt]: https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/cost.rs
[exec]: https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/src/exec.rs
[thresholds]: https://github.com/tensor4all/threadteam-rs/blob/daacabc56660a464811ff0c502286b122ddc46e6/docs/design/thresholds.md
[sb]: https://github.com/tensor4all/strided-rs/blob/7f57d009618ceff064a0a964c50328ea505dbad7/strided-basic/src/cost.rs
[copyplan]: https://github.com/tensor4all/strided-rs/blob/7f57d009618ceff064a0a964c50328ea505dbad7/strided-basic/src/copy_plan.rs
[perm]: https://github.com/tensor4all/strided-rs/blob/7f57d009618ceff064a0a964c50328ea505dbad7/strided-perm/src/copy.rs
[session]: https://github.com/tensor4all/tenferro-rs/blob/a3e67ee03e5b4bf0e117a46f1ed46ba7d4168b4d/crates/tenferro-cpu/src/exec_session.rs
[col]: https://github.com/tensor4all/colmat-rs/blob/c9ed26208a4e87d12a0484ddf15a4975c38f4d78/faer/src/utils/cost.rs
[tri]: https://github.com/tensor4all/colmat-rs/blob/c9ed26208a4e87d12a0484ddf15a4975c38f4d78/faer/src/linalg/matmul/triangular.rs
[lu]: https://github.com/tensor4all/colmat-rs/blob/c9ed26208a4e87d12a0484ddf15a4975c38f4d78/faer/src/linalg/lu/partial_pivoting/factor.rs
[host]: https://github.com/tensor4all/tcontract-rs/blob/c773b3c0640d2c68795740dc1cef9bb4ea9dee32/crates/tcontract-exec/src/host.rs
[tb]: https://github.com/tensor4all/tcontract-rs/blob/c773b3c0640d2c68795740dc1cef9bb4ea9dee32/crates/tcontract-exec/src/batch.rs
[packed]: https://github.com/tensor4all/tcontract-rs/blob/c773b3c0640d2c68795740dc1cef9bb4ea9dee32/crates/tcontract/src/driver/route.rs
[faer]: https://github.com/tensor4all/tcontract-rs/blob/c773b3c0640d2c68795740dc1cef9bb4ea9dee32/crates/tcontract/src/strategy/faer.rs
[t4ac]: https://github.com/tensor4all/tcontract-rs/tree/ca44b476aaa7f017f59afb2807fa1de0d4939a27/crates/t4a-cost/src
[block]: https://github.com/tensor4all/tcontract-rs/tree/b2fcdb7975af236ad4ba4043c19fef945a9b0ece/crates/tcontract-kernel/src/blocking
[qr]: https://github.com/tensor4all/tlinalg-rs/blob/35e2fa00d6755c70de004a89652c2c9f18086889/crates/tlinalg/src/qr.rs
[svd]: https://github.com/tensor4all/tlinalg-rs/blob/35e2fa00d6755c70de004a89652c2c9f18086889/crates/tlinalg/src/svd.rs
[eigh]: https://github.com/tensor4all/tlinalg-rs/blob/35e2fa00d6755c70de004a89652c2c9f18086889/crates/tlinalg/src/eigh.rs
[lb]: https://github.com/tensor4all/tlinalg-rs/blob/35e2fa00d6755c70de004a89652c2c9f18086889/crates/tlinalg/src/batch.rs
[lw]: https://github.com/tensor4all/tlinalg-rs/blob/35e2fa00d6755c70de004a89652c2c9f18086889/crates/tlinalg/src/batch/width.rs
[linalg]: https://github.com/tensor4all/tenferro-rs/blob/a3e67ee03e5b4bf0e117a46f1ed46ba7d4168b4d/crates/tenferro-linalg/src/cpu/linalg/faer_linalg/with_exec.rs
[payback]: https://github.com/tensor4all/tlinalg-rs/blob/35e2fa00d6755c70de004a89652c2c9f18086889/docs/design/team-payback.md
[payissue]: https://github.com/tensor4all/tlinalg-rs/issues/88
[group]: https://github.com/tensor4all/cpueinsum-rs/blob/b9ff16bc1ec3ee7cbab5441b98929d03adf41b60/crates/cpueinsum/src/grouped.rs
[place]: https://github.com/tensor4all/cpueinsum-rs/blob/b9ff16bc1ec3ee7cbab5441b98929d03adf41b60/crates/cpueinsum/src/grouped/placement.rs
[einsum]: https://github.com/tensor4all/tenferro-rs/blob/a3e67ee03e5b4bf0e117a46f1ed46ba7d4168b4d/crates/tenferro-einsum/src/cpu_concrete.rs
[pi5]: https://github.com/tensor4all/colmat-rs/issues/261
[s363]: https://github.com/tensor4all/strided-rs/issues/363
[s364log]: https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/docs/worklogs/2026-11-09-issue-364-copy-plan-footprint.md
[s422]: https://github.com/tensor4all/strided-rs/pull/422
[s598]: https://github.com/tensor4all/strided-rs/blob/c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f/strided-perm/src/cost.rs
[s599]: https://github.com/tensor4all/strided-rs/issues/599
