# Single-version check rollout matrix (#197)

- Scope: `public`
- Tracking issue: https://github.com/tensor4all/tensor4all-meta/issues/197
- Rollout complete: `false` (requires every supported root in `enforcing` or maintainer-reviewed `excluded`, with zero unknown/unresolved entries)
- Supported root/config rows (#196 denominator): **37** (Wave 1: 7, Wave 2: 17, Wave 3: 13)
- Status counts: `enforcing`: 0, `reporting`: 30, `unscanned`: 6, `blocked`: 0, `excluded`: 1
- Unresolved #196 entries (unknown): **0**
- Active reviewed exceptions (waivers): **0** (reported separately below)

## Inventory disposition summary (#196 reconciliation)

Every repository in `stack/workspaces.json` (`public` scope, **81** total) is accounted for:

- Active repositories with workspace roots tracked in the rollout table below: **31** (37 workspace roots)
- Active repositories with all manifests explicitly excluded in #196: **1** (`tenferro-sci-benchmark`)
- Archived repositories (exempt): **17**
- Repositories without Cargo manifests (exempt): **32**
- Inaccessible / unknown repositories: **0**
- Unresolved / unknown entries: **0**

## Wave 1: Pilot consumers (`tenferro-rs`, `tensor4all-rs`)

| Repo | Root | Config | Lock | Status | Checker/inventory rev | Evidence URL | Target workflow | Next action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tensor4all/tenferro-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tenferro-rs/pull/3445 (CI run: https://github.com/tensor4all/tenferro-rs/actions/runs/52166508077) | `.github/workflows/ci.yml (tensor-core-deps)` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tenferro-rs` | `ext/sparse/Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tenferro-rs/pull/3445 (CI run: https://github.com/tensor4all/tenferro-rs/actions/runs/52166508077) | `.github/workflows/ci.yml (tensor-core-deps)` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tenferro-rs` | `ext/tropical/Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `excluded` (Manifest removed from tenferro-rs main in #3316 (commit 8e0073e6d); no longer applicable / not a Wave 1 row) | — | — | `.github/workflows/ci.yml (tensor-core-deps)` | None - removed root (manifest deleted upstream in #3316, commit 8e0073e6d); retained as reviewed #196 disposition |
| `tensor4all/tensor4all-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tensor4all-rs/pull/1960 (CI run: https://github.com/tensor4all/tensor4all-rs/actions/runs/52256093210) | `.github/workflows/CI_rs.yml (scripts)` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tensor4all-rs` | `crates/tensor4all-py/Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tensor4all-rs/pull/1960 (CI run: https://github.com/tensor4all/tensor4all-rs/actions/runs/52256093210) | `.github/workflows/CI_rs.yml (scripts)` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tensor4all-rs` | `tests/feature-configurations/core-backend-cuda/Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tensor4all-rs/pull/1960 (CI run: https://github.com/tensor4all/tensor4all-rs/actions/runs/52256093210) | `.github/workflows/CI_rs.yml (scripts)` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tensor4all-rs` | `tests/feature-configurations/explicit-only/Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tensor4all-rs/pull/1960 (CI run: https://github.com/tensor4all/tensor4all-rs/actions/runs/52256093210) | `.github/workflows/CI_rs.yml (scripts)` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |

## Wave 2: Core CPU stack and managed low-level providers/devices

| Repo | Root | Config | Lock | Status | Checker/inventory rev | Evidence URL | Target workflow | Next action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tensor4all/colmat-next-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/colmat-next-rs/pull/112 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/colmat-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/colmat-rs/pull/506 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/computegraph-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `ephemeral` | `reporting` | `305845048086` | https://github.com/tensor4all/computegraph-rs/pull/16 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/cpueinsum-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/cpueinsum-rs/pull/138 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/elem-simd-math-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `unscanned` | — | — | `.github/workflows/ci.yml` | Dispatch Wave 2 PR in reporting mode (tracked lock unchanged, pinned tensor4all-meta SHA); record baseline before enforcing |
| `tensor4all/hdf5-rt` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `ephemeral` | `reporting` | `305845048086` | https://github.com/tensor4all/hdf5-rt/pull/54 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/hostbuf-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `ephemeral` | `reporting` | `305845048086` | https://github.com/tensor4all/hostbuf-rs/pull/6 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/rsmpi-rt` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/rsmpi-rt/pull/94 | `.github/workflows/lint.yaml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/strided-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/strided-rs/pull/627 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/t4a-cuda-kernels` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/t4a-cuda-kernels/pull/90 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/t4a-gemm` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `ephemeral` | `reporting` | `305845048086` | https://github.com/tensor4all/t4a-gemm/pull/53 | `.github/workflows/code-quality.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/t4a-gpu-backend` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/t4a-gpu-backend/pull/35 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/t4a-private-gemm-x86` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/t4a-private-gemm-x86/pull/66 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tcontract-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tcontract-rs/pull/294 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/threadteam-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/threadteam-rs/pull/149 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tidu-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `ephemeral` | `reporting` | `305845048086` | https://github.com/tensor4all/tidu-rs/pull/59 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tlinalg-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tlinalg-rs/pull/163 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |

## Wave 3: `tenferro-sci-rs`, examples, benchmarks, bindings and remaining Rust roots

| Repo | Root | Config | Lock | Status | Checker/inventory rev | Evidence URL | Target workflow | Next action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tensor4all/colmat-benchmark` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/colmat-benchmark/pull/416 (main run: https://github.com/tensor4all/colmat-benchmark/actions/runs/52275005288) | `.github/workflows/single-version-check.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/hataori-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/hataori-rs/pull/68 | `.github/workflows/ci.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/pencil-benchmark` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `unscanned` | — | — | `.github/workflows/ci.yml` | Dispatch Wave 3 PR in reporting mode (tracked lock unchanged, pinned tensor4all-meta SHA); record baseline before enforcing |
| `tensor4all/pencil-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `unscanned` | — | — | `.github/workflows/ci.yml` | Dispatch Wave 3 PR in reporting mode (tracked lock unchanged, pinned tensor4all-meta SHA); record baseline before enforcing |
| `tensor4all/pencil-rs` | `tools/downstream-check/Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `unscanned` | — | — | `.github/workflows/ci.yml` | Dispatch Wave 3 PR in reporting mode (tracked lock unchanged, pinned tensor4all-meta SHA); record baseline before enforcing |
| `tensor4all/quanticsgrids-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `ephemeral` | `unscanned` | — | — | `.github/workflows/CI.yml` | Dispatch Wave 3 PR in reporting mode (ephemeral disposable lock, pinned tensor4all-meta SHA); record baseline before enforcing |
| `tensor4all/strided-rs-benchmark-suite` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/strided-rs-benchmark-suite/pull/78 (main run: https://github.com/tensor4all/strided-rs-benchmark-suite/actions/runs/52284801258) | `.github/workflows/single-version-check.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/template-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `ephemeral` | `unscanned` | — | — | `.github/workflows/ci.yml` | Dispatch Wave 3 PR in reporting mode (ephemeral disposable lock, pinned tensor4all-meta SHA); record baseline before enforcing |
| `tensor4all/tenferro-benchmark` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tenferro-benchmark/pull/709 (main run: https://github.com/tensor4all/tenferro-benchmark/actions/runs/52290646769) | `.github/workflows/single-version-check.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tenferro-einsum-benchmark` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tenferro-einsum-benchmark/pull/8 (main run: https://github.com/tensor4all/tenferro-einsum-benchmark/actions/runs/52302880786) | `.github/workflows/single-version-check.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tenferro-examples` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tenferro-examples/pull/39 | `.github/workflows/checks.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tenferro-sci-rs` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tenferro-sci-rs/pull/348 | `.github/workflows/checks.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |
| `tensor4all/tensor4all-benchmark` | `Cargo.toml` | `manifest-default` (`x86_64-unknown-linux-gnu`) | `tracked` | `reporting` | `305845048086` | https://github.com/tensor4all/tensor4all-benchmark/pull/25 (main run: https://github.com/tensor4all/tensor4all-benchmark/actions/runs/52287606927) | `.github/workflows/single-version-check.yml` | Record clean default-branch baseline and controlled failing fixture, then promote to enforcing |

## Unknown or blocked inventory entries

None currently recorded.

## Active exceptions (temporary waivers)

Exceptions are tracked separately in `stack/waivers.json` (schema 1) and are bound to exact `(repo, root, configuration, name, version/source set)` with UTC expiry and deletion condition. Expired or broadened exceptions always fail.

No active exceptions.
