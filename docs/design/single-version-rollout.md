# Single-version check rollout, pin-upgrade and rollback guide (#197)

This document defines how `tensor4all` Rust consumer repositories adopt the
offline single-version checker from
[`single-version-check.md`](./single-version-check.md) (#195) together with the
reviewed managed-crate inventory from
[`stack-inventory.md`](./stack-inventory.md) (#196), tracked in
[tensor4all/tensor4all-meta#197](https://github.com/tensor4all/tensor4all-meta/issues/197).

The live rollout matrix lives in [`stack/rollout-matrix.md`](../../stack/rollout-matrix.md)
(source JSON: [`stack/rollout-matrix.json`](../../stack/rollout-matrix.json)),
and temporary grandfathering exceptions live separately in
[`stack/waivers.json`](../../stack/waivers.json).

## 1. Shared dependency-identity policy

- **Invariant:** Every managed Cargo package name reachable through active
  normal dependency edges in a workspace configuration must resolve to
  **one Cargo package ID**, including **source identity** (two different
  versions, or the same version from two different sources such as crates.io vs
  git vs path, are a split and fail).
- **Compatible ranges can be intentional:** Manifests do **not** need blanket
  exact pins (`=X.Y.Z`). Compatible SemVer ranges (`^X.Y.Z` / `X.Y`) allow
  compatible patch updates to be locked without unnecessary intermediate
  republishing. The single-version check enforces identity coherence on the
  resolved graph instead of forcing blanket exact pins.
- **Registry freshness is independent of identity:** Checking whether a locked
  version lags crates.io latest (for example `tenferro-rs`'s weekly
  `scripts/check-stack-versions.py` and `.github/workflows/stack-version-check.yml`)
  stays a separate concern. A freshness exception never waives an identity
  split, and an identity pass never claims registry freshness.
- **Clarification against `tensor4all-agent-rules`:**
  `tensor4all/tensor4all-agent-rules` (`skills/dependency-release-chain/SKILL.md`)
  still opens with *"The stack pins exact versions (`=X.Y.Z`) on purpose"*,
  which predates current manifests (`tenferro-rs`, `tensor4all-rs`, and the
  modern CPU stack use compatible ranges and enforce single identity via
  `check-single-versions`). That skill needs its own follow-up PR in
  `tensor4all/tensor4all-agent-rules` updating it to match this policy.

## 2. Distribution: pinned in `tensor4all-meta`

The reusable workflow, rollout runner, offline checker and reviewed inventory
all live in `tensor4all/tensor4all-meta` and are **pinned together by one full
40-character commit SHA**:

- Reusable workflow:
  `.github/workflows/single-version-check.yml` (`on: workflow_call`)
- Local & in-job runner:
  `scripts/run-single-version-check.py` (wrapping `scripts/single_versions/checker.py`,
  `scripts/single_versions/runner.py` and `scripts/single_versions/waivers.py`)
- Reviewed inventory:
  `stack/owned.json` (schema 1)

Putting the reusable workflow in `tensor4all-meta` (rather than
`tensor4all/.github`) ensures one commit SHA pins the workflow logic, the
offline checker and `stack/owned.json` atomically. Consumers **never** fetch
the latest organization inventory during PR evaluation, and the reusable
workflow fails closed (exit 2) if called via `@main`, a branch or a tag instead
of a full 40-character commit SHA.

Every run logs:
- checked-out consumer commit SHA (`consumer_sha`),
- pinned `tensor4all-meta` checker/inventory commit SHA (`checker_sha`),
- exact `cargo --version`,
- canonical SHA-256 inventory digest (`inventory_digest`, matching
  `stack/coverage.json`'s `content_digest`),
- workspace relative manifest path (`manifest_path`),
- lockfile policy (`tracked` vs `ephemeral`), ephemeral flag and lock SHA-256
  digest (`lock.digest`),
- explicit target triple (`target`), `default_features` and `features` per
  isolated configuration.

Permissions are strictly read-only (`permissions: contents: read`; never
`issues: write`). Both the structured JSON report (`report.json`) and Markdown
summary (`report.md`) are uploaded via `actions/upload-artifact@v4` with
`if: always()` so structured diagnostics remain available even on failure.

## 3. Invocation patterns

### 3.1 Local invocation

Run from a consumer checkout against a local checkout of `tensor4all-meta` at
the desired pinned SHA:

```sh
# Tracked lockfile (must already exist; verified byte-identical before & after)
python3 /path/to/tensor4all-meta/scripts/run-single-version-check.py \
  --repo-root . \
  --repo tensor4all/tenferro-rs \
  --manifest-path Cargo.toml \
  --inventory /path/to/tensor4all-meta/stack/owned.json \
  --lock-policy tracked \
  --target x86_64-unknown-linux-gnu \
  --mode enforcing \
  --json-out /tmp/single-version-report.json \
  --markdown-out /tmp/single-version-report.md

# Intentionally untracked lockfile (generated inside a disposable copy only)
python3 /path/to/tensor4all-meta/scripts/run-single-version-check.py \
  --repo-root . \
  --repo tensor4all/hostbuf-rs \
  --manifest-path Cargo.toml \
  --inventory /path/to/tensor4all-meta/stack/owned.json \
  --lock-policy ephemeral \
  --prefetch \
  --mode reporting
```

Add `--prefetch` when dependencies have not yet been fetched into `CARGO_HOME`;
`run-single-version-check.py` prefetches separately using the repository's
established Cargo sources, verifies tracked locks remain byte-identical, and
then invokes the #195 checker strictly offline (`--locked --offline`,
`CARGO_NET_OFFLINE=true`) once per isolated configuration.

To check multiple non-mergeable feature sets or targets without combining
mutually exclusive features into one artificial graph, pass
`--configurations-json`:

```sh
python3 /path/to/tensor4all-meta/scripts/run-single-version-check.py \
  --repo-root . \
  --repo tensor4all/example-rs \
  --manifest-path Cargo.toml \
  --lock-policy tracked \
  --configurations-json '[
    {"id":"default","target":"x86_64-unknown-linux-gnu","default_features":true,"features":[]},
    {"id":"no-default-alt","target":"x86_64-unknown-linux-gnu","default_features":false,"features":["alt-backend"]}
  ]' \
  --mode enforcing
```

### 3.2 Inside an existing dependency job (preferred where available, #149)

To avoid adding extra runner startup overhead in repositories that already run
a dependency or maintenance-scripts job (such as `tenferro-rs`'s `tensor-core-deps`
job in `.github/workflows/ci.yml` or `tensor4all-rs`'s `scripts` job in
`.github/workflows/CI_rs.yml`), check out `tensor4all/tensor4all-meta` at the
pinned 40-character SHA into `.single-version-checker` and invoke
`run-single-version-check.py` alongside the retained legacy check:

```yaml
- name: Checkout pinned single-version checker and inventory
  uses: actions/checkout@v4
  with:
    repository: tensor4all/tensor4all-meta
    ref: <40-CHAR-TENSOR4ALL-META-SHA>
    path: .single-version-checker
    fetch-depth: 1
    persist-credentials: false

- name: Run offline single-version check (reporting)
  run: |
    python3 .single-version-checker/scripts/run-single-version-check.py \
      --repo-root . \
      --repo "${{ github.repository }}" \
      --manifest-path Cargo.toml \
      --inventory .single-version-checker/stack/owned.json \
      --lock-policy tracked \
      --prefetch \
      --mode reporting \
      --consumer-sha "${{ github.sha }}" \
      --checker-sha "<40-CHAR-TENSOR4ALL-META-SHA>" \
      --require-pinned-checker-sha \
      --json-out "${{ runner.temp }}/single-version-report/report.json" \
      --markdown-out "${{ runner.temp }}/single-version-report/report.md"

- name: Upload structured single-version report
  if: always()
  uses: actions/upload-artifact@v4
  with:
    name: single-version-check-report
    path: ${{ runner.temp }}/single-version-report
    if-no-files-found: error
    retention-days: 30
```

Keep the repository's existing `scripts/check-single-versions.sh`, extra
external identities, nested-lock checks, release checks and weekly freshness
workflows intact in parallel.

### 3.3 Reusable workflow caller

For repositories without an existing dependency job, call the pinned reusable
workflow directly (with read-only permissions, `cancel-in-progress: true` on
PRs, and dependency-affecting triggers per #149):

```yaml
jobs:
  single-version-check:
    uses: tensor4all/tensor4all-meta/.github/workflows/single-version-check.yml@<40-CHAR-TENSOR4ALL-META-SHA>
    with:
      runs_on: ubuntu-24.04
      manifest_path: Cargo.toml
      lock_policy: tracked # or 'ephemeral' for intentionally untracked locks
      mode: reporting      # move to 'enforcing' after baseline + failing fixture verification
      artifact_name: single-version-check-root
```

## 4. Enforcement and temporary waivers

| Enforcing exit | Meaning |
| --- | --- |
| `0` | Clean scan, or every duplicate exactly matches an active non-expired reviewed waiver |
| `1` | One or more unwaived managed splits, broadened/shifted ID set, or expired waiver |
| `2` | Inconclusive / resolution / input / lockfile / schema error (never counts as clean, never waived) |

In `reporting` mode, `run-single-version-check.py` still computes and records
the exact `status` and `enforcing_exit_code` (`0`, `1` or `2`) in `report.json`
and `report.md`, while exiting `0` (unless `--fail-on-error` is passed for
exit-2 errors) so initial rollout PRs do not break unrelated consumer work.

### Waiver policy (schema 1)

A pre-existing split may be temporarily grandfathered **only** by an explicitly
reviewed entry in a schema-1 waivers JSON file (for example `stack/waivers.json`
or a repo-local reviewed file passed via `--waivers`):

```json
{
  "schema": 1,
  "waivers": [
    {
      "repo": "tensor4all/example-rs",
      "root": "Cargo.toml",
      "configuration": "manifest-default",
      "name": "threadteam",
      "instances": [
        {"version": "0.6.1", "source": "registry+https://github.com/rust-lang/crates.io-index"},
        {"version": "0.7.4", "source": "path:vendor/threadteam-new"}
      ],
      "owner": "@maintainer",
      "reason": "Temporary split while intermediate crate releases",
      "tracking_url": "https://github.com/tensor4all/tensor4all-meta/issues/197",
      "expires_at": "2026-12-31T00:00:00Z",
      "deletion_condition": "Remove once colmat upgrades to threadteam 0.7.x"
    }
  ]
}
```

Rules enforced by `scripts/single_versions/waivers.py`:
- Path sources (`source: null` in Cargo metadata) are normalized relative to
  the consumer repository root as `path:.` or `path:<posix/relative/dir>` so
  the exact same entry matches across Linux, macOS and disposable copies.
- `instances` must match the observed `(version, normalized_source)` set
  **exactly**. An extra ID (expanded set) or different source/version fails
  with exit 1.
- `expires_at` must be UTC (`Z` or `+00:00`). Once `now >= expires_at`, the
  waiver is rejected (exit 1 in enforcing mode) and never waives any split.
- Matched waivers are reported visibly in stdout, JSON and Markdown.
- Active waivers whose split no longer appears are flagged visibly in
  `stale_waivers` for deletion.
- Resolution, missing-lock, offline or schema errors (exit 2) are never waived.
- Waivers never weaken any pre-existing stricter repository gate.

## 5. Pin-upgrade guide

Follow these steps when upgrading a consumer repository from an older
`tensor4all-meta` SHA (`<OLD_SHA>`) to a newly merged `main` SHA (`<NEW_SHA>`):

1. **Inspect the target revision in `tensor4all-meta`:**
   ```sh
   git -C /path/to/tensor4all-meta fetch origin main
   NEW_SHA=$(git -C /path/to/tensor4all-meta rev-parse origin/main)
   git -C /path/to/tensor4all-meta log --oneline <OLD_SHA>.."${NEW_SHA}" -- \
     scripts/check-single-versions.py scripts/run-single-version-check.py \
     scripts/single_versions/ stack/owned.json .github/workflows/single-version-check.yml
   ```
2. **Check the inventory digest change:**
   Compare `content_digest` in `stack/coverage.md` at `<NEW_SHA>` against the
   previous run's `inventory_digest` log so you know which managed crate names
   were added or renamed.
3. **Dry-run locally against the consumer checkout:**
   ```sh
   git -C /path/to/tensor4all-meta checkout --detach "${NEW_SHA}"
   python3 /path/to/tensor4all-meta/scripts/run-single-version-check.py \
     --repo-root /path/to/consumer \
     --repo tensor4all/<consumer> \
     --manifest-path Cargo.toml \
     --inventory /path/to/tensor4all-meta/stack/owned.json \
     --lock-policy tracked \
     --checker-sha "${NEW_SHA}" \
     --require-pinned-checker-sha \
     --mode enforcing
   ```
4. **Update only the pinned 40-character SHA** in the consumer's workflow file
   (both `uses: ...@<NEW_SHA>` or `ref: <NEW_SHA>` and `--checker-sha`), open
   a normal PR with the dry-run output in `## Verification`, and confirm CI
   passes with the new `checker_sha` and `inventory_digest` logged.
5. **Update `stack/rollout-matrix.json`** in `tensor4all-meta` with the new
   `checker_inventory_revision`, `consumer_sha` and PR/run `evidence_url`, then
   re-render `stack/rollout-matrix.md` via
   `python3 scripts/stack/rollout_matrix.py render`.

## 6. Rollback guide

If a pinned upgrade introduces a false positive, checker regression or
unexpected inventory issue in a consumer repository:

1. **Revert only the pin-upgrade commit** in the consumer repository (restoring
   `<OLD_SHA>` in `.github/workflows/*.yml`). If the consumer was just promoted
   from `reporting` to `enforcing` and encountered an unexpected blocker, revert
   `mode: enforcing` back to `mode: reporting` while investigating.
2. **Preserve every pre-existing check:** Do **not** disable, weaken or remove
   any pre-existing repository check during rollback (`scripts/check-single-versions.sh`,
   extra external identities, nested-lock consistency checks, weekly freshness
   checks, clippy/test/release gates).
3. **Record the disposition in `stack/rollout-matrix.json`:** Update the
   affected row back to `reporting` or `blocked` (with `reason`, `owner` and
   tracking `issue` URL) and re-render `stack/rollout-matrix.md`.
4. **No automated side effects:** Rollout and rollback never perform automated
   dependency edits, never introduce new runtime APIs, and never auto-merge PRs.

## 7. Rollout waves and promotion criteria

Each root transitions `unscanned -> reporting -> enforcing` (or
`blocked(reason, owner, issue)` or maintainer-reviewed `excluded`):

1. **Wave 1 (Pilot):** `tensor4all/tenferro-rs` (`Cargo.toml`,
   `ext/sparse/Cargo.toml`, `ext/tropical/Cargo.toml`) and
   `tensor4all/tensor4all-rs` (`Cargo.toml`, `crates/tensor4all-py/Cargo.toml`,
   `tests/feature-configurations/core-backend-cuda/Cargo.toml`,
   `tests/feature-configurations/explicit-only/Cargo.toml`). Retain their
   existing `scripts/check-single-versions.sh`, extra external identities,
   nested-lock consistency checks, release checks and `tenferro-rs`'s weekly
   freshness workflow unchanged.
2. **Wave 2 (CPU stack & managed low-level providers/devices):**
   `threadteam-rs`, `hostbuf-rs`, `t4a-gemm`, `t4a-private-gemm-x86`,
   `colmat-rs`, `colmat-next-rs`, `strided-rs`, `tcontract-rs`, `cpueinsum-rs`,
   `tlinalg-rs`, `elem-simd-math-rs`, `computegraph-rs`, `tidu-rs`,
   `t4a-gpu-backend`, `t4a-cuda-kernels`, `hdf5-rt`, `rsmpi-rt`. Use supported
   configurations only; reuse existing backend test matrices for expensive
   device configurations and track unavailable combinations as untested.
3. **Wave 3 (`tenferro-sci-rs`, examples, benchmarks, bindings & remaining roots):**
   `tenferro-sci-rs`, `hataori-rs`, `quanticsgrids-rs`, `pencil-rs` (both roots),
   `tenferro-examples`, `colmat-benchmark`, `pencil-benchmark`,
   `strided-rs-benchmark-suite`, `tenferro-benchmark`,
   `tenferro-einsum-benchmark`, `tensor4all-benchmark`, `template-rs`.
   Reconcile any additions from #196 before declaring rollout complete.

Before switching any root from `reporting` to `enforcing`:
- verify a clean default-branch baseline run (or an explicitly reviewed waiver
  for any pre-existing split),
- verify a controlled failing fixture fails in the intended configuration,
- record any differences from legacy checks and confirm all retained coverage
  still triggers on dependency-affecting PRs (manifests, locks, feature
  definitions, checker/config changes), default-branch runs and release
  preflight.
