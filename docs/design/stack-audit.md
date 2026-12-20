# Stack dependency migration audit (Rollout 3/4, #198)

## Purpose and boundary

`scripts/stack/audit.py` implements the read-only downstream dependency
migration audit from tensor4all-meta#198. It answers whether an upstream
release leaves a **real** problem in a consumer and, when policy requires a
migration, shows the smallest **tested** published-version remedy found. A newer
release by itself is informational.

The script uses only Python 3.11+ standard library, Git and the Cargo CLI. It
never edits a tracked manifest or lock, never writes shared registry settings,
never changes a consumer repository, never opens issues or PRs, never publishes
and never sends notifications. Everything it resolves or probes is written in
disposable copies under a temporary directory. The existing #195 checker
(`scripts/check-single-versions.py`) is reused rather than reimplemented.

Urgency comes **only** from the reviewed policy (`stack/requirements.json`) and
reviewed identity exceptions (`stack/exceptions.json`). The audit never infers
urgency from release notes, version-number magnitude, labels or an upstream
repository being green. Yanked and prerelease candidates are skipped by
default; `allow_prerelease: true` only opens the prerelease filter, never
yanked versions. Git pins observed in locked graphs and all reviewed exceptions
are carried visibly in the report.

## Inputs frozen for each run

Every run records a frozen snapshot in `frozen`:

- registry candidate list, published requirements, sources and rename map
  (`registry_digest`); crates.io names are resolved after renaming (for example
  `faer` → `colmat`) for both published requirements and consumer roots;
- consumer SHA, root, configuration (target, features, default features),
  manifest and lock digests, and the verified checkout commit (dirty,
  mismatched, or ignored-Cargo-input checkouts — such as an ignored
  `.cargo/config.toml` — are rejected as incomplete before reuse or failure
  reporting, and scan copies copy only git-tracked files when scanning a git
  checkout);
- optional published identity (`published` / `published_probe`, including
  probe extra dependencies and version) for the fresh downstream probe;
- Cargo version actually used and the prepared offline Cargo cache when one is
  supplied;
- reviewed policy digest (`policy_digest`), inventory digest
  (`inventory_digest`) and checker digest (`checker_digest`, covering both the
  CLI and `scripts/single_versions/checker.py`);
- run URL/time and trigger (`manual`, `daily` or `weekly`);
- resolution cap (`max_candidate_resolutions`, default and maximum 20).

A run output is versioned JSON (`schema: 1`, `kind: "stack-audit"`) plus a
Markdown summary. Each entry in `decisions` carries run URL/time,
consumer/root/configuration, baseline kind and SHA or published version, status
(`actionable`, `report-only`, `clean`, `unknown`), reason code, managed name,
canonical IDs, constraint paths, evidence, waiver or policy ID, proposed
version set, verification level and next action. Checked, missing and
unchanged scopes are listed explicitly, and `coverage.tested` is kept separate
from `coverage.untested`. Public reports filter private-scope consumers before
counting or writing names, paths, SHA and evidence.

### Reviewed policy

`stack/requirements.json` is optional and reviewed. Its schema is
`{"schema": 1, "requirements": [...]}`. Each row contains `id`, `package`,
`source`, applicable `consumers` and `configurations` (or `["*"]`), `kind`,
`reference`, `owner`, optional UTC `due`, and either:

- `kind: "minimum"` with `release_line` and `minimum_fixed_version` (a mandatory
  minimum on that line), or
- `kind: "migration"` with `migration_target` mapping package names to target
  versions.

A migration without a due date is report-only. An overdue migration or a missed
mandatory minimum is actionable with the specific policy and blocking evidence.
`stack/exceptions.json` optionally holds reviewed identity exceptions bound to
consumer, root, configuration, managed name and the exact canonical ID set,
with owner, reason, tracking URL, UTC expiry and removal condition. A valid
temporary exception stays visible as `report-only/waived_split`; an expired or
broadened exception never suppresses the split and remains visible. Exceptions
are identity-only and never waive a mandatory policy requirement.

## Two separate checks: locked graph vs fresh published consumer

The two results are always distinct in the output:

1. **Current locked graph (`coverage.tested[*].kind = "locked"`).** Each
   consumer checkout is verified first: its actual `HEAD` must equal the pinned
   consumer SHA and its working tree must be clean, otherwise the scope is
   rejected as incomplete before any #197 evidence is reused or a confirmed
   failure is reported. The checkout is then copied to a disposable directory.
   The #195 checker runs offline with `--locked` against the tracked
   manifest/lock and frozen inventory for each supported target/feature
   configuration. The manifest/lock input-tree digest is verified unchanged. A
   confirmed split is actionable immediately
   with both canonical IDs, shortest constraint paths and final requirements
   (including same-version different-source splits). A resolution failure must
   reproduce independently twice in separate copies with complete inputs and
   the same consumer SHA before it is actionable; one failure or missing cache,
   timeout, malformed metadata, unsupported platform, inconclusive join or
   missing checkout is `unknown`, marks the scan incomplete, and never asserts a
   failure or recovery.
2. **Fresh published-version consumer (`kind = "published_probe"`).** For a
   published library the audit writes a minimal scratch root manifest that
   depends directly on the **actual published crate** (plus any declared probe
   dependencies and features — never generated path stubs), generates a fresh
   lock offline against the prepared `CARGO_HOME`, and runs the #195 checker in
   that scratch directory. Because Cargo resolves the real published crate
   archive and its full transitive graph, non-managed transitive dependencies,
   optional feature-gated dependencies, and target `cfg(...)` filters are
   preserved exactly; if any required crate is missing from `CARGO_HOME`, the
   probe fails closed as `unknown/missing_cache`. This can alert
   (`stale_published_downstream`) even when the repository's own locked graph is
   clean. Published-probe splits go through the same scoped identity-waiver
   matching as locked graphs: an exact valid exception is report-only
   (`waived_split`), while expired or mismatched/broadened exceptions remain
   actionable. Selected versions and the lock diff against the baseline lock are
   stored for replay. Resolver success is not a claim of build, test, numerical
   or published-adoption success; the report labels verification level
   explicitly.

`#197` scan results are reused only after the checkout commit is verified and
consumer SHA, configuration, inventory digest, lock digest and checker digest
all match. Any mismatch or dirty/mismatched checkout re-resolves or marks the
scan incomplete, and final consumers are always rechecked even if upstream
repositories are green. Reused scans still carry the lock's git pins.

Policy diagnosis collects normal dependency roots from single-crate manifests
and Cargo workspaces: member globs, `[workspace.dependencies]` with
`workspace = true`, and target-specific normal dependency tables are read for
the simulated fix search. The locked-graph check remains strictly per target
and feature configuration.

## Trigger table

| Observation | Result |
| --- | --- |
| Confirmed unwaived split on default branch or supported published consumer | `actionable`, `confirmed_split` / `confirmed_source_split` / `stale_published_downstream`, with paths |
| Current graph cannot resolve under declared supported inputs | `actionable`, `resolution_failure_confirmed`, only after two independent reproductions with complete inputs and the same SHA |
| Reviewed mandatory minimum missed, expired/broadened identity exception, or overdue explicit migration still blocked | `actionable`, with policy ID and blocking evidence (`mandatory_minimum_missed`, `expired_exception`, `overdue_migration`, `missing_parent`) |
| Compatible newer version, ordinary version lag, single-package hypothetical bump split, migration without a due date | `report-only` (`compatible_newer_version`, `single_package_hypothetical_split`, `migration_without_due_date`, `migration_not_due`) |
| Missing cache/credentials, timeout, malformed metadata, unsupported platform, partial scan, inconclusive join, bounded-search exhaustion | `unknown`, scan incomplete (`missing_cache`, `timeout`, `malformed_metadata`, `unsupported_platform`, `partial_scan`, `inconclusive_join`, `bounded_search_exhausted`) |

## Diagnosing an actionable migration

For an actionable policy target the audit first does the targeted lock update
as an offline `cargo update --offline -p <target>` on a disposable copy of the
original checkout and lock, never on the tracked files, and validates the
updated lock through the offline #195 checker before trying any manifest edit. It records
`targeted_lock_update` (whether current requirements already permit the target,
whether the graph is clean, the selected versions, lock diff and checker
result). When a manifest floor is needed it follows actual constraint paths to
published parent versions that allow the target and retries as a coordinated
group on disposable copies of the actual consumer manifests (updating only
registry version requirements while preserving aliases, features,
default-feature selection, optional/target tables, non-managed dependencies,
and path/git source policy — never generated path stubs). Candidate
combinations are enumerated lazily, and every resolution attempt (targeted lock
update, single-root prechecks, combination resolution, and offline Cargo
candidate validation) is charged to the same 20-attempt budget per finding
rather than precomputing the full Cartesian product or validating candidates
off-budget. Candidate sets are ranked by fewer direct requirement edits, then
fewer changed lock entries, then lexical package order. The preferred candidate
is resolved offline with Cargo against the actual cached published crates in
`CARGO_HOME`, run through the offline #195 checker, and reported with its exact
selected versions, edits, lock diff, checker result and verification level
(`resolver+checker`). If a required replacement crate is missing from the
offline `CARGO_HOME`, candidate validation fails closed as
`unknown/missing_cache` and marks the scan incomplete instead of claiming a
remedy. This simulates a fix only; it does not compile, test numerics, bump a
consumer branch or publish anything.

If no published parent meets the requirement, the finding reports
`missing_parent` with the exact edge (`colmat@0.36.0 -> threadteam`), the
published parent version, its requirement, constraint paths and the next
upstream prerequisite in publication order. If the 20-candidate cap is reached,
the result is `unknown/bounded_search_exhausted` with remaining combinations;
the audit never claims impossibility. No private patches, git substitutions or
edits to internal package versions are used.

## Modes, replay and commands

```sh
# Manual run with reviewed policy and exceptions.
python3 scripts/stack/audit.py \
  --config /path/to/frozen-config.json \
  --requirements stack/requirements.json \
  --exceptions stack/exceptions.json \
  --run-url "$RUN_URL" \
  --format json --output audit.json --markdown-out audit.md

# Daily read-only scan of changed inputs (supply prior state and save new state).
python3 scripts/stack/audit.py --config frozen.json --mode daily \
  --previous-state state.json --state-out state.json --output audit-daily.json

# Weekly full reconciliation.
python3 scripts/stack/audit.py --config frozen.json --mode weekly --output audit-weekly.json
```

Manual and weekly runs reconcile every consumer. A daily run compares frozen
per-scope consumer/config/lock/published/registry/policy/inventory/checker
fingerprints with `--previous-state` and skips unchanged scopes
(`scopes.unchanged`) **only** when the prior scope explicitly completed cleanly
(`complete: true`) and the checkout still passes commit and ignored-input
verification; incomplete scans are never reusable as complete, and a global
registry, policy, inventory or checker change reopens all scopes.
`.github/workflows/stack-audit.yml` pins the exact Rust/Cargo toolchain
(`1.100.1`) in both the `tests` and `readonly-scan` jobs and runs with
`permissions: contents: read` only (no issue-write, no contents-write, no
release permissions). Scheduled runs do not scan the
static #195 fixture: they run `scripts/stack/prepare-audit-snapshot.py` against
`stack/audit/downstreams.json` (which includes `tenferro-rs` with a live
`published_probe` for `tenferro-linalg`, resolved to its latest stable
published version at prepare time, alongside `tensor4all-rs` and
`tenferro-examples`) and `stack/requirements.json` to fetch the real downstream
repositories at concrete immutable commit SHAs, build a crates.io registry
snapshot preserving full normal dependency metadata (including non-managed
dependencies, `optional`, and `target` cfg filters), and prepare an offline
Cargo cache covering each consumer's locked graph, every configured
`published_probe`, and prefetched replacement target versions. Any uncached
replacement crate version fails closed as `unknown/missing_cache` during the
offline audit. The fixture replay stays in the test suite using an offline
Cargo local-registry of actual `.crate` archives. Workflow actions are pinned
to full commit SHAs and the report upload uses `if: always()` so failed scans
retain their reports.

Replaying a run uses the frozen registry snapshot and input tree digests in the
JSON, plus the stored selected versions and lock diffs. The offline fixture
suite replays the #195 experiment:

```sh
python3 scripts/test-stack-audit.py
```

- clean 0.6 baseline (`config-195-clean.json`): clean locked graph and no
  actionable decision; registry-only newer versions stay report-only;
- hypothetical 0.7.4-only change: resolves a split and stays report-only
  (`single_package_hypothetical_split`);
- overdue mandatory `threadteam` 0.7.4 requirement
  (`config-195-overdue.json`): proposes the coordinated
  `colmat`/`strided`/`tcontract-exec`/`cpueinsum`/`tlinalg`/`threadteam`
  published update with a clean offline checker run and lock diff;
- current split (`config-split.json`): alerts immediately with both paths;
- missing published parent (`config-195-missing-parent.json`): reports
  `colmat@0.36.0 -> threadteam` and the next prerequisite;
- plus fixtures for compatible patch, mandatory numerical fix, stale published
  downstream with clean main, source-only split, expired/valid waiver, repeated
  resolution failure, missing cache, partial scan, bounded search, `#197`
  reuse-key matching, deterministic repeated runs, unchanged input trees and
  manual/daily/weekly modes. Tests use no network and an empty temporary
  `CARGO_HOME`.

## Baseline and remaining limits

`stack/audit/baseline-2026-12-20/audit.json` and `.md` are one real read-only
run recorded with the pinned Cargo `1.100.1` toolchain against the pinned
public consumer `tensor4all/tenferro-examples` at commit
`5b8bb243c8649926bc4115240627811128c1d468`, with a prepared offline Cargo cache
and the crates.io sparse-index registry snapshot for the managed packages
recorded in `registry.json`, `inventory.json`, `pins.json` and `snapshot.json`.
The executed configuration is the locked `darwin-aarch64` build for
`tenferro-examples`; it is the only entry listed as tested (`clean`), and there
are no unexecuted configurations claimed as tested. The registry snapshot is a
frozen crates.io index slice for the managed packages, not a live crawl during
the audit; private repositories and live component builds were not tested in
this baseline. The audit checks resolution and identity only: build, tests,
numerics, performance and published adoption remain separate steps, and
existing stricter local release gates are preserved. Repository owners/next
actions are recorded, but the next stage that writes GitHub issues is
intentionally out of scope.
