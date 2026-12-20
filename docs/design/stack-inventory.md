# Stack workspace inventory

## Purpose

This inventory supplies the schema-1 managed package list for the offline
single-version checker and records which tensor4all Rust workspaces are
accounted for. Discovery is read-only and compares live organization metadata
with the reviewed manifest; offline generation reads disposable local checkouts
and writes the stable name list plus a coverage report. Neither phase edits a
consumer repository, bumps a version, opens a pull request or publishes
anything.

## Files and schema

- `stack/workspaces.json`: reviewed manifest (schema 1) of the organization,
  visibility, repositories, workspace roots, exclusions and historical names.
  Every repository entry records `name`, `scope`/`visibility`, `fork`,
  `archived`, `classification`, `role`, `roots`, `exclusions` and
  `historical_names`. Every root records its relative manifest path, `role`
  (`producer`, `consumer` or `both`), `lock_policy` (`tracked` or `ephemeral`),
  `supported_configurations` (stable `id`, explicit `target`,
  `default_features`, `features`), `existing_checks`, `owner` and scope. Every
  exclusion records path, reason and scope. Top-level `unresolved` entries make
  an unconfirmed root explicit.
- `stack/owned.json`: the sorted schema-1 `{"schema":1,"packages":[...]}`
  input for `scripts/check-single-versions.py`. It intentionally contains no
  revisions or volatile data; those live in the coverage report.
- `stack/coverage.json` and `stack/coverage.md`: current detailed report with
  per-root members (name, manifest, version, publishability, SHA), repository
  denominator and scanned counts, exclusions, unresolved roots, ambiguous
  ownership, historical/preserved names, source revisions, visibility, status
  and content digest.
- `stack/baseline/2026-12-20/`: archived first baseline (manifest snapshot,
  discovery JSON/Markdown, owned list, coverage JSON/Markdown).
- `scripts/stack/inventory.py`: stdlib Python CLI with `discover` and
  `generate` subcommands.
- `scripts/fixtures/stack/`: checked-in offline pagination/tree/manifest
  fixtures used by `scripts/test-stack-inventory.py`.

Private names, paths and artifacts must live in entries with `scope: "private"`
and be generated with `--scope private`. Reports state their visibility, and a
public report filters out private-scope entries entirely.

## First baseline (2026-12-20)

The reviewed baseline came from a real read-only discovery of
`tensor4all` and shallow disposable checkouts at the recorded default-branch
SHAs.

- Public organization repositories in the discovery: **81** denominator
  (2 API pages): 32 active with Cargo manifests, 17 archived, 32 without
  Cargo, 0 inaccessible. Tracked `Cargo.toml` paths at those SHAs: 271. The
  17 archived repositories short-circuit before fetching a default-branch SHA
  or tree, so each is recorded with `sha: null` and `cargo_manifests: []`. This
  matches the reviewed baseline counts above (17 archived, none scanned).
  Private API-visible repositories are filtered out before counting or writing
  names, SHAs or paths in a public report.
- Reviewed roots: **37** roots across **31** repositories, all 37 scanned
  without unresolved errors. Every one of the 271 tracked manifests maps to a
  reviewed root or a reviewed exclusion (234 exclusions; for example vendor,
  historical work-log evidence, upstream report reproduction probes, fixture
  workspaces, benchmark arms and workspace-member manifests).
- `tenferro-sci-benchmark` is an active repository with no root workspace: all
  8 of its Cargo.toml candidates are benchmark arm/harness manifests and are
  explicitly excluded rather than silently dropped.
- `stack/owned.json` contains **153** unique package names. Across the 155
  scanned workspace-member records, 97 are publishable and 58 are unpublished;
  two names (`colmat-traits`, `tenferro-einsum-benchmark`) occur in two roots
  and are flagged under `ambiguous_ownership` for review. No reviewed root was
  missing, so coverage is complete for the reviewed public scope; no repository
  or workspace had to be listed as un-inventoried.
- Source revisions and the exact content digest are in
  `stack/coverage.json`/`stack/coverage.md` and the archived baseline.

## Discovery

```sh
# Live read-only discovery (uses gh api, paginated, full owner/repo paths).
python3 scripts/stack/inventory.py discover \
  --manifest stack/workspaces.json --scope public \
  --report-out /tmp/discovery.json --markdown-out /tmp/discovery.md

# Offline fixture mode used by tests; never touches GitHub.
python3 scripts/stack/inventory.py discover \
  --manifest scripts/fixtures/stack/manifest.json \
  --api-fixture scripts/fixtures/stack/api.json \
  --scope public --per-page 2 --report-out /tmp/discovery.json
```

Discovery paginates the accessible organization repository list, records each
repository's default-branch SHA, lists tracked `Cargo.toml` paths at that SHA
and descends subtrees with non-recursive tree calls when a recursive listing is
truncated. It classifies each repository as active, archived, no-Cargo or
inaccessible/unknown, flags unregistered active repositories, unmapped
manifests, missing reviewed entries and incomplete/truncated listings, and
compares them with the reviewed manifest. Every in-scope reviewed repository
is reconciled against the listing including its archived and fork flags; a
missing repository or a flag mismatch is a reviewed entry mismatch and makes
the report incomplete. A per-repository inaccessible revision or
incomplete/truncated tree listing is **unknown**: the report is still written
with `complete: false`, and the CLI exits 1. A failure that prevents the
listing itself from being read or validated (a denied organization repository
listing, a malformed listing page or entry, or invalid input such as
`--per-page < 1`) escapes `discover` as an error: the CLI writes no report,
prints the error to stderr, and exits 2. Neither path ever reports a clean
result; the CLI exits 0 only when the discovery report is complete.

## Offline generation

```sh
python3 scripts/stack/inventory.py generate \
  --manifest stack/workspaces.json \
  --checkouts /tmp/stack-checkouts \
  --scope public \
  --owned-out stack/owned.json \
  --coverage-json stack/coverage.json \
  --coverage-md stack/coverage.md \
  --previous-owned stack/owned.json \
  --previous-coverage stack/coverage.json
```

For each reviewed root, generation verifies the checkout exists, reads its git
HEAD, runs `cargo metadata --no-deps --offline --format-version 1` and
enumerates only `workspace_members` (canonical package names including
unpublished members); transitive third-party crates are never added. It records
each member's relative manifest, version, publishability (`publish` metadata)
and SHA. Identical inputs produce identical sorted output. Reports carry a
SHA-256 content digest of the canonical owned JSON and contain no timestamps.

## Regeneration, adding/removing a workspace, renames

1. Run discovery first. Add new active repositories/roots or reviewed
   exclusions to `stack/workspaces.json`; never add a candidate manifest without
   deciding root vs exclusion reason.
2. Add a root entry with role, lock policy, configurations, checks and owner.
   Keep independently locked nested workspaces visible (for example
   `crates/tensor4all-py` and `tests/feature-configurations/*` in
   `tensor4all-rs`); exclude generated/vendor/historical probes explicitly.
3. Check out the recorded SHAs into a disposable directory, then run
   `generate` with `--previous-owned stack/owned.json` and
   `--previous-coverage stack/coverage.json`. Add historical names to the
   repository's `historical_names` for old names still consumed.
4. Review the new `stack/owned.json`, coverage and discovery output; archive
   the baseline artifact if it is a scheduled baseline.

For a rename, add the old name to `historical_names` so it remains in
`stack/owned.json` while the new canonical name comes from `cargo metadata`. For
removal, change the reviewed manifest (and historical entries) deliberately;
generation alone does not drop a previously owned name while any root is
unresolved.

## Partial coverage and ambiguity

Coverage is reported as `complete`/`partial` with `coverage_percent: 100` only
when every reviewed root was scanned and no unresolved entry remains. Otherwise
`coverage_percent` is `null`, `status` is `partial`, and Markdown says partial
and not 100%. Missing checkouts, unreadable revisions, member manifests
registered as roots and Cargo metadata failures are explicit unresolved entries.
A partial run refuses to write an owned list without `--previous-owned`; when
unresolved roots exist, generation unions previously owned names into
`stack/owned.json` after verifying the previous list against a same-scope
`--previous-coverage` report digest, and lists them under
`preserved_previous_names`. Thus an unresolved root cannot silently remove a
previously owned name, and a public run cannot inherit private names. Public
discovery filters private API-visible repositories before counting or writing
paths and SHAs. A scope with no package names is refused rather than emitting an
empty inventory that #195 rejects. A name owned by
more than one reviewed root is listed under `ambiguous_ownership` for review
rather than picking one owner.

## Offline tests and CI

`python3 scripts/test-stack-inventory.py` runs 18 offline tests in about a
second with checked-in fixtures and generated local git checkouts: pagination,
mixed-language/no-Cargo repository, nested independent workspace, member sharing
the root lock, unpublished crate, historical renamed name, fork classification,
excluded archived probe, truncated listing descent, partial/unknown listing,
unmapped/unregistered detection, missing reviewed repository, archived/fork
flag mismatch, rejected per-page/scope-visibility inputs, fatal listing error
exit 2 without a report, public/private
separation, deterministic output, unresolved-root preservation and the
generated list feeding `scripts/check-single-versions.py`. `.github/workflows/stack-inventory.yml` runs
this suite on the relevant paths with read-only permissions.

## Rationale and remaining constraints

A repository-name or crate-name regex misses `hostbuf`, `t4a-gemm` and
benchmark/mixed consumers, while treating every Cargo.toml as a product root
would absorb vendor code and historical benchmark probes. Separating discovery
from offline generation keeps CI reproducible without live organization
enumeration and keeps volatile revisions out of the stable name list. The
baseline records one reviewed `manifest-default` configuration per root as a
conservative starting point; per-repository CI configurations still need to be
audited before pinned CI adoption. Discovery uses `gh` in live mode. A denied,
malformed or otherwise unreadable organization repository listing escapes
`discover` as an error: the error is printed to stderr, no report is written,
and the CLI exits 2. A truncated recursive tree listing is normally descended
with non-recursive tree calls; a per-repository inaccessible revision or an
unresolved truncated tree listing is **unknown**: the report is written with
`complete: false`, and the CLI exits 1. The inventory is observational: it does
not enroll repositories in CI, enforce checks, bump dependencies, edit consumers
or publish anything.
