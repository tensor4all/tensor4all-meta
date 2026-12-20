# Stack dependency issue reconciliation (Rollout 4/4, #199)

> **Production enablement status:** This document and implementation deliver the
> reconciliation mechanism, dry-run planner, tests, and workflow isolation only.
> **Production enablement requires a separate maintainer decision.** The
> checked-in configuration (`stack/notifications.json`) ships with
> `"enabled": false` and `"enrolled": false` for every scope, and
> `scripts/stack/reconcile.py` defaults to `--dry-run`.

## Operating decision and boundary

`scripts/stack/reconcile.py` consumes the versioned JSON report emitted by the
read-only #198 audit (`scripts/stack/audit.py`) for the workspaces in #196 and
the rollout in #197. It produces:

1. a deterministic JSON action plan (`schema: 1`, `kind: "stack-reconcile-plan"`), and
2. rendered Markdown (both the run summary and per-incident issue bodies).

Its operating boundary is strict:

- Report problems to maintainers by reconciling at most one GitHub issue per
  consolidated actionable incident.
- Never edit dependency files (`Cargo.toml`, `Cargo.lock`), never open update
  PRs, never merge, never publish.
- Never assign issues, never add the `ai-ready` label, and never reopen
  manually closed issues automatically.
- Never execute scanned repository code in the notification writer.
- Default to `--dry-run` (enforced by both the reconciler logic and a
  `ReadOnlyGuardClient` wrapper).

## Trigger policy and incomplete runs

Reconciliation follows the #198 trigger table directly:

| Audit decision | Reconciler action |
| --- | --- |
| `confirmed_split`, `confirmed_source_split`, `stale_published_downstream` | Actionable (`split` incident class) |
| `resolution_failure_confirmed` (reproduced independently twice) | Actionable (`resolution_failure` incident class) |
| `mandatory_minimum_missed` | Actionable (`mandatory_minimum` incident class) |
| `expired_exception` | Actionable (`expired_waiver` incident class) |
| `overdue_migration`, `missing_parent` | Actionable (`overdue_migration` incident class) |
| `compatible_newer_version`, `single_package_hypothetical_split`, `migration_without_due_date`, `migration_not_due`, `waived_split` | Report-only summary; **zero** issue writes |
| `clean_locked_graph` | Contributes to clean coverage; never opens issues |
| `unknown` / missing scopes (`missing_cache`, `timeout`, `partial_scan`, `bounded_search_exhausted`, etc.) | Signals a monitoring failure in Actions; **never** opens a dependency issue solely because the scan failed and **never** proves recovery |

## Destination, visibility, and redaction rules

- **Public scope (`visibility: "public"`):** All public incidents consolidate
  into `tensor4all/tensor4all-meta`. Multiple affected consumers, roots,
  targets, feature configurations, and published probes sharing a root cause
  are grouped into **one** issue (no cross-repo fan-out).
- **Private scope (`visibility: "private"`):** Requires its own explicitly
  configured, approved private destination (`destination_visibility: "private"`,
  verified live against GitHub repository metadata `private: true`) and scoped
  credentials. If a private scope lacks an approved private destination, points
  to a public repository, or cannot be verified private, the reconciler
  **withholds all private findings from public output** and fails that
  reporting scope explicitly (`status: "scope_failed"`,
  `withheld_from_public: true`).
- **Untrusted data and redaction:** All project text from audit reports
  (error diagnostics, paths, package names, consumer text) is treated as
  untrusted data:
  - Credentials/tokens (`ghp_*`, `ghs_*`, `github_pat_*`, `Bearer ...`,
    `token=...`, basic-auth URLs) are redacted before rendering.
  - Absolute local filesystem paths (`/Users/...`, `/home/...`, `/tmp/...`,
    Windows drive paths) are replaced with `<redacted-path>`.
  - Raw logs and private dependencies/consumers are excluded from public output.
  - Bare `@mentions` are neutralized (wrapped in inline backticks).
  - HTML comments (`<!--` / `-->`) are broken in untrusted text so scanned data
    cannot spoof `stack-reconcile:v1` markers.
  - Multi-line diagnostics are wrapped in dynamically sized Markdown fences.

## Incident identity, deduplication, and write safety

### Stable key and markers

Incidents are grouped by:

- visibility scope (`public` / `private`),
- normalized incident class (`split`, `resolution_failure`, `mandatory_minimum`,
  `expired_waiver`, `overdue_migration`),
- canonical package name, and
- reviewed policy or waiver ID when present.

For independent failures without a common managed-package/policy cause:

- `resolution_failure` includes `consumer=<id>:root=<root>`, and
- policy-less `missing_parent` includes the version-free blocking parent edge
  (`edge=<parent>-><child>`).

Changing commit SHAs, detected versions, run timestamps, run URLs, and machine
paths are **excluded** from the key. Each key (`v1|...`) yields a deterministic
visible Incident ID (`INC-<12-hex>`) and is stored in a machine-readable marker
wrapping a bot-owned section:

```markdown
<!-- stack-reconcile:v1:meta {"auto_closed":false,"bot_section_sha256":"...","fingerprint":"...","incident_id":"INC-...","incident_key":"v1|...","schema":1} -->
<!-- stack-reconcile:v1:bot-start -->
... bot-owned Markdown (including visible Incident ID and Provenance footer) ...
<!-- stack-reconcile:v1:bot-end -->
```

### Existing trackers and ambiguity

Reviewed mappings live in `stack/notifications.json` under `trackers`. The
checked-in mappings respect existing `tenferro-rs` trackers according to their
actual scope:

- `tensor4all/tenferro-rs#3117` (weekly freshness lag): `"role": "freshness"`,
  `"incident_classes": []`. Linked for ordinary lag in summaries, and **never**
  owns an unrelated split or actionable dependency incident.
- `tensor4all/tenferro-rs#3003` (migration exceptions): covers `tenferro-rs`
  `overdue_migration` for `threadteam` while open. If other consumers are also
  affected, `tensor4all-meta` still tracks the consolidated multi-consumer
  incident and links `#3003` as a related tracker.
- `tensor4all/tenferro-rs#3252` (`threadteam` 0.7 pin migration): live issue
  state is re-read before matching; because `#3252` is closed, it does not
  suppress an active incident.

When no bot issue exists yet, the reconciler also checks open unmapped human
issues and open update PRs. One unambiguous match produces `link_existing`
(zero writes; never duplicated or edited). Multiple conflicting matches,
conflicting bot/human trackers, or an untrusted marker author produce
`manual_triage` (zero writes).

### Serialization and pre-write checks

Every write path executes inside a per-destination lock (in-process lock,
optional advisory flock via `--lock-dir`, and GitHub Actions `concurrency` per
destination) and performs pre-write re-reads:

1. Reload `stack/notifications.json` (aborting immediately if disabled or
   unenrolled).
2. Check write permission (`issues:write`); missing permission fails closed
   with `status: "permission_error"` and zero writes.
3. Re-read all destination issues (both `open` and `closed`) and live tracker
   states.
4. Re-read each affected consumer's live default-branch HEAD SHA; if the default
   branch moved past the report's `consumer_sha`, skip with `stale_consumer_sha`.
5. Reject older runs arriving out of order (`out_of_order_run`).
6. Compare the normalized material fingerprint (affected consumers/configs,
   canonical IDs, statuses, candidate versions / blocking edges); unchanged
   findings produce **zero writes** (`noop`).
7. On a `create_issue` client timeout, re-read destination issues before
   retrying so a landed issue is never duplicated.

### Lifecycle, human edits, manual closures, and recovery

- **Material update:** Updates **only** the bot-owned section between
  `bot-start` and `bot-end`, preserving any human text above or below verbatim.
  If a human edited *inside* the bot-owned section (detected via
  `bot_section_sha256`), the reconciler refuses to overwrite and skips with
  `human_edited_bot_section`.
- **Manual closure:** If a human closes a bot-owned issue (or closes it without
  `auto_closed: true`), the reconciler never reopens it automatically and
  surfaces it under `manual_closures` in every report until an explicit
  maintainer reset is added to `manual_closure_resets`.
- **Automatic closure:** Only **untouched** bot-owned incidents (authored by
  `automation_author`, intact markers and hash, no human text outside markers,
  no human title edit, no human comments, no assignees or labels) close
  automatically — and only after **two consecutive complete clean scheduled
  scans at least 24 hours apart** covering every previously affected
  configuration and any required published probe. Unknown, skipped (daily
  `unchanged`), disappeared, manual, or excepted (`waived_split`) rows never
  prove recovery and reset the clean streak.
- **Recurrence after auto-closure:** A confirmed recurrence after an automatic
  closure reopens the **same** issue instead of opening a duplicate.

## Provenance footer

All generated issue bodies, updates, closure records, and plan summaries
include a visible `**Provenance**` footer following
`tensor4all/tensor4all-agent-rules/rules/common/provenance.md`:

- names the actual automation agent and account (`stack-notifications` /
  `github-actions[bot]` or configured app login),
- accurately identifies deterministic template rendering
  (`scripts/stack/reconcile.py`, no AI/LLM model used) — or the exact model
  supplied by the execution environment if AI text were ever used, never
  inventing a model name,
- records the automated trigger, audit run link, and target destination link,
- states human-request and human-review status for that specific post (never
  claiming human review unless it actually occurred),
- includes the UTC timestamp with timezone and the exact phrase
  `"Review it before relying on it."`, and
- preserves prior disclosures outside the bot-owned section on edits.

## Opt-in (enabling writes for a scope)

Production enablement is opt-in and requires a separate maintainer decision:

1. **Dry-run review:** Inspect dry-run JSON plans and Markdown summaries from
   `.github/workflows/stack-notifications.yml` (or local `reconcile.py` runs)
   against real #198 reports until proposed creates/updates/skips match
   expectations.
2. **Verify mappings and author:** Confirm `automation_author`, `provenance`,
   `trackers`, and `scopes.<scope>.destination` in `stack/notifications.json`.
3. **Maintainer PR to `main`:** Open a reviewed PR changing **only** the
   explicitly approved scope:
   ```json
   {
     "enabled": true,
     "scopes": {
       "public": {
         "visibility": "public",
         "enrolled": true,
         "destination": "tensor4all/tensor4all-meta",
         "destination_visibility": "public"
       }
     }
   }
   ```
4. **Private scopes (separate opt-in):** Add a named private scope with its own
   private repository destination (`"visibility": "private"`,
   `"destination_visibility": "private"`, `"enrolled": true`) and configure a
   scoped repository token/app restricted to that private destination.

## Rollback and emergency disable

Because reconciliation never touches consumer code, manifests, locks, or
releases, rollback is immediate and confined to `tensor4all-meta`:

1. **Immediate kill switch (no commit needed):** Set the repository variable
   `STACK_NOTIFICATIONS_DISABLED=1` in `tensor4all/tensor4all-meta` (or pass
   `--disable` on CLI / leave `apply=false` on manual dispatch). Every run
   immediately drops to dry-run with `disabled_by_flag` and zero writes.
2. **Configuration rollback:** Set `"enabled": false` (global) or
   `"scopes.<scope>.enrolled": false` (single scope) in
   `stack/notifications.json`. The workflow gate and pre-write config reloader
   both enforce this before any write.
3. **Workflow disable:** Disable `.github/workflows/stack-notifications.yml` in
   GitHub Actions; the read-only #198 audit workflow (`stack-audit.yml`) stays
   independent and unaffected.

## How to attach a pre-existing issue (and reset a manual closure)

### Attaching a pre-existing issue

Add an entry to `trackers` in `stack/notifications.json`:

- **Attach by exact incident key** (recommended for one-off or already-triaged
  incidents; copy `incident_key` from the dry-run plan JSON):
  ```json
  {
    "id": "meta-456-threadteam-split",
    "repo": "tensor4all/tensor4all-meta",
    "number": 456,
    "kind": "issue",
    "role": "incident",
    "visibility": "public",
    "url": "https://github.com/tensor4all/tensor4all-meta/issues/456",
    "incident_key": "v1|scope=public|class=split|pkg=threadteam|policy=none|cause=none",
    "note": "Pre-existing maintainer issue tracking this incident."
  }
  ```
- **Attach by structured scope** (for policy/migration trackers):
  ```json
  {
    "id": "tenferro-rs-3003-migration-exceptions",
    "repo": "tensor4all/tenferro-rs",
    "number": 3003,
    "kind": "issue",
    "role": "migration",
    "visibility": "public",
    "url": "https://github.com/tensor4all/tenferro-rs/issues/3003",
    "match": {
      "incident_classes": ["overdue_migration"],
      "packages": ["threadteam"],
      "consumers": ["tenferro-rs"]
    }
  }
  ```

While the attached issue is open, `reconcile.py` emits `link_existing` and
makes zero writes (it never edits or duplicates the attached human issue).

### Resetting a manual closure

If a maintainer manually closed a bot-owned issue and later wants automation to
resume tracking that incident key, add an entry to `manual_closure_resets` in
`stack/notifications.json`:

```json
"manual_closure_resets": [
  {
    "incident_key": "v1|scope=public|class=split|pkg=threadteam|policy=none|cause=none",
    "issue_number": 123,
    "reset_after": "2026-12-22T00:00:00Z"
  }
]
```

The reconciler will never reopen the manually closed issue; after an explicit
reset it opens a fresh bot-owned incident if the condition is still confirmed.

## Workflow security isolation

`.github/workflows/stack-notifications.yml` separates untrusted scanning from
issue writing:

- `tests`: runs offline unit tests (`scripts/test-stack-reconcile.py`) on PRs
  and pushes with `contents: read` only.
- `readonly-scan`: runs only on trusted `main` (`schedule` /
  `workflow_dispatch`) with `contents: read` only. It prepares immutable
  downstream snapshots, runs `scripts/stack/audit.py`, evaluates whether
  `stack/notifications.json` enrolls writes, and uploads `audit.json` /
  `audit.md`.
- `reconcile-dry-run`: runs with `contents: read` only, checks out **only**
  `tensor4all/tensor4all-meta`, downloads `audit.json` as data, and produces
  the dry-run JSON plan and Markdown summary.
- `reconcile-apply`: runs **only** on trusted `main` when maintainer config
  explicitly sets `enabled: true` and `scopes.public.enrolled: true` (and
  `STACK_NOTIFICATIONS_DISABLED` is unset). It is the sole job granted
  `issues: write`, is serialized per destination via `concurrency`, checks out
  **only** `tensor4all/tensor4all-meta`, and **never** checks out or executes
  any scanned repository code.
