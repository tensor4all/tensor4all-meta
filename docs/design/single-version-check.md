# Offline single-version check (phase 1)

## Invariant

For one locked consumer workspace, one explicit target triple and one feature
selection, every **managed** Cargo package name that is reachable through active
normal dependency edges must resolve to exactly one Cargo package ID. Two
versions, or the same version from two different sources/paths, are a split and
fail the check. A clean result never claims that a dependency is fresh; it only
claims that the selected graph does not contain two identities for a managed
name.

The checker is read-only. It never edits a manifest or lock, never fetches from
the network or crates.io, never writes GitHub state, and never chooses which
version should win. Compare a baseline and a proposed update by running the same
command in two separate checkouts.

## Command and exit codes

```sh
python3 scripts/check-single-versions.py \
  --manifest-path /path/to/Cargo.toml \
  --inventory /path/to/owned.json \
  --target aarch64-apple-darwin \
  --format json

# Optional feature selection; one target per run.
python3 scripts/check-single-versions.py \
  --manifest-path /path/to/Cargo.toml --inventory /path/to/owned.json \
  --target x86_64-unknown-linux-gnu --features feature_a,feature_b \
  --no-default-features
```

`--manifest-path`, `--inventory` and `--target` are required. `--format`
defaults to `text`; `--format json` emits one JSON object on stdout. Default
features are enabled unless `--no-default-features` is given. `--target all` is
rejected: disjoint target graphs are checked in separate runs, never unioned.

| Exit | Meaning |
| --- | --- |
| 0 | complete scan with no managed split |
| 1 | one or more managed package names resolve to multiple IDs |
| 2 | invalid input, failed Cargo resolution, missing lock/cache, incomplete graph or ambiguous identity mapping |

An incomplete check can never report clean.

## Inventory schema

The input is schema 1 with exact canonical Cargo package names:

```json
{"schema": 1, "packages": ["threadteam", "colmat", "hostbuf"]}
```

Only the keys `schema` and `packages` are accepted. `schema` must be `1`;
`packages` must be a nonempty list of unique nonempty canonical Cargo package
names matching `[A-Za-z0-9_][A-Za-z0-9_-]*`. Malformed, empty, duplicate,
unknown-key or unsupported-schema inventories exit 2. The inventory is unioned
with the checked workspace's member package names; there is no prefix or regex
inference. `hostbuf` and `t4a-gemm` are normal names, so managed packages outside
an old name regex are covered. A small example for the reproduced CPU stack and
`hostbuf` is checked in at
`scripts/fixtures/single-versions/cpu-stack-owned.json`.

## Algorithm

1. From the consumer workspace, run Cargo with `--manifest-path`, `--locked
   --offline` and the same feature selection for both commands:
   - `cargo metadata --format-version 1 --filter-platform <triple>` for package
     IDs, sources, aliases, declarations and resolved normal edges;
   - `cargo tree --workspace -e normal --target <triple> --prefix depth
     --format '{p}'` for active root/edge selection. Color is disabled with
     `CARGO_TERM_COLOR=never`, `--color never` behavior.
2. Parse depth-prefixed tree lines, including blank separators between
   workspace roots, repeated subtrees marked `(*)`, `(proc-macro)` markers (which
   may precede a path/source hint), and depth-zero workspace roots. Every edge,
   including one whose subtree is printed only once elsewhere, is recorded.
3. Join each tree line to `cargo metadata` using name, version and source/path
   hint. Cargo's abbreviated git revision in a tree hint is matched to the full
   metadata source. Every join must resolve to one metadata package ID; zero or
   multiple matches exit 2 rather than picking the first. Every tree edge is
   checked against metadata's resolve normal edges, including parent, alias and
   rename. A library target name may differ from its package name; a single
   matching normal declaration is accepted after the resolve edge validates the
   parent, while ambiguous declarations still fail.
4. Traverse only active normal edges from all workspace roots. The reachable
   graph ignores lock-only, inactive optional, other-target, build-only and
   dev-only occurrences. Group by canonical package name after alias resolution,
   deduplicate by full Cargo package ID, count different sources at the same
   version as distinct IDs, and skip unmanaged third-party names.
5. For each distinct reachable ID, find a shortest root-to-ID path by
   multi-source breadth-first search with stable lexical path/ID tie breaking.
   The instance path is an ordered list of package IDs. For a non-root ID, the
   requirements are the sorted unique manifest requirement declarations on the
   final incoming edge; path-only requirements are reported as `path` (not as a
   wildcard or an absolute checkout path). A workspace root itself has a
   one-node path and no requirements.
6. Report all findings in text and JSON from the same result object.

## Output schema

JSON stdout is one object:

```json
{
  "schema": 1,
  "status": "clean|duplicate|error",
  "target": "aarch64-apple-darwin",
  "features": [],
  "default_features": true,
  "checked": ["colmat", "consumer", "threadteam"],
  "duplicates": [
    {
      "name": "threadteam",
      "instances": [
        {
          "id": "path+file:///.../vendor/threadteam-old#threadteam@0.6.1",
          "version": "0.6.1",
          "source": null,
          "path": ["...consumer...", "...colmat-old...", "...threadteam-old..."],
          "requirements": ["=0.6.1"]
        }
      ]
    }
  ],
  "errors": []
}
```

Names, instances and IDs are sorted; path order is preserved; paths are lists of
package IDs; `source` is the Cargo source string or `null` for a path package.
The checked list is the sorted set of reachable managed names. Error results
carry `status: "error"`, empty findings and structured `errors` messages; Cargo
diagnostics never leak into JSON stdout. There are no timestamps or incidental
ordering changes.

Text output exposes the same status, target, features, default-features flag,
checked names, duplicate IDs/versions/sources/paths/parents/requirements and
errors. Example failing diagnostics from the reduced threadteam fixture:

```text
status: duplicate
target: aarch64-apple-darwin
duplicate: threadteam
  id: path+.../threadteam-old#threadteam@0.6.1
  version: 0.6.1
  source: path
  path: ...consumer... -> ...colmat-old... -> ...threadteam-old...
  parent: path+.../colmat-old#colmat@0.36.0
  requirements: =0.6.1
  id: path+.../threadteam-new#threadteam@0.7.4
  version: 0.7.4
  source: path
  path: ...consumer... -> ...threadteam-new...
  parent: path+...consumer#consumer@0.1.0
  requirements: =0.7.4
```

## Verification results

- `python3 scripts/test-single-versions.py`: 24 tests pass offline with an empty
  temporary `CARGO_HOME` and no sibling repositories. The suite covers the
  reduced threadteam split (exit 1, both IDs, paths, requirements), the
  coordinated 0.7.4 clean fixture (exit 0), the upstream-clean becoming a
  final-consumer failure case, diamond/repeated subtree handling, renamed
  dependencies, same-version registry/git sources, a managed name outside the
  old regex (`hostbuf`), workspace members outside `default-members`,
  default/optional feature selection, mutually exclusive targets, build/dev-only
  duplicates, deterministic JSON, text output, unchanged inputs on success and
  failure, invalid inventories, missing lock, Cargo failure, missing manifest and
  ambiguous joins.
- CI: `.github/workflows/single-versions.yml` runs the same offline suite on
  changes to the checker, its tests/fixtures and the workflow with read-only
  permissions.
- Real workspace sample: the checker ran against a local read-only
  `tensor4all/tenferro-rs` checkout at `35080b5d` with `stack/owned.json` on
  `aarch64-apple-darwin` and exited 0:

  ```text
  status: clean
  target: aarch64-apple-darwin
  features: (none)
  default_features: true
  checked: computegraph, cpueinsum, ..., threadteam, tlinalg
  ```

  The scan checked 47 reachable managed package names with no duplicates.

## Rationale and remaining constraints

Cargo's own resolver can succeed while two identities for a managed crate split
shared types such as `Exec`; a name-pattern `cargo tree -d` gate also hides
paths, parent requirements and misses names such as `hostbuf` and `t4a-gemm`.
Joining the selected tree to metadata keeps Cargo authoritative for resolution
while giving deterministic IDs, paths and requirements without a second
resolver or network. Coherence is checked before freshness; freshness stays a
separate gate. The checker intentionally fails closed on any join ambiguity,
incomplete tree, missing lock/cache or Cargo failure.

Phase-1 limits: one target/features configuration per run; only active normal
edges are checked (build/dev-only duplicates are intentionally outside the
failing graph); package-ID join relies on Cargo tree's display plus metadata
validation and fails explicitly if they cannot be matched; requirements report
observed declarations without choosing a winner; no waivers, GitHub writes,
consumer edits, automatic bumps, publication or rollout are in this script.
