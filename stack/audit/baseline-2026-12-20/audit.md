# Stack dependency migration audit

- visibility: public
- run URL: https://example.invalid/tensor4all-meta/audit/baseline-2026-12-20
- run time UTC: 2026-12-20T00:00:00Z
- trigger: manual
- complete: no (incomplete)

## Frozen inputs

- registry digest: `0978cf49589cf5f7a6dea3e44fa47e667f8223f27d42ac33f640f93418a8e047`
- policy digest: `d229a2f97b53a462f1a5a5b6a449d7adeaf5659c1abbb2469d20ac164ad0b114`
- inventory digest: `5bb68fdd52b888b95abcca31616f4863579bfcb12470e9f687fc7aec4370598a`
- checker digest: `3adb51862d641fc30462c18973d3791d708a7487ea1b193e399bf7fc9d272c44`
- Cargo version: `cargo 1.100.0 (3acc79c0c 2026-11-05)`
- prerelease candidates allowed: False
- candidate resolution cap: 20

| consumer | SHA | root | configuration | target | lock digest | baseline |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa` | . | darwin-aarch64 | aarch64-apple-darwin | `a316e96dd9ea47f9` | git aaaaaaaaaaaa |
| baseline | `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa` | . | linux-x86_64 | x86_64-unknown-linux-gnu | `a316e96dd9ea47f9` | git aaaaaaaaaaaa |

## Checked and missing scopes

Checked: baseline:darwin-aarch64
Missing: baseline:linux-x86_64 (not executed in this offline fixture baseline)

## Coverage (tested vs untested)

- tested: baseline / darwin-aarch64 / locked = clean
- untested: baseline / linux-x86_64 / locked = unknown (not executed in this offline fixture baseline)

## Git pins and exceptions (kept visible)

- git pins: none observed in locked graphs
- exceptions: none reviewed

## Decisions

### baseline / darwin-aarch64 / git / aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
- status: **clean** (`clean_locked_graph`)
- verification level: checker
- next action: none

### baseline / darwin-aarch64 / git / aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
- status: **report-only** (`single_package_hypothetical_split`)
- managed name: colmat
- constraint path: colmat@0.37.0
- verification level: resolution
- next action: informational only; no mandatory rule applies

### baseline / darwin-aarch64 / git / aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
- status: **report-only** (`single_package_hypothetical_split`)
- managed name: cpueinsum
- constraint path: cpueinsum@0.21.0
- verification level: resolution
- next action: informational only; no mandatory rule applies

### baseline / darwin-aarch64 / git / aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
- status: **report-only** (`single_package_hypothetical_split`)
- managed name: strided
- constraint path: strided@0.19.0
- verification level: resolution
- next action: informational only; no mandatory rule applies

### baseline / darwin-aarch64 / git / aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
- status: **report-only** (`single_package_hypothetical_split`)
- managed name: tcontract-exec
- constraint path: tcontract-exec@0.18.0
- verification level: resolution
- next action: informational only; no mandatory rule applies

### baseline / darwin-aarch64 / git / aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
- status: **report-only** (`single_package_hypothetical_split`)
- managed name: threadteam
- constraint path: threadteam@0.6.1 -> colmat@0.36.0
- constraint path: threadteam@0.6.1 -> cpueinsum@0.20.0
- constraint path: threadteam@0.6.1 -> strided@0.18.0
- constraint path: threadteam@0.6.1 -> tcontract-exec@0.17.0
- constraint path: threadteam@0.6.1 -> tlinalg@0.16.0
- constraint path: threadteam@0.7.4
- verification level: resolution
- next action: informational only; no mandatory rule applies

### baseline / darwin-aarch64 / git / aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
- status: **report-only** (`single_package_hypothetical_split`)
- managed name: tlinalg
- constraint path: tlinalg@0.17.1
- verification level: resolution
- next action: informational only; no mandatory rule applies

### baseline / linux-x86_64 / git / aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
- status: **unknown** (`partial_scan`)
- verification level: none
- next action: supply missing inputs and rerun
