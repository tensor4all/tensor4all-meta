# Stack dependency migration audit

- visibility: public
- run URL: (none)
- run time UTC: 2026-12-20T00:00:00Z
- trigger: manual
- complete: yes

## Frozen inputs

- registry digest: `cc60ca72aa86154b1f2897f35c1e169cc385df0b0318a6b7815d2bf34b269fd1`
- policy digest: `d229a2f97b53a462f1a5a5b6a449d7adeaf5659c1abbb2469d20ac164ad0b114`
- inventory digest: `6164ed877aabcce7437f2eeaadb336eff2ff02e2b34831ae83e494438bc1ab3b`
- checker digest: `3adb51862d641fc30462c18973d3791d708a7487ea1b193e399bf7fc9d272c44`
- Cargo version: `cargo 1.100.0 (3acc79c0c 2026-11-05)`
- prerelease candidates allowed: False
- candidate resolution cap: 20

| consumer | SHA | root | configuration | target | lock digest | baseline |
| --- | --- | --- | --- | --- | --- | --- |
| tenferro-examples | `5b8bb243c8649926bc4115240627811128c1d468` | . | darwin-aarch64 | aarch64-apple-darwin | `a7a3dd4658f4b32e` | git 5b8bb243c864 |

## Checked and missing scopes

Checked: tenferro-examples:darwin-aarch64
Missing: (none)

## Coverage (tested vs untested)

- tested: tenferro-examples / darwin-aarch64 / locked = clean
- untested: (none)

## Git pins and exceptions (kept visible)

- git pins: none observed in locked graphs
- exceptions: none reviewed

## Decisions

### tenferro-examples / darwin-aarch64 / git / 5b8bb243c8649926bc4115240627811128c1d468
- status: **clean** (`clean_locked_graph`)
- verification level: checker
- next action: none
