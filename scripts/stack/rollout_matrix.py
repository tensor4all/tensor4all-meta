#!/usr/bin/env python3
"""Validate and render the #197 single-version rollout matrix.

Ensures every reviewed workspace root and configuration in stack/workspaces.json
(#196) has an explicit disposition in stack/rollout-matrix.json, keeps unknown
or blocked rows visible, enforces status invariants and renders
stack/rollout-matrix.md with a separate exceptions section from stack/waivers.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, SCRIPTS_ROOT)

from single_versions.checker import CheckError  # noqa: E402
from single_versions.waivers import load_waivers  # noqa: E402

MATRIX_SCHEMA = 1
FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
VALID_STATUSES = ("unscanned", "reporting", "enforcing", "blocked", "excluded")
VALID_WAVES = (1, 2, 3)

WAVE_1_REPOS = frozenset({"tenferro-rs", "tensor4all-rs"})
WAVE_2_REPOS = frozenset(
    {
        "threadteam-rs",
        "hostbuf-rs",
        "t4a-gemm",
        "t4a-private-gemm-x86",
        "colmat-rs",
        "colmat-next-rs",
        "strided-rs",
        "tcontract-rs",
        "cpueinsum-rs",
        "tlinalg-rs",
        "elem-simd-math-rs",
        "computegraph-rs",
        "tidu-rs",
        "t4a-gpu-backend",
        "t4a-cuda-kernels",
        "hdf5-rt",
        "rsmpi-rt",
    }
)

TARGET_WORKFLOWS = {
    ("tenferro-rs", "Cargo.toml"): ".github/workflows/ci.yml (tensor-core-deps)",
    ("tenferro-rs", "ext/sparse/Cargo.toml"): ".github/workflows/ci.yml (tensor-core-deps)",
    ("tenferro-rs", "ext/tropical/Cargo.toml"): ".github/workflows/ci.yml (tensor-core-deps)",
    ("tensor4all-rs", "Cargo.toml"): ".github/workflows/CI_rs.yml (scripts)",
    ("tensor4all-rs", "crates/tensor4all-py/Cargo.toml"): ".github/workflows/CI_rs.yml (scripts)",
    (
        "tensor4all-rs",
        "tests/feature-configurations/core-backend-cuda/Cargo.toml",
    ): ".github/workflows/CI_rs.yml (scripts)",
    (
        "tensor4all-rs",
        "tests/feature-configurations/explicit-only/Cargo.toml",
    ): ".github/workflows/CI_rs.yml (scripts)",
    ("t4a-gemm", "Cargo.toml"): ".github/workflows/code-quality.yml",
    ("rsmpi-rt", "Cargo.toml"): ".github/workflows/lint.yaml",
    ("quanticsgrids-rs", "Cargo.toml"): ".github/workflows/CI.yml",
    ("tenferro-sci-rs", "Cargo.toml"): ".github/workflows/checks.yml",
    ("tenferro-examples", "Cargo.toml"): ".github/workflows/checks.yml",
    (
        "strided-rs-benchmark-suite",
        "Cargo.toml",
    ): ".github/workflows/single-version-check.yml (new reusable caller)",
    (
        "tenferro-einsum-benchmark",
        "Cargo.toml",
    ): ".github/workflows/single-version-check.yml (new reusable caller)",
}


class MatrixError(Exception):
    """Raised when the rollout matrix violates schema or #196 coverage rules."""


def _load_json(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise MatrixError("cannot read {}: {}".format(path, exc))
    if not isinstance(data, dict):
        raise MatrixError("{} must contain a JSON object".format(path))
    return data


def _wave_for_repo(repo_name: str) -> int:
    if repo_name in WAVE_1_REPOS:
        return 1
    if repo_name in WAVE_2_REPOS:
        return 2
    return 3


def _default_next_action(repo_name: str, manifest: str, lock_policy: str, wave: int) -> str:
    if repo_name == "tenferro-rs" and manifest == "Cargo.toml":
        return (
            "Dispatch Wave 1 pilot PR in reporting mode inside ci.yml (tensor-core-deps); "
            "keep scripts/check-single-versions.sh, external identities, release checks and "
            "stack-version-check.yml unchanged"
        )
    if repo_name == "tensor4all-rs" and manifest == "Cargo.toml":
        return (
            "Dispatch Wave 1 pilot PR in reporting mode inside CI_rs.yml (scripts); "
            "keep scripts/check-single-versions.sh, external identities and nested-lock checks unchanged"
        )
    if wave == 1:
        return (
            "Dispatch Wave 1 pilot PR in reporting mode covering independent workspace "
            "{} alongside root checks".format(manifest)
        )
    lock_note = "ephemeral disposable lock" if lock_policy == "ephemeral" else "tracked lock unchanged"
    return (
        "Dispatch Wave {} PR in reporting mode ({}, pinned tensor4all-meta SHA); "
        "record baseline before enforcing".format(wave, lock_note)
    )


def build_initial_matrix(workspaces: dict, scope: str = "public") -> dict:
    """Create the initial rollout matrix covering every #196 row in workspaces.json."""
    org = workspaces.get("organization", "tensor4all")
    rows: List[dict] = []
    for repo in workspaces.get("repositories", []):
        if scope == "public" and repo.get("scope", "public") != "public":
            continue
        repo_name = repo["name"]
        wave = _wave_for_repo(repo_name)
        for root in repo.get("roots", []):
            if scope == "public" and root.get("scope", "public") != "public":
                continue
            manifest = root["manifest"]
            lock_policy = root.get("lock_policy", "tracked")
            legacy = list(root.get("existing_checks") or [])
            workflow = TARGET_WORKFLOWS.get(
                (repo_name, manifest), ".github/workflows/ci.yml"
            )
            configs = root.get("supported_configurations") or []
            for cfg in configs:
                rows.append(
                    {
                        "repo": "{}/{}".format(org, repo_name),
                        "root": manifest,
                        "configuration": cfg["id"],
                        "target": cfg["target"],
                        "default_features": bool(cfg.get("default_features", True)),
                        "features": list(cfg.get("features") or []),
                        "wave": wave,
                        "lock_policy": lock_policy,
                        "status": "unscanned",
                        "checker_inventory_revision": None,
                        "consumer_sha": None,
                        "evidence_url": None,
                        "legacy_checks": legacy,
                        "target_workflow": workflow,
                        "blocked": None,
                        "exclusion_reason": None,
                        "next_action": _default_next_action(
                            repo_name, manifest, lock_policy, wave
                        ),
                    }
                )
    rows.sort(key=lambda r: (r["wave"], r["repo"], r["root"], r["configuration"]))
    return {
        "schema": MATRIX_SCHEMA,
        "organization": org,
        "scope": scope,
        "tracking_issue": "https://github.com/tensor4all/tensor4all-meta/issues/197",
        "rows": rows,
    }


def _expected_inventory_keys(workspaces: dict, scope: str) -> Dict[Tuple[str, str, str], dict]:
    org = workspaces.get("organization", "tensor4all")
    expected: Dict[Tuple[str, str, str], dict] = {}
    for repo in workspaces.get("repositories", []):
        if scope == "public" and repo.get("scope", "public") != "public":
            continue
        repo_name = repo["name"]
        for root in repo.get("roots", []):
            if scope == "public" and root.get("scope", "public") != "public":
                continue
            manifest = root["manifest"]
            for cfg in root.get("supported_configurations") or []:
                key = ("{}/{}".format(org, repo_name), manifest, cfg["id"])
                expected[key] = {
                    "lock_policy": root.get("lock_policy", "tracked"),
                    "target": cfg["target"],
                    "default_features": bool(cfg.get("default_features", True)),
                    "features": list(cfg.get("features") or []),
                }
    return expected


def validate_matrix(
    matrix: dict,
    workspaces: dict,
    waivers: Sequence[dict],
) -> dict:
    """Validate schema, status invariants and 100% #196 row coverage."""
    if matrix.get("schema") != MATRIX_SCHEMA:
        raise MatrixError("unsupported rollout matrix schema: {!r}".format(matrix.get("schema")))
    scope = matrix.get("scope")
    if scope not in ("public", "private"):
        raise MatrixError("rollout matrix scope must be 'public' or 'private'")
    rows = matrix.get("rows")
    if not isinstance(rows, list):
        raise MatrixError("rollout matrix 'rows' must be a list")

    expected = _expected_inventory_keys(workspaces, scope)
    seen = set()
    status_counts = {st: 0 for st in VALID_STATUSES}
    wave_counts = {w: 0 for w in VALID_WAVES}

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise MatrixError("matrix row {} must be an object".format(idx))
        for field in ("repo", "root", "configuration", "target", "lock_policy", "status", "next_action"):
            val = row.get(field)
            if not isinstance(val, str) or not val.strip():
                raise MatrixError("matrix row {} missing nonempty {!r}".format(idx, field))
        wave = row.get("wave")
        if isinstance(wave, bool) or wave not in VALID_WAVES:
            raise MatrixError("matrix row {} has invalid wave {!r}".format(idx, wave))
        status = row["status"]
        if status not in VALID_STATUSES:
            raise MatrixError("matrix row {} has invalid status {!r}".format(idx, status))
        key = (row["repo"], row["root"], row["configuration"])
        if key in seen:
            raise MatrixError("duplicate matrix row for {}".format(key))
        seen.add(key)

        if key in expected:
            exp = expected[key]
            if row["lock_policy"] != exp["lock_policy"]:
                raise MatrixError(
                    "matrix row {} lock_policy {!r} disagrees with workspaces.json {!r}".format(
                        key, row["lock_policy"], exp["lock_policy"]
                    )
                )

        if status == "blocked":
            blocked = row.get("blocked")
            if not isinstance(blocked, dict):
                raise MatrixError(
                    "blocked row {} must specify blocked={{reason, owner, issue}}".format(key)
                )
            for bf in ("reason", "owner", "issue"):
                if not isinstance(blocked.get(bf), str) or not blocked[bf].strip():
                    raise MatrixError(
                        "blocked row {} missing blocked.{}".format(key, bf)
                    )
        elif status == "excluded":
            reason = row.get("exclusion_reason")
            if not isinstance(reason, str) or not reason.strip():
                raise MatrixError(
                    "excluded row {} must specify nonempty exclusion_reason".format(key)
                )
        elif status in ("reporting", "enforcing"):
            rev = row.get("checker_inventory_revision")
            csha = row.get("consumer_sha")
            ev = row.get("evidence_url")
            if not isinstance(rev, str) or not FULL_SHA_RE.match(rev):
                raise MatrixError(
                    "{} row {} requires full 40-char checker_inventory_revision".format(
                        status, key
                    )
                )
            if not isinstance(csha, str) or not FULL_SHA_RE.match(csha):
                raise MatrixError(
                    "{} row {} requires full 40-char consumer_sha".format(status, key)
                )
            if not isinstance(ev, str) or not ev.startswith("https://"):
                raise MatrixError(
                    "{} row {} requires https:// evidence_url".format(status, key)
                )

        status_counts[status] += 1
        wave_counts[wave] += 1

    missing = sorted(set(expected) - seen)
    if missing:
        raise MatrixError(
            "rollout matrix is missing {} #196 root/config row(s): {}".format(
                len(missing), ", ".join(str(item) for item in missing[:5])
            )
        )

    unresolved_inventory = [
        item
        for item in workspaces.get("unresolved", [])
        if scope != "public" or item.get("scope", "public") == "public"
    ]

    # Validate waivers scope references match known repo/root/config or stay visible.
    return {
        "rows_total": len(rows),
        "expected_inventory_rows": len(expected),
        "status_counts": status_counts,
        "wave_counts": wave_counts,
        "unresolved_inventory_count": len(unresolved_inventory),
        "waivers_count": len(waivers),
        "complete": (
            len(rows) > 0
            and len(unresolved_inventory) == 0
            and status_counts["unscanned"] == 0
            and status_counts["reporting"] == 0
            and status_counts["blocked"] == 0
        ),
    }


def render_markdown(
    matrix: dict,
    workspaces: dict,
    waivers: Sequence[dict],
) -> str:
    summary = validate_matrix(matrix, workspaces, waivers)
    scope = matrix["scope"]

    repos_in_scope = [
        r
        for r in workspaces.get("repositories", [])
        if scope != "public" or r.get("scope", "public") == "public"
    ]
    active_with_roots = [r for r in repos_in_scope if r.get("roots")]
    archived_repos = [r for r in repos_in_scope if r.get("classification") == "archived"]
    no_cargo_repos = [r for r in repos_in_scope if r.get("classification") == "no-cargo"]
    inaccessible_repos = [
        r for r in repos_in_scope if r.get("classification") in ("inaccessible", "unknown")
    ]
    active_without_roots = [
        r
        for r in repos_in_scope
        if not r.get("roots")
        and r.get("classification") not in ("archived", "no-cargo", "inaccessible", "unknown")
    ]
    unresolved_entries = [
        item
        for item in workspaces.get("unresolved", [])
        if scope != "public" or item.get("scope", "public") == "public"
    ]

    lines = [
        "# Single-version check rollout matrix (#197)",
        "",
        "- Scope: `{}`".format(scope),
        "- Tracking issue: {}".format(matrix.get("tracking_issue")),
        "- Rollout complete: `{}` (requires every supported root in `enforcing` or maintainer-reviewed `excluded`, with zero unknown/unresolved entries)".format(
            "true" if summary["complete"] else "false"
        ),
        "- Supported root/config rows (#196 denominator): **{}** (Wave 1: {}, Wave 2: {}, Wave 3: {})".format(
            summary["rows_total"],
            summary["wave_counts"][1],
            summary["wave_counts"][2],
            summary["wave_counts"][3],
        ),
        "- Status counts: `enforcing`: {}, `reporting`: {}, `unscanned`: {}, `blocked`: {}, `excluded`: {}".format(
            summary["status_counts"]["enforcing"],
            summary["status_counts"]["reporting"],
            summary["status_counts"]["unscanned"],
            summary["status_counts"]["blocked"],
            summary["status_counts"]["excluded"],
        ),
        "- Unresolved #196 entries (unknown): **{}**".format(len(unresolved_entries)),
        "- Active reviewed exceptions (waivers): **{}** (reported separately below)".format(
            len(waivers)
        ),
        "",
        "## Inventory disposition summary (#196 reconciliation)",
        "",
        "Every repository in `stack/workspaces.json` (`{}` scope, **{}** total) is accounted for:".format(
            scope, len(repos_in_scope)
        ),
        "",
        "- Active repositories with workspace roots tracked in the rollout table below: **{}** ({} workspace roots)".format(
            len(active_with_roots), summary["rows_total"]
        ),
        "- Active repositories with all manifests explicitly excluded in #196: **{}** ({})".format(
            len(active_without_roots),
            ", ".join("`{}`".format(r["name"]) for r in active_without_roots) or "none",
        ),
        "- Archived repositories (exempt): **{}**".format(len(archived_repos)),
        "- Repositories without Cargo manifests (exempt): **{}**".format(len(no_cargo_repos)),
        "- Inaccessible / unknown repositories: **{}**".format(len(inaccessible_repos)),
        "- Unresolved / unknown entries: **{}**".format(len(unresolved_entries)),
        "",
    ]

    for wave in VALID_WAVES:
        wave_title = {
            1: "Wave 1: Pilot consumers (`tenferro-rs`, `tensor4all-rs`)",
            2: "Wave 2: Core CPU stack and managed low-level providers/devices",
            3: "Wave 3: `tenferro-sci-rs`, examples, benchmarks, bindings and remaining Rust roots",
        }[wave]
        lines.append("## {}".format(wave_title))
        lines.append("")
        lines.append(
            "| Repo | Root | Config | Lock | Status | Checker/inventory rev | Evidence URL | Target workflow | Next action |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in matrix["rows"]:
            if row["wave"] != wave:
                continue
            status_cell = "`{}`".format(row["status"])
            if row["status"] == "blocked" and row.get("blocked"):
                b = row["blocked"]
                status_cell = "`blocked` ({}; owner {}; {})".format(
                    b["reason"], b["owner"], b["issue"]
                )
            elif row["status"] == "excluded" and row.get("exclusion_reason"):
                status_cell = "`excluded` ({})".format(row["exclusion_reason"])
            rev = (
                "`{}`".format(row["checker_inventory_revision"][:12])
                if row.get("checker_inventory_revision")
                else "—"
            )
            ev = row.get("evidence_url") or "—"
            wf = "`{}`".format(row.get("target_workflow") or "—")
            lines.append(
                "| `{}` | `{}` | `{}` (`{}`) | `{}` | {} | {} | {} | {} | {} |".format(
                    row["repo"],
                    row["root"],
                    row["configuration"],
                    row["target"],
                    row["lock_policy"],
                    status_cell,
                    rev,
                    ev,
                    wf,
                    row["next_action"],
                )
            )
        lines.append("")

    lines.append("## Unknown or blocked inventory entries")
    lines.append("")
    blocked_rows = [r for r in matrix["rows"] if r["status"] == "blocked"]
    if not unresolved_entries and not blocked_rows:
        lines.append("None currently recorded.")
    else:
        for item in unresolved_entries:
            lines.append(
                "- Unknown (#196 unresolved): `{}` `{}` — {}".format(
                    item.get("repo"), item.get("manifest"), item.get("reason")
                )
            )
        for row in blocked_rows:
            b = row["blocked"]
            lines.append(
                "- Blocked: `{}` `{}` (`{}`) — {} (owner {}, {})".format(
                    row["repo"],
                    row["root"],
                    row["configuration"],
                    b["reason"],
                    b["owner"],
                    b["issue"],
                )
            )
    lines.append("")

    lines.append("## Active exceptions (temporary waivers)")
    lines.append("")
    lines.append(
        "Exceptions are tracked separately in `stack/waivers.json` (schema 1) and are "
        "bound to exact `(repo, root, configuration, name, version/source set)` with "
        "UTC expiry and deletion condition. Expired or broadened exceptions always fail."
    )
    lines.append("")
    if not waivers:
        lines.append("No active exceptions.")
    else:
        lines.append(
            "| Repo | Root | Config | Package | Exact instances | Owner | Expires (UTC) | Tracking | Deletion condition |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for w in waivers:
            insts = ", ".join(
                "`{}@{}`".format(i["version"], i["source"]) for i in w["instances"]
            )
            lines.append(
                "| `{}` | `{}` | `{}` | `{}` | {} | `{}` | `{}` | {} | {} |".format(
                    w["repo"],
                    w["root"],
                    w["configuration"],
                    w["name"],
                    insts,
                    w["owner"],
                    w["expires_at"],
                    w["tracking_url"],
                    w["deletion_condition"],
                )
            )
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate, initialize or render the #197 single-version rollout matrix."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("init", "render", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--workspaces", default="stack/workspaces.json")
        p.add_argument("--matrix", default="stack/rollout-matrix.json")
        p.add_argument("--waivers", default="stack/waivers.json")
        p.add_argument("--markdown-out", default="stack/rollout-matrix.md")
        p.add_argument("--scope", choices=("public", "private"), default="public")
        if name == "validate":
            p.add_argument(
                "--check-markdown",
                action="store_true",
                help="also verify --markdown-out matches the rendered output",
            )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        workspaces = _load_json(args.workspaces)
        waivers = load_waivers(args.waivers)
        if args.command == "init":
            matrix = build_initial_matrix(workspaces, scope=args.scope)
            with open(args.matrix, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(matrix, indent=2, sort_keys=True) + "\n")
            md = render_markdown(matrix, workspaces, waivers)
            with open(args.markdown_out, "w", encoding="utf-8") as handle:
                handle.write(md)
            return 0
        matrix = _load_json(args.matrix)
        if args.command == "render":
            md = render_markdown(matrix, workspaces, waivers)
            with open(args.markdown_out, "w", encoding="utf-8") as handle:
                handle.write(md)
            return 0
        summary = validate_matrix(matrix, workspaces, waivers)
        if args.check_markdown:
            expected_md = render_markdown(matrix, workspaces, waivers)
            try:
                with open(args.markdown_out, "r", encoding="utf-8") as handle:
                    actual_md = handle.read()
            except OSError as exc:
                raise MatrixError("cannot read {}: {}".format(args.markdown_out, exc))
            if actual_md != expected_md:
                raise MatrixError(
                    "{} is out of date; re-run scripts/stack/rollout_matrix.py render".format(
                        args.markdown_out
                    )
                )
        sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        return 0
    except (MatrixError, CheckError) as exc:
        sys.stderr.write("error: {}\n".format(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
