"""Core logic for the offline Cargo single-version checker.

The module is deliberately stdlib-only and deterministic.  Cargo is only used
to resolve an already locked, offline workspace; all graph selection, joining
and reporting happens here.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = 1
CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")
TARGET_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


class CheckError(Exception):
    """An input, resolution or join error that must produce exit status 2."""


def parse_features(value: Optional[str]) -> List[str]:
    if value is None:
        return []
    parts = [part for part in re.split(r"[,\s]+", value.strip()) if part]
    return sorted(set(parts))


def validate_target(target: str) -> str:
    if not target or target == "all" or not TARGET_RE.match(target):
        raise CheckError(
            "target must be one explicit Cargo target triple (not empty and not 'all'): {!r}".format(
                target
            )
        )
    return target


def load_inventory(path: str) -> List[str]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        raise CheckError("inventory file not found: {}".format(path))
    except (OSError, ValueError) as exc:
        raise CheckError("cannot read inventory {}: {}".format(path, exc))

    if not isinstance(raw, dict):
        raise CheckError("inventory must be a JSON object")
    if set(raw.keys()) != {"schema", "packages"}:
        raise CheckError("inventory must contain exactly the keys 'schema' and 'packages'")
    schema = raw.get("schema")
    if isinstance(schema, bool) or schema != SCHEMA:
        raise CheckError("unsupported inventory schema: {!r} (expected 1)".format(schema))
    packages = raw.get("packages")
    if not isinstance(packages, list):
        raise CheckError("inventory 'packages' must be a list")
    if not packages:
        raise CheckError("inventory 'packages' must not be empty")
    seen = set()
    result = []
    for item in packages:
        if not isinstance(item, str) or not item:
            raise CheckError("inventory package names must be nonempty strings")
        if not PACKAGE_NAME_RE.match(item):
            raise CheckError("invalid canonical Cargo package name in inventory: {!r}".format(item))
        if item in seen:
            raise CheckError("duplicate package name in inventory: {!r}".format(item))
        seen.add(item)
        result.append(item)
    return sorted(result)


def run_cargo(args: Sequence[str], cwd: str) -> Tuple[int, str, str]:
    env = os.environ.copy()
    env["CARGO_TERM_COLOR"] = "never"
    env["CARGO_NET_OFFLINE"] = "true"
    cargo = shutil.which("cargo")
    if cargo is None:
        raise CheckError("cargo executable not found on PATH")
    try:
        proc = subprocess.run(
            [cargo] + list(args),
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        raise CheckError("cargo timed out: {}".format(" ".join(args)))
    except OSError as exc:
        raise CheckError("failed to run cargo: {}".format(exc))
    return proc.returncode, proc.stdout, proc.stderr


def _feature_args(features: Sequence[str], default_features: bool) -> List[str]:
    args = []
    if features:
        args.extend(["--features", ",".join(features)])
    if not default_features:
        args.append("--no-default-features")
    return args


def run_metadata(
    manifest_path: str,
    target: str,
    features: Sequence[str],
    default_features: bool,
) -> dict:
    cwd = os.path.dirname(manifest_path) or "."
    args = [
        "metadata",
        "--format-version",
        "1",
        "--filter-platform",
        target,
        "--locked",
        "--offline",
    ] + _feature_args(features, default_features)
    args.extend(["--manifest-path", manifest_path])
    code, out, err = run_cargo(args, cwd)
    if code != 0:
        raise CheckError(
            "cargo metadata failed (exit {}): {}".format(code, _trim_diag(err))
        )
    try:
        data = json.loads(out)
    except ValueError as exc:
        raise CheckError("cargo metadata did not return valid JSON: {}".format(exc))
    if not isinstance(data, dict) or "packages" not in data or "resolve" not in data:
        raise CheckError("cargo metadata output is missing packages or resolve")
    return data


def run_tree(
    manifest_path: str,
    target: str,
    features: Sequence[str],
    default_features: bool,
) -> str:
    cwd = os.path.dirname(manifest_path) or "."
    args = [
        "tree",
        "--workspace",
        "-e",
        "normal",
        "--target",
        target,
        "--prefix",
        "depth",
        "--format",
        "{p}",
        "--locked",
        "--offline",
    ] + _feature_args(features, default_features)
    args.extend(["--manifest-path", manifest_path])
    code, out, err = run_cargo(args, cwd)
    if code != 0:
        raise CheckError("cargo tree failed (exit {}): {}".format(code, _trim_diag(err)))
    return out


def _trim_diag(text: str, limit: int = 800) -> str:
    text = " ".join(text.strip().split())
    if len(text) > limit:
        return text[:limit] + "..."
    return text


TREE_LINE_RE = re.compile(r"^(\d+)(\S.*)$")
TREE_PKG_RE = re.compile(r"^(\S+) v([^\s()]+)(?: \((proc-macro)\))?(?: \((.*)\))?$")


def parse_tree(text: str) -> List[dict]:
    """Parse ``cargo tree --prefix depth --format '{p}'`` output.

    Each entry is ``{"depth", "name", "version", "hint", "repeated"}``.
    Blank lines between workspace roots are ignored.
    """
    entries = []
    previous_depth = None
    for raw_line in text.splitlines():
        if not raw_line.strip():
            previous_depth = None
            continue
        match = TREE_LINE_RE.match(raw_line.rstrip())
        if not match:
            raise CheckError("unrecognized cargo tree line: {!r}".format(raw_line))
        depth = int(match.group(1))
        rest = match.group(2)
        repeated = False
        if rest.endswith(" (*)"):
            repeated = True
            rest = rest[: -len(" (*)")]
        elif rest == "(*)":
            raise CheckError("cargo tree line has no package before '(*)': {!r}".format(raw_line))
        pkg_match = TREE_PKG_RE.match(rest)
        if not pkg_match:
            raise CheckError("unrecognized cargo tree package display: {!r}".format(rest))
        if previous_depth is not None and depth > previous_depth + 1:
            raise CheckError(
                "cargo tree depth jumped from {} to {} at {!r}".format(
                    previous_depth, depth, raw_line
                )
            )
        if depth == 0 or previous_depth is None:
            if depth != 0:
                raise CheckError("cargo tree must start each root at depth 0")
        entries.append(
            {
                "depth": depth,
                "name": pkg_match.group(1),
                "version": pkg_match.group(2),
                "hint": pkg_match.group(4),
                "repeated": repeated,
            }
        )
        previous_depth = depth
    if not entries:
        raise CheckError("cargo tree produced no packages")
    return entries


def _real(path: str) -> str:
    return os.path.realpath(path)


def _hint_matches(pkg: dict, hint: Optional[str]) -> bool:
    source = pkg.get("source")
    if source is None:
        if hint is None:
            return False
        expected = os.path.dirname(pkg.get("manifest_path") or "")
        if not expected:
            return False
        return _real(hint) == _real(expected)
    if source == CRATES_IO_SOURCE:
        return hint is None
    if hint is None:
        return False
    if hint == source:
        return True
    if source.startswith("git+"):
        source_url = source[len("git+"):]
        if source_url == hint:
            return True
        if "#" in source_url and "#" in hint:
            source_base, source_rev = source_url.rsplit("#", 1)
            hint_base, hint_rev = hint.rsplit("#", 1)
            if source_base == hint_base and len(hint_rev) >= 7 and source_rev.startswith(hint_rev):
                return True
    return False


def _resolve_packages(data: dict) -> Tuple[Dict[str, dict], Dict[str, dict], Dict[str, dict]]:
    packages_by_id = {}
    for pkg in data.get("packages", []):
        pkg_id = pkg.get("id")
        if not isinstance(pkg_id, str):
            raise CheckError("cargo metadata package has no string id")
        if pkg_id in packages_by_id:
            raise CheckError("duplicate package id in cargo metadata: {}".format(pkg_id))
        packages_by_id[pkg_id] = pkg
    resolve = data.get("resolve")
    if not isinstance(resolve, dict):
        raise CheckError("cargo metadata has no resolve object")
    nodes_by_id = {}
    for node in resolve.get("nodes", []):
        node_id = node.get("id")
        if not isinstance(node_id, str):
            raise CheckError("cargo metadata resolve node has no string id")
        nodes_by_id[node_id] = node
    workspace_members = data.get("workspace_members")
    if not isinstance(workspace_members, list) or not workspace_members:
        raise CheckError("cargo metadata has no workspace_members")
    roots = {}
    for root_id in workspace_members:
        if root_id not in packages_by_id:
            raise CheckError("workspace member missing from metadata packages: {}".format(root_id))
        roots[root_id] = packages_by_id[root_id]
    return packages_by_id, nodes_by_id, roots


def _normal_edges(node: dict, child_id: str) -> List[Tuple[str, object]]:
    edges = set()
    for dep in node.get("deps", []):
        if dep.get("pkg") != child_id:
            continue
        name = dep.get("name")
        if not isinstance(name, str):
            continue
        for kind in dep.get("dep_kinds") or []:
            if kind.get("kind") in (None, "normal"):
                edges.add((name, kind.get("target")))
    return sorted(edges, key=lambda item: (item[0], item[1] is not None, str(item[1])))


def _normalize_alias(name: str) -> str:
    return name.replace("-", "_")


def _edge_requirements(
    parent_pkg: dict, child_pkg: dict, edges: Sequence[Tuple[str, object]]
) -> List[str]:
    """Return the matching normal manifest declarations for one tree edge."""
    child_name = child_pkg.get("name")
    edge_alias_targets = {
        (_normalize_alias(alias), target) for alias, target in edges
    }
    candidates = [
        decl
        for decl in parent_pkg.get("dependencies", [])
        if decl.get("name") == child_name and decl.get("kind") in (None, "normal")
    ]
    matched = [
        decl
        for decl in candidates
        if (
            _normalize_alias(decl.get("rename") or decl.get("name") or ""),
            decl.get("target"),
        )
        in edge_alias_targets
    ]
    if not matched:
        active_targets = {target for _, target in edges}
        target_matched = [
            decl for decl in candidates if decl.get("target") in active_targets
        ]
        if len(target_matched) == 1:
            # A library target name may differ from the package name, so cargo's
            # resolve dep name need not equal either the package name or the rename.
            matched = target_matched
        elif len(candidates) == 1:
            matched = candidates
    if not matched:
        raise CheckError(
            "cannot map tree edge {} -> {} to a normal manifest requirement".format(
                parent_pkg.get("id"), child_pkg.get("id")
            )
        )
    labels = []
    for decl in matched:
        req = decl.get("req")
        if not isinstance(req, str):
            continue
        if req == "*" and decl.get("path") is not None:
            label = "path"
        else:
            label = req
        labels.append(label)
    if not labels:
        raise CheckError(
            "cannot map tree edge {} -> {} to a normal manifest requirement".format(
                parent_pkg.get("id"), child_pkg.get("id")
            )
        )
    return sorted(set(labels))


def build_graph(tree_text: str, metadata: dict):
    packages_by_id, nodes_by_id, roots = _resolve_packages(metadata)
    entries = parse_tree(tree_text)
    by_name_version = {}
    for pkg in packages_by_id.values():
        key = (pkg.get("name"), pkg.get("version"))
        by_name_version.setdefault(key, []).append(pkg)

    def resolve_entry(entry: dict) -> dict:
        key = (entry["name"], entry["version"])
        candidates = by_name_version.get(key, [])
        matched = [pkg for pkg in candidates if _hint_matches(pkg, entry["hint"])]
        if not matched:
            raise CheckError(
                "cannot join cargo tree package {} v{} (source hint {!r}) to metadata".format(
                    entry["name"], entry["version"], entry["hint"]
                )
            )
        if len(matched) > 1:
            ids = sorted(str(pkg.get("id")) for pkg in matched)
            raise CheckError(
                "ambiguous metadata join for {} v{} (source hint {!r}): {}".format(
                    entry["name"], entry["version"], entry["hint"], ", ".join(ids)
                )
            )
        return matched[0]

    # stack[d] is the package id at that depth in the current root subtree.
    stack: Dict[int, dict] = {}
    edges: Dict[str, List[str]] = {}
    seen_roots = set()
    requirements: Dict[Tuple[str, str], List[str]] = {}
    expanded = set()

    for entry in entries:
        depth = entry["depth"]
        pkg = resolve_entry(entry)
        pkg_id = pkg["id"]
        if entry["repeated"] and pkg_id not in expanded:
            raise CheckError(
                "cargo tree repeated subtree (*) for {} has no earlier expansion".format(
                    pkg_id
                )
            )
        if depth == 0:
            stack = {0: pkg}
            seen_roots.add(pkg_id)
            if pkg_id not in roots:
                raise CheckError(
                    "depth-zero tree root {} is not a workspace member".format(pkg_id)
                )
            if not entry["repeated"]:
                expanded.add(pkg_id)
            continue
        parent = stack.get(depth - 1)
        if parent is None:
            raise CheckError("cargo tree child has no parent at depth {}".format(depth))
        parent_id = parent["id"]
        # Validate the edge against metadata's active normal resolve edges.
        parent_node = nodes_by_id.get(parent_id)
        if parent_node is None:
            raise CheckError("parent {} missing from metadata resolve".format(parent_id))
        normal_edges = _normal_edges(parent_node, pkg_id)
        if not normal_edges:
            raise CheckError(
                "cargo tree edge {} -> {} is not a normal edge in cargo metadata".format(
                    parent_id, pkg_id
                )
            )
        labels = _edge_requirements(packages_by_id[parent_id], pkg, normal_edges)
        edge_key = (parent_id, pkg_id)
        if edge_key in requirements:
            requirements[edge_key] = sorted(set(requirements[edge_key]) | set(labels))
        else:
            requirements[edge_key] = labels
        children = edges.setdefault(parent_id, [])
        if pkg_id not in children:
            children.append(pkg_id)
        stack[depth] = pkg
        for stale in [d for d in stack if d > depth]:
            del stack[stale]
        if not entry["repeated"]:
            expanded.add(pkg_id)

    missing_roots = sorted(set(roots) - seen_roots)
    if missing_roots:
        raise CheckError(
            "cargo tree did not print workspace root(s): {}".format(", ".join(missing_roots))
        )
    for children in edges.values():
        children.sort()
    return packages_by_id, roots, edges, requirements


def shortest_paths(roots: Dict[str, dict], edges: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Multi-source BFS, breaking equal-length ties lexically by package ID."""
    import heapq

    best: Dict[str, Tuple[int, Tuple[str, ...]]] = {}
    heap = []
    for root_id in sorted(roots):
        path = (root_id,)
        state = (1, path)
        best[root_id] = state
        heapq.heappush(heap, (1, path, root_id))
    while heap:
        length, path, node_id = heapq.heappop(heap)
        if best.get(node_id) != (length, path):
            continue
        for child_id in edges.get(node_id, []):
            child_path = path + (child_id,)
            candidate = (length + 1, child_path)
            current = best.get(child_id)
            if current is None or candidate < current:
                best[child_id] = candidate
                heapq.heappush(heap, (candidate[0], candidate[1], child_id))
    return {node_id: list(state[1]) for node_id, state in best.items()}


def evaluate(
    manifest_path: str,
    inventory_packages: Sequence[str],
    target: str,
    features: Sequence[str],
    default_features: bool,
    metadata: Optional[dict] = None,
    tree_text: Optional[str] = None,
) -> dict:
    manifest_path = os.path.abspath(manifest_path)
    if not os.path.isfile(manifest_path):
        raise CheckError("manifest path not found: {}".format(manifest_path))
    if metadata is None:
        metadata = run_metadata(manifest_path, target, features, default_features)
    if tree_text is None:
        tree_text = run_tree(manifest_path, target, features, default_features)
    packages_by_id, roots, edges, edge_requirements = build_graph(tree_text, metadata)
    paths = shortest_paths(roots, edges)

    managed = set(inventory_packages)
    for pkg in roots.values():
        name = pkg.get("name")
        if isinstance(name, str):
            managed.add(name)

    reachable_names = {}
    for pkg_id in paths:
        pkg = packages_by_id[pkg_id]
        name = pkg.get("name")
        if name in managed:
            reachable_names.setdefault(name, []).append(pkg_id)

    duplicates = []
    for name in sorted(reachable_names):
        ids = sorted(set(reachable_names[name]))
        if len(ids) < 2:
            continue
        instances = []
        for pkg_id in ids:
            pkg = packages_by_id[pkg_id]
            path = paths[pkg_id]
            if len(path) > 1:
                reqs = edge_requirements.get((path[-2], pkg_id), [])
            else:
                reqs = []
            instances.append(
                {
                    "id": pkg_id,
                    "version": pkg.get("version"),
                    "source": pkg.get("source"),
                    "path": path,
                    "requirements": list(reqs),
                }
            )
        duplicates.append({"name": name, "instances": instances})

    return {
        "schema": SCHEMA,
        "status": "duplicate" if duplicates else "clean",
        "target": target,
        "features": list(features),
        "default_features": bool(default_features),
        "checked": sorted(reachable_names),
        "duplicates": duplicates,
        "errors": [],
    }


def error_result(
    target: Optional[str],
    features: Optional[Sequence[str]],
    default_features: Optional[bool],
    message: str,
) -> dict:
    return {
        "schema": SCHEMA,
        "status": "error",
        "target": target,
        "features": list(features or []),
        "default_features": default_features,
        "checked": [],
        "duplicates": [],
        "errors": [message],
    }


def render_text(result: dict) -> str:
    lines = [
        "status: {}".format(result["status"]),
        "target: {}".format(result["target"]),
        "features: {}".format(",".join(result["features"]) if result["features"] else "(none)"),
        "default_features: {}".format(
            "true" if result["default_features"] else "false"
        ),
        "checked: {}".format(", ".join(result["checked"]) if result["checked"] else "(none)"),
    ]
    for dup in result.get("duplicates", []):
        lines.append("duplicate: {}".format(dup["name"]))
        for inst in dup["instances"]:
            reqs = ", ".join(inst["requirements"]) if inst["requirements"] else "(root)"
            lines.append("  id: {}".format(inst["id"]))
            lines.append("  version: {}".format(inst["version"]))
            lines.append("  source: {}".format(inst["source"] if inst["source"] is not None else "path"))
            lines.append("  path: {}".format(" -> ".join(inst["path"])))
            if len(inst["path"]) > 1:
                lines.append("  parent: {}".format(inst["path"][-2]))
            lines.append("  requirements: {}".format(reqs))
    for err in result.get("errors", []):
        lines.append("error: {}".format(err))
    return "\n".join(lines) + "\n"
