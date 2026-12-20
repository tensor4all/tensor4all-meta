#!/usr/bin/env python3
"""Read-only downstream dependency migration audit (issue #198).

The audit freezes registry metadata, consumer revisions, configurations, lock
and policy digests for one run, scans locked consumer graphs with the #195
checker in disposable copies, separately probes fresh published-version
consumers in scratch directories, and simulates bounded fixes without editing
any tracked manifest, lock or shared Cargo configuration.

Only the Python standard library, Git and the Cargo CLI are used.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import itertools
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = 1
CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")
TARGET_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
SEMVER_RE = re.compile(
    r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)


class AuditError(Exception):
    def __init__(self, message: str, reason_code: str = "invalid_input"):
        super().__init__(message)
        self.reason_code = reason_code


# ---------------------------------------------------------------------------
# Deterministic utilities


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_value(value) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def parse_utc(value: str, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise AuditError("{} must be a non-empty UTC timestamp".format(field))
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise AuditError("{} is not an ISO-8601 UTC timestamp: {}".format(field, value))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_semver(version: str) -> Tuple[int, int, int, Tuple]:
    match = SEMVER_RE.match(version)
    if not match:
        raise AuditError("invalid semantic version: {!r}".format(version))
    prerelease = match.group(4)
    pre_parts: Tuple = ()
    if prerelease:
        pre_parts = tuple(
            (0, int(part)) if part.isdigit() else (1, part)
            for part in prerelease.split(".")
        )
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)), pre_parts)


def is_prerelease(version: str) -> bool:
    try:
        return bool(parse_semver(version)[3])
    except AuditError:
        return False


def compare_versions(left: str, right: str) -> int:
    a = parse_semver(left)
    b = parse_semver(right)
    for i in range(3):
        if a[i] != b[i]:
            return -1 if a[i] < b[i] else 1
    # No prerelease sorts after a prerelease of the same core version.
    if not a[3] and not b[3]:
        return 0
    if not a[3]:
        return 1
    if not b[3]:
        return -1
    for pa, pb in zip(a[3], b[3]):
        if pa == pb:
            continue
        if pa[0] != pb[0]:
            # numeric identifiers sort before lexical identifiers
            return -1 if pa[0] < pb[0] else 1
        return -1 if pa[1] < pb[1] else 1
    if len(a[3]) == len(b[3]):
        return 0
    return -1 if len(a[3]) < len(b[3]) else 1


def _partial_version(parts: List[str]) -> Tuple[int, int, int, int]:
    """Return (major, minor, patch, specified_components)."""
    nums = []
    for part in parts[:3]:
        if part in ("x", "X", "*"):
            break
        try:
            nums.append(int(part))
        except ValueError as exc:
            raise AuditError("invalid requirement version part: {!r}".format(part)) from exc
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2], len(nums))


def _caret_upper(major: int, minor: int, patch: int, specified: int) -> Tuple[int, int, int]:
    if major > 0:
        return (major + 1, 0, 0)
    if minor > 0 or specified >= 2:
        return (0, minor + 1, 0)
    return (0, 0, patch + 1)


def _cmp_core(version: str, core: Tuple[int, int, int]) -> int:
    v = parse_semver(version)
    v_core = (v[0], v[1], v[2])
    if v_core < core:
        return -1
    if v_core > core:
        return 1
    return 0


def requirement_matches(req: str, version: str) -> bool:
    """Small Cargo-compatible semver requirement evaluator (stdlib only)."""
    if not isinstance(req, str) or not req.strip():
        raise AuditError("empty requirement")
    try:
        parse_semver(version)
    except AuditError:
        return False
    if is_prerelease(version):
        # Prerelease candidates are excluded by default before matching.
        return False
    clauses = [part.strip() for part in req.split(",") if part.strip()]
    if not clauses:
        return True
    for clause in clauses:
        if clause in ("*", "x", "X"):
            continue
        op = ""
        rest = clause
        for candidate in (">=", "<=", ">", "<", "=", "^", "~"):
            if rest.startswith(candidate):
                op = candidate
                rest = rest[len(candidate):].strip()
                break
        # Split off prerelease/build before partial parsing.
        main = rest.split("-", 1)[0].split("+", 1)[0]
        raw_parts = main.split(".")
        wildcard = any(p in ("*", "x", "X") for p in raw_parts)
        if wildcard or len(raw_parts) < 3:
            specified = 0
            clean_parts = []
            for part in raw_parts:
                if part in ("*", "x", "X"):
                    break
                clean_parts.append(part)
            major, minor, patch, specified = _partial_version(clean_parts)
        else:
            major, minor, patch, specified = _partial_version(raw_parts)
        low_core = (major, minor, patch)
        cmp_low = _cmp_core(version, low_core)
        if op == "=":
            if specified >= 3:
                if compare_versions(version, "{}.{}.{}".format(major, minor, patch)) != 0:
                    return False
            elif specified == 2:
                v = parse_semver(version)
                if (v[0], v[1]) != (major, minor):
                    return False
            else:
                v = parse_semver(version)
                if v[0] != major:
                    return False
        elif op == "^":
            if cmp_low < 0:
                return False
            upper = _caret_upper(major, minor, patch, specified)
            if _cmp_core(version, upper) >= 0:
                return False
        elif op == "~":
            if cmp_low < 0:
                return False
            if specified >= 2:
                upper = (major, minor + 1, 0)
            else:
                upper = (major + 1, 0, 0)
            if _cmp_core(version, upper) >= 0:
                return False
        elif op == ">=":
            if cmp_low < 0:
                return False
        elif op == ">":
            if cmp_low <= 0:
                return False
        elif op == "<=":
            if cmp_low > 0:
                return False
        elif op == "<":
            if cmp_low >= 0:
                return False
        else:
            # Bare requirement uses caret semantics, matching Cargo.
            if cmp_low < 0:
                return False
            upper = _caret_upper(major, minor, patch, specified)
            if _cmp_core(version, upper) >= 0:
                return False
    return True


def read_json(path: pathlib.Path, label: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise AuditError("{} not found: {}".format(label, path))
    except (OSError, ValueError) as exc:
        raise AuditError("cannot read {} {}: {}".format(label, path, exc))


def write_json(path: pathlib.Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Input validation


def load_registry(path: pathlib.Path) -> dict:
    raw = read_json(path, "registry snapshot")
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise AuditError("registry snapshot must be an object with schema 1")
    crates = raw.get("crates")
    if not isinstance(crates, dict) or not crates:
        raise AuditError("registry snapshot 'crates' must be a nonempty object")
    renames = raw.get("renames", {})
    if not isinstance(renames, dict):
        raise AuditError("registry 'renames' must be an object")
    normalized = {
        "schema": SCHEMA,
        "source": raw.get("source", "fixture"),
        "renames": dict(renames),
        "crates": {},
    }
    for name, entry in crates.items():
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise AuditError("invalid registry package name: {!r}".format(name))
        if not isinstance(entry, dict) or not isinstance(entry.get("versions"), list):
            raise AuditError("registry crate {} must have a versions list".format(name))
        versions = []
        seen = set()
        for ver in entry["versions"]:
            if not isinstance(ver, dict):
                raise AuditError("registry version entry for {} must be an object".format(name))
            version = ver.get("version")
            if not isinstance(version, str) or not version:
                raise AuditError("registry version for {} is missing".format(name))
            parse_semver(version)
            if version in seen:
                raise AuditError("duplicate registry version {}@{}".format(name, version))
            seen.add(version)
            yanked = bool(ver.get("yanked", False))
            deps = normalize_dependencies(ver.get("requirements", {}), renames)
            features = ver.get("features", {})
            if not isinstance(features, dict):
                raise AuditError("features for {}@{} must be an object".format(name, version))
            source = ver.get("source", CRATES_IO_SOURCE)
            if not isinstance(source, str) or not source:
                raise AuditError("invalid source for {}@{}".format(name, version))
            versions.append(
                {
                    "version": version,
                    "yanked": yanked,
                    "dependencies": deps,
                    "features": features,
                    "source": source,
                }
            )
        normalized["crates"][name] = {"versions": versions}
    for old, new in renames.items():
        if not isinstance(old, str) or not isinstance(new, str):
            raise AuditError("registry renames must map strings to strings")
        if new not in normalized["crates"]:
            raise AuditError("rename target {} is not in the registry".format(new))
    return normalized


def normalize_dependencies(value, renames: Dict[str, str]) -> List[dict]:
    if value is None:
        return []
    deps: List[dict] = []
    if isinstance(value, dict):
        items = list(value.items())
        for key, spec in items:
            deps.append(_normalize_dep(key, spec, renames))
    elif isinstance(value, list):
        for spec in value:
            if not isinstance(spec, dict):
                raise AuditError("dependency entries must be objects")
            key = spec.get("alias") or spec.get("name") or spec.get("package")
            deps.append(_normalize_dep(key, spec, renames))
    else:
        raise AuditError("requirements must be an object or list")
    deps.sort(
        key=lambda item: (
            item["alias"],
            item["package"],
            item.get("target") or "",
            bool(item.get("optional", False)),
        )
    )
    return deps


def _normalize_dep(key, spec, renames: Dict[str, str]) -> dict:
    if not isinstance(key, str) or not key:
        raise AuditError("dependency alias must be a nonempty string")
    if isinstance(spec, str):
        spec = {"req": spec}
    if not isinstance(spec, dict):
        raise AuditError("dependency {} must be a requirement string or object".format(key))
    package = spec.get("package") or renames.get(key, key)
    if not isinstance(package, str) or not package:
        raise AuditError("dependency {} has no package".format(key))
    package = renames.get(package, package)
    req = spec.get("req", spec.get("version", "*"))
    if not isinstance(req, str) or not req:
        raise AuditError("dependency {} has no requirement".format(key))
    features = spec.get("features", [])
    if not isinstance(features, list) or any(not isinstance(f, str) for f in features):
        raise AuditError("dependency {} features must be a list of strings".format(key))
    target = spec.get("target")
    if target is not None and not isinstance(target, str):
        raise AuditError("dependency {} target must be a string or null".format(key))
    kind = spec.get("kind", "normal")
    if not isinstance(kind, str) or not kind:
        raise AuditError("dependency {} kind must be a string".format(key))
    return {
        "alias": key,
        "package": package,
        "req": req,
        "features": sorted(set(features)),
        "default_features": bool(spec.get("default_features", True)),
        "optional": bool(spec.get("optional", False)),
        "target": target,
        "kind": kind,
        "source": spec.get("source", CRATES_IO_SOURCE),
    }


def load_policy(requirements_path: Optional[pathlib.Path], exceptions_path: Optional[pathlib.Path]):
    requirements = []
    exceptions = []
    if requirements_path is not None and requirements_path.exists():
        raw = read_json(requirements_path, "requirements policy")
        if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
            raise AuditError("requirements policy must be an object with schema 1")
        rows = raw.get("requirements", [])
        if not isinstance(rows, list):
            raise AuditError("requirements policy 'requirements' must be a list")
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise AuditError("requirement rows must be objects")
            rid = row.get("id")
            if not isinstance(rid, str) or not rid or rid in seen:
                raise AuditError("requirement id must be unique and nonempty")
            seen.add(rid)
            package = row.get("package")
            if not isinstance(package, str) or not NAME_RE.match(package):
                raise AuditError("requirement {} has invalid package".format(rid))
            consumers = row.get("consumers", ["*"])
            configurations = row.get("configurations", ["*"])
            if not isinstance(consumers, list) or not consumers or any(
                not isinstance(c, str) or not c for c in consumers
            ):
                raise AuditError("requirement {} consumers must be a nonempty list".format(rid))
            if not isinstance(configurations, list) or not configurations or any(
                not isinstance(c, str) or not c for c in configurations
            ):
                raise AuditError(
                    "requirement {} configurations must be a nonempty list".format(rid)
                )
            for field in ("reference", "owner"):
                if not isinstance(row.get(field), str) or not row.get(field):
                    raise AuditError("requirement {} requires {}".format(rid, field))
            if "due" in row and row["due"] is not None:
                parse_utc(row["due"], "requirement {} due".format(rid))
            kind = row.get("kind")
            if kind is None:
                kind = "migration" if row.get("migration_target") is not None else "minimum"
            if kind == "minimum":
                if not isinstance(row.get("release_line"), str) or not row["release_line"]:
                    raise AuditError(
                        "minimum requirement {} requires release_line".format(rid)
                    )
                if not isinstance(row.get("minimum_fixed_version"), str):
                    raise AuditError(
                        "minimum requirement {} requires minimum_fixed_version".format(rid)
                    )
                parse_semver(row["minimum_fixed_version"])
            elif kind == "migration":
                target = row.get("migration_target")
                if isinstance(target, str):
                    target = {package: target}
                if not isinstance(target, dict) or not target:
                    raise AuditError(
                        "migration requirement {} requires migration_target".format(rid)
                    )
                for pkg, target_ver in target.items():
                    if not isinstance(pkg, str) or pkg not in {package} and not NAME_RE.match(pkg):
                        raise AuditError("migration requirement {} has invalid package".format(rid))
                    if not isinstance(target_ver, str):
                        raise AuditError("migration targets must be version strings")
                    parse_semver(target_ver)
            else:
                raise AuditError("requirement {} has unsupported kind {!r}".format(rid, kind))
            normalized = dict(row)
            normalized["kind"] = kind
            normalized["source"] = row.get("source", CRATES_IO_SOURCE)
            requirements.append(normalized)
    if exceptions_path is not None and exceptions_path.exists():
        raw = read_json(exceptions_path, "exceptions policy")
        if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
            raise AuditError("exceptions policy must be an object with schema 1")
        rows = raw.get("exceptions", [])
        if not isinstance(rows, list):
            raise AuditError("exceptions policy 'exceptions' must be a list")
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise AuditError("exception rows must be objects")
            eid = row.get("id")
            if not isinstance(eid, str) or not eid or eid in seen:
                raise AuditError("exception id must be unique and nonempty")
            seen.add(eid)
            for field in ("consumer", "root", "configuration", "managed_name", "owner", "reason",
                          "tracking", "expiry", "removal_condition"):
                if not isinstance(row.get(field), str) or not row.get(field):
                    raise AuditError("exception {} requires {}".format(eid, field))
            parse_utc(row["expiry"], "exception {} expiry".format(eid))
            ids = row.get("ids", row.get("versions_and_sources"))
            if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
                raise AuditError("exception {} requires a nonempty ids list".format(eid))
            normalized = {key: value for key, value in row.items()
                          if key != "versions_and_sources"}
            normalized["ids"] = list(ids)
            exceptions.append(normalized)
    return requirements, exceptions


def load_config(path: pathlib.Path) -> dict:
    raw = read_json(path, "audit config")
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise AuditError("audit config must be an object with schema 1")
    for field in ("consumers", "registry", "inventory"):
        if field not in raw:
            raise AuditError("audit config requires {}".format(field))
    consumers = raw["consumers"]
    if not isinstance(consumers, list) or not consumers:
        raise AuditError("audit config 'consumers' must be a nonempty list")
    seen = set()
    for consumer in consumers:
        if not isinstance(consumer, dict):
            raise AuditError("consumer entries must be objects")
        cid = consumer.get("id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise AuditError("consumer id must be unique and nonempty")
        seen.add(cid)
        for field in ("root", "sha", "checkout", "manifest"):
            if not isinstance(consumer.get(field), str) or not consumer.get(field):
                raise AuditError("consumer {} requires {}".format(cid, field))
        configs = consumer.get("configurations")
        if not isinstance(configs, list) or not configs:
            raise AuditError("consumer {} requires configurations".format(cid))
        cseen = set()
        for config in configs:
            if not isinstance(config, dict):
                raise AuditError("configuration entries must be objects")
            cfid = config.get("id")
            if not isinstance(cfid, str) or not cfid or cfid in cseen:
                raise AuditError("configuration id must be unique per consumer")
            cseen.add(cfid)
            target = config.get("target")
            if not isinstance(target, str) or not TARGET_RE.match(target) or target == "all":
                raise AuditError("configuration {} needs one explicit target".format(cfid))
            features = config.get("features", [])
            if not isinstance(features, list) or any(not isinstance(f, str) for f in features):
                raise AuditError("configuration features must be a list of strings")
            if not isinstance(config.get("default_features", True), bool):
                raise AuditError("configuration default_features must be boolean")
        if "scope" in consumer and consumer["scope"] not in ("public", "private"):
            raise AuditError("consumer scope must be public or private")
    if "cargo_home" in raw and raw["cargo_home"] is not None:
        if not isinstance(raw["cargo_home"], str) or not raw["cargo_home"]:
            raise AuditError("audit config cargo_home must be a nonempty path string")
    return raw


# ---------------------------------------------------------------------------
# Registry resolution and scratch materialization


class ResolveFailure(Exception):
    def __init__(self, message, package, req, path, available=None):
        super().__init__(message)
        self.message = message
        self.package = package
        self.req = req
        self.path = path
        self.available = available or []


def _allowed_versions(registry: dict, package: str, allow_prerelease: bool) -> List[dict]:
    crate = registry["crates"].get(package)
    if crate is None:
        return []
    result = []
    for ver in crate["versions"]:
        if ver["yanked"]:
            continue
        if is_prerelease(ver["version"]) and not allow_prerelease:
            continue
        result.append(ver)
    result.sort(key=lambda item: parse_semver(item["version"]), reverse=True)
    return result


def _active_optional_deps(
    version_entry: dict,
    requested_features: Sequence[str],
    default_features: bool,
) -> set:
    """Return optional dependency aliases activated by requested/default features."""
    features_map = version_entry.get("features") or {}
    optional_aliases = {
        dep["alias"]
        for dep in version_entry.get("dependencies", [])
        if dep.get("optional")
    }
    if not optional_aliases:
        return set()
    queue: List[str] = list(requested_features or [])
    if default_features and "default" in features_map:
        queue.append("default")
    seen_features = set()
    activated = set()
    while queue:
        feat = queue.pop(0)
        if feat in seen_features:
            continue
        seen_features.add(feat)
        if feat in optional_aliases and feat not in features_map:
            activated.add(feat)
        entries = features_map.get(feat, [])
        if not isinstance(entries, list):
            continue
        for item in entries:
            if not isinstance(item, str) or not item:
                continue
            if item.startswith("dep:"):
                alias = item[4:]
                if alias in optional_aliases:
                    activated.add(alias)
            elif "/" in item:
                dep_part = item.split("/", 1)[0]
                if not dep_part.endswith("?"):
                    if dep_part in optional_aliases:
                        activated.add(dep_part)
            else:
                if item in optional_aliases:
                    activated.add(item)
                queue.append(item)
    return activated


def resolve_registry(
    registry: dict,
    roots: Sequence[dict],
    allow_prerelease: bool = False,
    ignore_external: bool = False,
) -> dict:
    """Deterministic Cargo-like resolution over the frozen registry snapshot.

    Used for bounded candidate discovery; actual clean/tested verification
    always runs Cargo offline against actual published crates in CARGO_HOME.

    Returns {"nodes": {(name, version): node}, "root_edges": [...],
    "edges": [...], "selected": {name: [versions]}}.  Nodes may have more than
    one version when constraints cannot be unified, matching Cargo's split
    possibility.
    """
    nodes: Dict[Tuple[str, str], dict] = {}
    edges: List[dict] = []
    root_edges: List[dict] = []
    queue: List[Tuple[Optional[Tuple[str, str]], dict, List[dict]]] = []
    sorted_roots = sorted(roots, key=lambda d: (d["alias"], d["package"], d["req"]))
    for dep in sorted_roots:
        queue.append((None, dep, []))

    while queue:
        parent_key, dep, path = queue.pop(0)
        if dep.get("kind", "normal") != "normal":
            continue
        package = dep["package"]
        req = dep["req"]
        path_for_error = path + [{"from": _key_label(parent_key), "alias": dep["alias"],
                                  "package": package, "requirement": req}]
        if ignore_external and parent_key is not None and package not in registry["crates"]:
            continue
        candidates = _allowed_versions(registry, package, allow_prerelease)
        matching = [v for v in candidates if requirement_matches(req, v["version"])]
        if not matching:
            available = [v["version"] for v in candidates]
            raise ResolveFailure(
                "no published version of {} matches {} (available: {})".format(
                    package, req, ", ".join(available) if available else "none"
                ),
                package,
                req,
                path_for_error,
                available,
            )
        # Prefer an already selected version satisfying this requirement (Cargo
        # unifies compatible constraints).
        selected_key = None
        existing = [
            key for key in nodes
            if key[0] == package and requirement_matches(req, key[1])
        ]
        if existing:
            existing.sort(key=lambda key: parse_semver(key[1]), reverse=True)
            selected_key = existing[0]
            node = nodes[selected_key]
            chosen = node["_version_entry"]
        else:
            # Choose the highest matching published version.
            chosen = matching[0]
            selected_key = (package, chosen["version"])
            node = {
                "key": selected_key,
                "name": package,
                "version": chosen["version"],
                "source": chosen["source"],
                "dependencies": chosen["dependencies"],
                "dep_edges": {},
                "features": chosen["features"],
                "_version_entry": chosen,
                "_activated_deps": set(),
            }
            nodes[selected_key] = node
        active_opt = _active_optional_deps(
            chosen,
            dep.get("features", []),
            bool(dep.get("default_features", True)),
        )
        child_deps = sorted(
            chosen["dependencies"],
            key=lambda d: (d["alias"], d["package"], d.get("target") or ""),
        )
        for child_dep in child_deps:
            if child_dep.get("kind", "normal") != "normal":
                continue
            if child_dep.get("optional") and child_dep["alias"] not in active_opt:
                continue
            dep_sig = (
                child_dep["alias"],
                child_dep["package"],
                child_dep["req"],
                child_dep.get("target") or "",
            )
            if dep_sig in node["_activated_deps"]:
                continue
            node["_activated_deps"].add(dep_sig)
            queue.append((selected_key, child_dep, path_for_error))
        edge = {
            "parent": _key_label(parent_key),
            "parent_key": parent_key,
            "child_key": selected_key,
            "alias": dep["alias"],
            "package": package,
            "requirement": req,
            "features": dep.get("features", []),
            "default_features": dep.get("default_features", True),
        }
        edges.append(edge)
        if parent_key is None:
            root_edges.append(edge)
        else:
            parent_node = nodes[parent_key]
            # Remember one selected child per dependency alias in the manifest.
            parent_node["dep_edges"][dep["alias"]] = {"dep": dep, "child_key": selected_key}

    selected: Dict[str, List[str]] = {}
    for name, version in sorted(nodes):
        selected.setdefault(name, []).append(version)
    return {
        "nodes": nodes,
        "edges": edges,
        "root_edges": root_edges,
        "selected": selected,
    }


def _key_label(key: Optional[Tuple[str, str]]) -> str:
    if key is None:
        return "root"
    return "{}@{}".format(key[0], key[1])


def constraint_paths(graph: dict, package: str, max_paths: int = 8) -> List[List[str]]:
    """Shortest root-to-package paths through the resolved graph, deterministic."""
    reverse: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    root_keys = set()
    for edge in graph["edges"]:
        child = edge["child_key"]
        parent = edge["parent_key"]
        if parent is None:
            root_keys.add(child)
        else:
            reverse.setdefault(child, []).append(parent)
    targets = sorted(key for key in graph["nodes"] if key[0] == package)
    paths = []
    for target in targets:
        queue = [(target, [target])]
        while queue:
            current, tail = queue.pop(0)
            parents = sorted(set(reverse.get(current, [])), key=lambda k: (k[0], k[1]))
            if current in root_keys:
                paths.append(list(reversed(tail)))
                continue
            for parent in parents:
                queue.append((parent, [parent] + tail))
    # Normalize to labels and sort unique.
    rendered = sorted({tuple(_key_label(k) for k in path) for path in paths})
    return [list(path) for path in rendered[:max_paths]]


def _toml_string(value: str) -> str:
    return json.dumps(value)


def _strip_toml_comment(line: str) -> Tuple[str, str]:
    in_double = False
    in_single = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#":
                return line[:idx], line[idx:]
    return line, ""


def _parse_section_header(text: str) -> Optional[List[str]]:
    stripped = text.strip()
    if not stripped.startswith("[") or stripped.startswith("[[") or not stripped.endswith("]"):
        return None
    inner = stripped[1:-1].strip()
    if not inner:
        return None
    parts: List[str] = []
    buf: List[str] = []
    in_double = False
    in_single = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            else:
                buf.append(ch)
        elif in_single:
            if ch == "'":
                in_single = False
            else:
                buf.append(ch)
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == ".":
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
    parts.append("".join(buf).strip())
    return parts


def _section_dep_kind(parts: Optional[List[str]]) -> Tuple[Optional[str], Optional[str]]:
    """Return (table_kind, subtable_alias) for normal dependency sections."""
    if not parts:
        return None, None
    if parts == ["dependencies"]:
        return "table", None
    if len(parts) == 2 and parts[0] == "dependencies":
        return "subtable", parts[1]
    if parts == ["workspace", "dependencies"]:
        return "table", None
    if len(parts) == 3 and parts[0] == "workspace" and parts[1] == "dependencies":
        return "subtable", parts[2]
    if len(parts) == 3 and parts[0] == "target" and parts[2] == "dependencies":
        return "table", None
    if len(parts) == 4 and parts[0] == "target" and parts[2] == "dependencies":
        return "subtable", parts[3]
    return None, None


def _lookup_section_table(doc: dict, parts: List[str]):
    cur = doc
    for key in parts:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _replace_inline_version(statement: str, new_req: str) -> Optional[str]:
    """Replace version = "..." inside a TOML inline table statement."""
    pattern = re.compile(r'(\bversion\s*=\s*)(?:"(?:[^"\\]|\\.)*"|\'[^\']*\')')
    replaced, count = pattern.subn(
        lambda m: m.group(1) + _toml_string(new_req),
        statement,
        count=1,
    )
    return replaced if count == 1 else None


def _apply_manifest_overrides_single(
    manifest_path: pathlib.Path,
    overrides: Dict[str, str],
    renames: Dict[str, str],
) -> Tuple[int, List[str]]:
    """Update registry version requirements in one Cargo.toml in place.

    Preserves aliases, features, default-features, optional, target tables,
    comments, and non-managed dependencies. Refuses to rewrite path/git deps.
    Returns (updated_count, errors).
    """
    original_text = manifest_path.read_text(encoding="utf-8")
    try:
        doc = tomllib.loads(original_text)
    except tomllib.TOMLDecodeError as exc:
        return 0, ["cannot parse {}: {}".format(manifest_path.name, exc)]

    lines = original_text.splitlines(keepends=True)
    out_lines: List[str] = []
    errors: List[str] = []
    updated = 0
    current_parts: Optional[List[str]] = None
    section_kind: Optional[str] = None
    subtable_alias: Optional[str] = None
    subtable_target_req: Optional[str] = None
    subtable_replaced = False

    def resolve_canonical(alias: str, spec) -> Optional[str]:
        if isinstance(spec, str):
            pkg = alias
        elif isinstance(spec, dict):
            if spec.get("workspace"):
                return None
            pkg = spec.get("package") or alias
        else:
            return None
        return renames.get(pkg, pkg)

    idx = 0
    while idx < len(lines):
        raw_line = lines[idx]
        code, comment = _strip_toml_comment(raw_line.rstrip("\r\n"))
        newline = "\r\n" if raw_line.endswith("\r\n") else ("\n" if raw_line.endswith("\n") else "")
        header = _parse_section_header(code)
        if header is not None:
            current_parts = header
            section_kind, subtable_alias = _section_dep_kind(header)
            subtable_target_req = None
            subtable_replaced = False
            if section_kind == "subtable" and subtable_alias is not None:
                spec = _lookup_section_table(doc, header)
                canonical = resolve_canonical(subtable_alias, spec)
                if canonical and canonical in overrides:
                    if isinstance(spec, dict) and ("path" in spec or "git" in spec):
                        errors.append(
                            "cannot rewrite non-registry dependency {} (path/git source preserved)".format(
                                canonical
                            )
                        )
                    else:
                        subtable_target_req = overrides[canonical]
            out_lines.append(raw_line)
            idx += 1
            continue

        if section_kind == "subtable" and subtable_target_req is not None and not subtable_replaced:
            match = re.match(r'^(\s*version\s*=\s*)(?:"(?:[^"\\]|\\.)*"|\'[^\']*\')(\s*)$', code)
            if match:
                out_lines.append(
                    match.group(1)
                    + _toml_string(subtable_target_req)
                    + match.group(2)
                    + comment
                    + newline
                )
                subtable_replaced = True
                updated += 1
                idx += 1
                continue

        if section_kind == "table" and current_parts is not None and "=" in code:
            key_match = re.match(r'^\s*(?:"([^"]+)"|\'([^\']+)\'|([A-Za-z0-9_-]+))\s*=(.*)$', code)
            if key_match:
                alias = key_match.group(1) or key_match.group(2) or key_match.group(3)
                table = _lookup_section_table(doc, current_parts)
                spec = table.get(alias) if isinstance(table, dict) else None
                canonical = resolve_canonical(alias, spec)
                if canonical and canonical in overrides:
                    if isinstance(spec, dict) and ("path" in spec or "git" in spec):
                        errors.append(
                            "cannot rewrite non-registry dependency {} (path/git source preserved)".format(
                                canonical
                            )
                        )
                        out_lines.append(raw_line)
                        idx += 1
                        continue
                    new_req = overrides[canonical]
                    if isinstance(spec, str):
                        str_match = re.match(
                            r'^(\s*(?:"[^"]+"|\'[^\']+\'|[A-Za-z0-9_-]+)\s*=\s*)(?:"(?:[^"\\]|\\.)*"|\'[^\']*\')(\s*)$',
                            code,
                        )
                        if str_match:
                            out_lines.append(
                                str_match.group(1)
                                + _toml_string(new_req)
                                + str_match.group(2)
                                + comment
                                + newline
                            )
                            updated += 1
                            idx += 1
                            continue
                    elif isinstance(spec, dict):
                        # Collect full inline table statement (single or multi-line).
                        stmt_lines = [raw_line]
                        depth = code.count("{") - code.count("}")
                        while depth > 0 and idx + 1 < len(lines):
                            idx += 1
                            nxt = lines[idx]
                            nxt_code, _ = _strip_toml_comment(nxt.rstrip("\r\n"))
                            depth += nxt_code.count("{") - nxt_code.count("}")
                            stmt_lines.append(nxt)
                        stmt = "".join(stmt_lines)
                        replaced = _replace_inline_version(stmt, new_req)
                        if replaced is None:
                            errors.append(
                                "cannot locate version field for dependency {} in {}".format(
                                    alias, manifest_path.name
                                )
                            )
                            out_lines.append(stmt)
                        else:
                            out_lines.append(replaced)
                            updated += 1
                        idx += 1
                        continue

        out_lines.append(raw_line)
        idx += 1

    if errors:
        return updated, errors
    if updated > 0:
        new_text = "".join(out_lines)
        try:
            tomllib.loads(new_text)
        except tomllib.TOMLDecodeError as exc:
            return 0, ["edited {} is invalid TOML: {}".format(manifest_path.name, exc)]
        manifest_path.write_text(new_text, encoding="utf-8")
    return updated, []


def apply_manifest_overrides(
    root_manifest: pathlib.Path,
    overrides: Dict[str, str],
    renames: Dict[str, str],
) -> Tuple[int, List[str]]:
    """Apply registry overrides across a package or workspace in a disposable copy."""
    manifests = [root_manifest]
    try:
        root_doc = tomllib.loads(root_manifest.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return 0, ["cannot read {}: {}".format(root_manifest.name, exc)]
    workspace = root_doc.get("workspace")
    if isinstance(workspace, dict) and isinstance(workspace.get("members"), list):
        root_dir = root_manifest.parent
        seen = {root_manifest.resolve()}
        for pattern in workspace["members"]:
            if not isinstance(pattern, str):
                continue
            for match in sorted(root_dir.glob(pattern)):
                candidate = match / "Cargo.toml" if match.is_dir() else match
                if candidate.is_file():
                    resolved = candidate.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        manifests.append(candidate)
    total = 0
    errors: List[str] = []
    for manifest in manifests:
        count, errs = _apply_manifest_overrides_single(manifest, overrides, renames)
        total += count
        errors.extend(errs)
    if not errors and total == 0 and overrides:
        errors.append(
            "no registry dependency entries matched overrides: {}".format(
                ", ".join(sorted(overrides))
            )
        )
    return total, errors


def write_published_probe_manifest(
    probe_roots: Sequence[dict],
    scratch: pathlib.Path,
    consumer_name: str = "audit-probe",
) -> pathlib.Path:
    """Write a minimal root manifest that depends on actual published crates."""
    scratch.mkdir(parents=True, exist_ok=True)
    root_lines = [
        "[package]",
        "name = {}".format(_toml_string(consumer_name)),
        "version = \"0.1.0\"",
        "edition = \"2021\"",
        "",
        "[workspace]",
        "",
        "[dependencies]",
    ]
    for dep in sorted(probe_roots, key=lambda d: (d["alias"], d["package"])):
        entry = [
            "package = {}".format(_toml_string(dep["package"])),
            "version = {}".format(_toml_string(dep["req"])),
        ]
        if dep.get("features"):
            entry.append(
                "features = [{}]".format(
                    ", ".join(_toml_string(f) for f in dep["features"])
                )
            )
        if not dep.get("default_features", True):
            entry.append("default-features = false")
        root_lines.append(
            "{} = {{ {} }}".format(_toml_string(dep["alias"]), ", ".join(entry))
        )
    root_lines.append("")
    (scratch / "Cargo.toml").write_text("\n".join(root_lines), encoding="utf-8")
    (scratch / "src").mkdir(exist_ok=True)
    (scratch / "src" / "lib.rs").write_text("pub fn root() {}\n", encoding="utf-8")
    return scratch / "Cargo.toml"


def run_command(args: Sequence[str], cwd: pathlib.Path, env: dict, timeout: int = 120):
    try:
        proc = subprocess.run(
            list(args),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"returncode": 124, "stdout": "", "stderr": "timeout after {}s".format(timeout)}
    except OSError as exc:
        return {"returncode": 127, "stdout": "", "stderr": str(exc)}
    return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def cargo_env(cargo_home: pathlib.Path) -> dict:
    env = os.environ.copy()
    env["CARGO_HOME"] = str(cargo_home)
    env["CARGO_NET_OFFLINE"] = "true"
    env["CARGO_TERM_COLOR"] = "never"
    return env


def run_checker_offline(
    checker: pathlib.Path,
    manifest: pathlib.Path,
    inventory: pathlib.Path,
    target: str,
    features: Sequence[str],
    default_features: bool,
    cargo_home: pathlib.Path,
    timeout: int = 120,
) -> dict:
    args = [
        sys.executable,
        str(checker),
        "--manifest-path",
        str(manifest),
        "--inventory",
        str(inventory),
        "--target",
        target,
        "--format",
        "json",
    ]
    if features:
        args.extend(["--features", ",".join(features)])
    if not default_features:
        args.append("--no-default-features")
    proc = run_command(args, manifest.parent, cargo_env(cargo_home), timeout=timeout)
    try:
        data = json.loads(proc["stdout"]) if proc["stdout"].strip() else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        data = {
            "schema": 1,
            "status": "error",
            "target": target,
            "features": sorted(features),
            "default_features": bool(default_features),
            "checked": [],
            "duplicates": [],
            "errors": [
                "checker produced non-JSON output (exit {}): {}".format(
                    proc["returncode"], proc["stderr"].strip()[:500]
                )
            ],
        }
    data["_returncode"] = proc["returncode"]
    return data


def validate_published_probe_offline(
    probe_roots: Sequence[dict],
    checker: pathlib.Path,
    inventory: pathlib.Path,
    target: str,
    features: Sequence[str],
    default_features: bool,
    cargo_home: pathlib.Path,
    work: pathlib.Path,
    timeout: int = 120,
) -> dict:
    """Resolve actual published crates in a fresh scratch consumer and run #195 offline."""
    scratch = work / "scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    manifest = write_published_probe_manifest(probe_roots, scratch)
    cargo_home.mkdir(parents=True, exist_ok=True)
    env = cargo_env(cargo_home)
    cargo = shutil.which("cargo")
    if cargo is None:
        return {
            "ok": False,
            "error": "cargo executable not found on PATH",
            "error_kind": "missing_cargo",
        }
    gen = run_command(
        [cargo, "generate-lockfile", "--offline"], scratch, env, timeout=timeout
    )
    if gen["returncode"] != 0:
        return {
            "ok": False,
            "error": "cargo generate-lockfile failed: {}".format(gen["stderr"].strip()[:800]),
            "error_kind": classify_cargo_error(gen["stderr"]),
            "stderr": gen["stderr"],
        }
    lock_path = scratch / "Cargo.lock"
    lock_text = lock_path.read_text(encoding="utf-8") if lock_path.exists() else ""
    lock_versions = read_lock_versions(lock_path) if lock_path.exists() else {}
    selected = {
        name: sorted({entry["version"] for entry in entries}, key=parse_semver)
        for name, entries in sorted(lock_versions.items())
    }
    result = run_checker_offline(
        checker, manifest, inventory, target, features, default_features, cargo_home, timeout
    )
    return {
        "ok": True,
        "checker": result,
        "lock_text": lock_text,
        "selected": selected,
        "scratch_manifest": str(manifest),
        "validation_mode": "published_registry",
    }


def validate_candidate_offline(
    baseline_checkout: pathlib.Path,
    manifest_rel: str,
    lock_rel: Optional[str],
    overrides: Dict[str, str],
    renames: Dict[str, str],
    checker: pathlib.Path,
    inventory: pathlib.Path,
    target: str,
    features: Sequence[str],
    default_features: bool,
    cargo_home: pathlib.Path,
    work: pathlib.Path,
    timeout: int = 120,
    candidate_index: int = 0,
) -> dict:
    """Validate coordinated requirement overrides on a disposable copy of the real consumer."""
    copy_root = work / "candidate-{}".format(candidate_index)
    _copy_checkout_for_scan(baseline_checkout, copy_root)
    copy_manifest = copy_root / manifest_rel
    copy_lock = copy_root / lock_rel if lock_rel else copy_manifest.parent / "Cargo.lock"
    _count, edit_errors = apply_manifest_overrides(copy_manifest, overrides, renames)
    if edit_errors:
        return {
            "ok": False,
            "error": "; ".join(edit_errors),
            "error_kind": "unsupported_override",
        }
    cargo_home.mkdir(parents=True, exist_ok=True)
    env = cargo_env(cargo_home)
    cargo = shutil.which("cargo")
    if cargo is None:
        return {
            "ok": False,
            "error": "cargo executable not found on PATH",
            "error_kind": "missing_cargo",
        }
    # Resolve the edited real consumer manifest against actual cached published
    # crates in CARGO_HOME (updating the disposable lockfile offline while
    # preserving unrelated locked crates and all external/optional/target deps).
    resolve_proc = run_command(
        [
            cargo,
            "metadata",
            "--offline",
            "--format-version",
            "1",
            "--manifest-path",
            str(copy_manifest),
        ],
        copy_manifest.parent,
        env,
        timeout=timeout,
    )
    if resolve_proc["returncode"] != 0:
        return {
            "ok": False,
            "error": "cargo metadata --offline failed: {}".format(
                resolve_proc["stderr"].strip()[:800]
            ),
            "error_kind": classify_cargo_error(resolve_proc["stderr"]),
            "stderr": resolve_proc["stderr"],
        }
    lock_text = copy_lock.read_text(encoding="utf-8") if copy_lock.exists() else ""
    lock_versions = read_lock_versions(copy_lock) if copy_lock.exists() else {}
    selected = {
        name: sorted({entry["version"] for entry in entries}, key=parse_semver)
        for name, entries in sorted(lock_versions.items())
    }
    result = run_checker_offline(
        checker, copy_manifest, inventory, target, features, default_features, cargo_home, timeout
    )
    return {
        "ok": True,
        "checker": result,
        "lock_text": lock_text,
        "selected": selected,
        "lock_versions": lock_versions,
        "validation_mode": "real_consumer_registry",
    }


def classify_cargo_error(text: str) -> str:
    lowered = (text or "").lower()
    if "timed out" in lowered or "timeout" in lowered:
        return "timeout"
    if (
        "failed to download" in lowered
        or "http request" in lowered
        or "network" in lowered
        or "registry index" in lowered
        or "not found in registry" in lowered
        or ("location searched: crates.io" in lowered)
        or ("location searched:" in lowered and "registry" in lowered)
        or ("failed to get" in lowered and "registry" in lowered)
    ):
        return "missing_cache"
    join_markers = (
        "ambiguous metadata join",
        "cannot join cargo tree",
        "cannot map tree edge",
        "is not a normal edge in cargo metadata",
        "did not print workspace root",
        "repeated subtree (*)",
        "unrecognized cargo tree",
    )
    if any(marker in lowered for marker in join_markers):
        return "inconclusive_join"
    if "failed to parse" in lowered or "invalid toml" in lowered or "malformed" in lowered:
        return "malformed_metadata"
    if "unsupported" in lowered and "platform" in lowered:
        return "unsupported_platform"
    return "resolution_failure"


AUDIT_FILE_URL_RE = re.compile(r"file://[^\s\"#]*?/stack-audit-[^/\s]+/")
AUDIT_ABS_TMP_RE = re.compile(r"/[^\s\"')]*?/stack-audit-[^/\s]+/")


def normalize_audit_text(text: str) -> str:
    text = AUDIT_FILE_URL_RE.sub("file://audit/", text)
    text = AUDIT_ABS_TMP_RE.sub("/audit/", text)
    return text


def normalize_audit_obj(value):
    if isinstance(value, str):
        return normalize_audit_text(value)
    if isinstance(value, list):
        return [normalize_audit_obj(item) for item in value]
    if isinstance(value, dict):
        return {key: normalize_audit_obj(item) for key, item in value.items()}
    return value


# ---------------------------------------------------------------------------
# Lock, manifest, and tree digests


def read_lock_versions(lock_path: pathlib.Path) -> Dict[str, List[dict]]:
    try:
        raw = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return {}
    result: Dict[str, List[dict]] = {}
    for pkg in raw.get("package", []):
        if not isinstance(pkg, dict):
            continue
        name = pkg.get("name")
        version = pkg.get("version")
        if isinstance(name, str) and isinstance(version, str):
            result.setdefault(name, []).append(
                {"version": version, "source": pkg.get("source")}
            )
    for entries in result.values():
        entries.sort(key=lambda item: (item["version"], item["source"] or ""))
    return result


def read_manifest_roots(manifest_path: pathlib.Path) -> Tuple[Optional[str], List[dict]]:
    try:
        raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return None, []
    package_name = raw.get("package", {}).get("name") if isinstance(raw.get("package"), dict) else None
    deps = raw.get("dependencies", {})
    roots = []
    if isinstance(deps, dict):
        for alias, spec in sorted(deps.items()):
            if isinstance(spec, str):
                req = spec
                package = alias
                features: List[str] = []
                default_features = True
            elif isinstance(spec, dict):
                if spec.get("workspace"):
                    continue
                req = spec.get("version")
                if not isinstance(req, str):
                    continue
                package = spec.get("package", alias)
                features = sorted(set(spec.get("features", []) or []))
                default_features = bool(spec.get("default-features", True))
            else:
                continue
            roots.append(
                {
                    "alias": alias,
                    "package": package,
                    "req": req,
                    "features": features,
                    "default_features": default_features,
                    "source": CRATES_IO_SOURCE,
                }
            )
    return package_name, roots


def read_workspace_roots(manifest_path: pathlib.Path) -> Tuple[Optional[str], List[dict]]:
    """Collect normal dependency roots from a package or workspace manifest.

    Member globs and ``[workspace.dependencies]`` are resolved; target-specific
    dependency tables are included as roots for policy diagnosis while locked
    graph checks remain strictly per configuration.
    """
    try:
        root_doc = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return None, []
    root_dir = manifest_path.parent
    root_package = (
        root_doc.get("package", {}).get("name")
        if isinstance(root_doc.get("package"), dict)
        else None
    )
    workspace_deps = {}
    workspace = root_doc.get("workspace")
    if isinstance(workspace, dict):
        ws_deps = workspace.get("dependencies")
        if isinstance(ws_deps, dict):
            workspace_deps = ws_deps
    documents = []
    if isinstance(root_doc.get("package"), dict):
        documents.append(root_doc)
    if isinstance(workspace, dict):
        members = workspace.get("members", [])
        if isinstance(members, list):
            manifests = []
            for pattern in members:
                if not isinstance(pattern, str):
                    continue
                for match in sorted(root_dir.glob(pattern)):
                    candidate = match / "Cargo.toml" if match.is_dir() else match
                    if candidate.is_file():
                        manifests.append(candidate)
            seen_paths = {manifest_path.resolve()}
            for member in sorted(set(manifests), key=lambda item: str(item)):
                resolved = member.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                try:
                    doc = tomllib.loads(member.read_text(encoding="utf-8"))
                except (OSError, ValueError, tomllib.TOMLDecodeError):
                    continue
                if isinstance(doc.get("package"), dict):
                    documents.append(doc)
    roots_by_alias: Dict[str, dict] = {}
    for doc in documents:
        tables = []
        deps = doc.get("dependencies")
        if isinstance(deps, dict):
            tables.append(deps)
        targets = doc.get("target")
        if isinstance(targets, dict):
            for target_cfg in sorted(targets):
                target_doc = targets[target_cfg]
                if isinstance(target_doc, dict) and isinstance(
                    target_doc.get("dependencies"), dict
                ):
                    tables.append(target_doc["dependencies"])
        for table in tables:
            for alias, spec in sorted(table.items()):
                package = alias
                req = None
                features: List[str] = []
                default_features = True
                if isinstance(spec, str):
                    req = spec
                elif isinstance(spec, dict):
                    is_ws = bool(spec.get("workspace"))
                    source_spec = spec
                    if is_ws:
                        ws_spec = workspace_deps.get(alias)
                        if isinstance(ws_spec, str):
                            ws_spec = {"version": ws_spec}
                        if not isinstance(ws_spec, dict):
                            continue
                        source_spec = ws_spec
                    req = source_spec.get("version")
                    if not isinstance(req, str):
                        continue
                    package = spec.get("package") or source_spec.get("package") or alias
                    features = sorted(
                        set(source_spec.get("features", []) or [])
                        | set(spec.get("features", []) or [])
                    )
                    default_features = bool(
                        spec.get("default-features", source_spec.get("default-features", True))
                    )
                else:
                    continue
                dep = {
                    "alias": alias,
                    "package": package,
                    "req": req,
                    "features": features,
                    "default_features": default_features,
                    "source": CRATES_IO_SOURCE,
                }
                existing = roots_by_alias.get(alias)
                if existing is None:
                    roots_by_alias[alias] = dep
                elif existing["package"] == dep["package"]:
                    reqs = sorted(set(existing["req"].split(",")) | set(req.split(",")))
                    existing["req"] = ",".join(reqs)
                    existing["features"] = sorted(set(existing["features"]) | set(features))
                else:
                    suffix = 2
                    while "{}_{}".format(alias, suffix) in roots_by_alias:
                        suffix += 1
                    dep["alias"] = "{}_{}".format(alias, suffix)
                    roots_by_alias[dep["alias"]] = dep
    roots = [roots_by_alias[alias] for alias in sorted(roots_by_alias)]
    return root_package, roots


def digest_inputs(consumer_dir: pathlib.Path) -> str:
    h = hashlib.sha256()
    paths = []
    skip_dirs = {".git", "target"}
    input_names = {"Cargo.toml", "Cargo.lock", "rust-toolchain", "rust-toolchain.toml"}
    for root, dirs, files in os.walk(consumer_dir):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        root_path = pathlib.Path(root)
        rel_parts = root_path.relative_to(consumer_dir).parts
        in_cargo_dir = ".cargo" in rel_parts
        for fname in sorted(files):
            if fname in input_names or (in_cargo_dir and fname in ("config", "config.toml")):
                paths.append(root_path / fname)
    for p in sorted(set(paths), key=lambda item: str(item.relative_to(consumer_dir))):
        rel = str(p.relative_to(consumer_dir))
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


def git_pins_from_lock(lock_path: pathlib.Path) -> List[dict]:
    try:
        raw = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return []
    pins = []
    for pkg in raw.get("package", []):
        source = pkg.get("source")
        if isinstance(source, str) and source.startswith("git+"):
            pins.append(
                {"name": pkg.get("name"), "version": pkg.get("version"), "source": source}
            )
    return sorted(pins, key=lambda item: (str(item["name"]), str(item["version"]), item["source"]))


# ---------------------------------------------------------------------------
# Decisions and policy matching


def make_decision(
    run: dict,
    consumer: dict,
    configuration: dict,
    baseline_kind: str,
    baseline_value: str,
    status: str,
    reason_code: str,
    managed_name: Optional[str] = None,
    canonical_ids: Optional[List[str]] = None,
    constraint_paths: Optional[List] = None,
    evidence: Optional[dict] = None,
    waiver_id: Optional[str] = None,
    policy_id: Optional[str] = None,
    proposed_version_set: Optional[dict] = None,
    verification_level: str = "resolution",
    next_action: str = "",
) -> dict:
    return {
        "run_url": run.get("url"),
        "run_time": run.get("time"),
        "consumer": consumer["id"],
        "consumer_sha": consumer["sha"],
        "root": consumer["root"],
        "configuration": configuration["id"],
        "target": configuration["target"],
        "baseline": {"kind": baseline_kind, "value": baseline_value},
        "status": status,
        "reason_code": reason_code,
        "managed_name": managed_name,
        "canonical_ids": sorted(canonical_ids or []),
        "constraint_paths": constraint_paths or [],
        "evidence": evidence or {},
        "waiver": waiver_id,
        "policy_id": policy_id,
        "proposed_version_set": proposed_version_set or {},
        "verification_level": verification_level,
        "next_action": next_action,
    }


def duplicate_source_only(duplicate: dict) -> bool:
    instances = duplicate.get("instances", [])
    by_version = {}
    for inst in instances:
        by_version.setdefault(inst.get("version"), set()).add(inst.get("id"))
    return any(len(ids) > 1 for ids in by_version.values())


def match_exception(
    exceptions: Sequence[dict],
    consumer: dict,
    configuration: dict,
    managed_name: str,
    ids: Sequence[str],
    now: datetime,
):
    """Return (state, exception) where state is exact/expired/broadened/none."""
    candidates = [
        exc
        for exc in exceptions
        if exc["consumer"] == consumer["id"]
        and exc["root"] == consumer["root"]
        and exc["configuration"] == configuration["id"]
        and exc["managed_name"] == managed_name
    ]
    if not candidates:
        return "none", None
    exact_valid = []
    exact_expired = []
    broadened = []
    for exc in candidates:
        if set(exc["ids"]) == set(ids):
            expiry = parse_utc(exc["expiry"], "exception {} expiry".format(exc["id"]))
            if expiry > now:
                exact_valid.append(exc)
            else:
                exact_expired.append(exc)
        else:
            broadened.append(exc)
    if exact_valid:
        return "exact", sorted(exact_valid, key=lambda item: item["id"])[0]
    if exact_expired:
        return "expired", sorted(exact_expired, key=lambda item: item["id"])[0]
    if broadened:
        return "broadened", sorted(broadened, key=lambda item: item["id"])[0]
    return "none", None


def _requirement_applies(row: dict, consumer: dict, config: dict) -> bool:
    return (consumer["id"] in row["consumers"] or "*" in row["consumers"]) and (
        config["id"] in row["configurations"] or "*" in row["configurations"]
    )


def _target_versions_for_policy(row: dict) -> Dict[str, dict]:
    """Return package -> {"min": version, "line": prefix or None} targets."""
    if row["kind"] == "migration":
        target = row["migration_target"]
        if isinstance(target, str):
            target = {row["package"]: target}
        return {pkg: {"min": ver, "line": None} for pkg, ver in sorted(target.items())}
    return {
        row["package"]: {
            "min": row["minimum_fixed_version"],
            "line": row["release_line"],
        }
    }


def version_satisfies_policy(version: str, target: dict) -> bool:
    if compare_versions(version, target["min"]) < 0:
        return False
    line = target.get("line")
    if line:
        prefix = line.rstrip(".")
        parts = prefix.split(".")
        v = parse_semver(version)
        if len(parts) >= 2:
            if str(v[0]) != parts[0] or str(v[1]) != parts[1]:
                return False
        elif len(parts) == 1 and str(v[0]) != parts[0]:
            return False
    return True


def _lock_version_map(lock_versions: Dict[str, List[dict]], managed: Sequence[str]):
    result = {}
    for name in managed:
        entries = lock_versions.get(name, [])
        if entries:
            result[name] = sorted({entry["version"] for entry in entries}, key=parse_semver)
    return result


# ---------------------------------------------------------------------------
# Bounded fix search


def _roots_with_overrides(roots: Sequence[dict], overrides: Dict[str, str]) -> List[dict]:
    result = []
    for dep in roots:
        new_dep = copy.deepcopy(dep)
        if dep["package"] in overrides:
            new_dep["req"] = overrides[dep["package"]]
        result.append(new_dep)
    return result


def _candidate_versions(registry: dict, package: str, target_pkg: str,
                        target: dict, allow_prerelease: bool) -> List[str]:
    versions = []
    for ver in registry["crates"].get(package, {}).get("versions", []):
        if ver["yanked"]:
            continue
        if is_prerelease(ver["version"]) and not allow_prerelease:
            continue
        versions.append(ver["version"])
    versions.sort(key=parse_semver)
    if package == target_pkg:
        versions = [v for v in versions if version_satisfies_policy(v, target)]
    return versions


def _finding_for_missing_parent(
    registry: dict,
    graph: dict,
    target_pkg: str,
    target: dict,
    blockers: Sequence[Tuple[Tuple[str, str], dict]],
    allow_prerelease: bool,
) -> dict:
    details = []
    for node_key, dep in sorted(blockers, key=lambda item: (item[0][0], item[0][1])):
        node = graph["nodes"][node_key]
        published = [v["version"] for v in registry["crates"].get(node_key[0], {}).get("versions", [])
                     if not v["yanked"] and (allow_prerelease or not is_prerelease(v["version"]))]
        published.sort(key=parse_semver)
        details.append(
            {
                "edge": "{} -> {}".format(_key_label(node_key), dep["package"]),
                "parent": "{}@{}".format(node_key[0], node_key[1]),
                "package": dep["package"],
                "requirement": dep["req"],
                "published_parent_versions": published,
                "next_prerequisite": (
                    "publish {} with a requirement for {} {}".format(
                        node_key[0], target_pkg, target["min"]
                    )
                ),
            }
        )
    first = details[0]
    return {
        "blocked_by": details,
        "blocking_edge": first["edge"],
        "published_version": first["parent"],
        "next_prerequisite": first["next_prerequisite"],
        "constraints": constraint_paths(graph, target_pkg),
        "search": {"attempts": 0, "cap": None, "exhausted": False},
    }


def _copy_checkout_for_scan(checkout: pathlib.Path, dest: pathlib.Path) -> None:
    """Copy a checkout to a disposable directory, excluding .git, target, and ignored files."""
    if dest.exists():
        shutil.rmtree(dest)
    if (checkout / ".git").exists():
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        listed = run_command(
            ["git", "-C", str(checkout), "ls-files", "-z"],
            checkout,
            env,
            timeout=60,
        )
        if listed["returncode"] == 0:
            dest.mkdir(parents=True, exist_ok=True)
            for rel in listed["stdout"].split("\0"):
                if not rel:
                    continue
                src = checkout / rel
                dst = dest / rel
                if not src.exists() and not src.is_symlink():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.is_symlink():
                    os.symlink(os.readlink(src), dst)
                elif src.is_file():
                    shutil.copy2(src, dst)
            return
    shutil.copytree(
        checkout,
        dest,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", "target"),
    )


def _run_targeted_lock_update(
    checkout: pathlib.Path,
    manifest_rel: str,
    lock_rel: Optional[str],
    baseline_lock_text: str,
    work: pathlib.Path,
    cargo_home: Optional[pathlib.Path],
    timeout: int,
    checker: Optional[pathlib.Path],
    inventory: Optional[pathlib.Path],
    target_triple: str,
    features: Sequence[str],
    default_features: bool,
    target_pkg: Optional[str] = None,
    target: Optional[dict] = None,
    baseline_lock_versions: Optional[Dict[str, List[dict]]] = None,
) -> dict:
    """Run an offline targeted Cargo update on a disposable copy of the lock."""
    copy_root = work / "targeted-lock"
    _copy_checkout_for_scan(checkout, copy_root)
    copy_manifest = copy_root / manifest_rel
    copy_lock = (
        copy_root / lock_rel
        if lock_rel
        else copy_manifest.parent / "Cargo.lock"
    )
    home = cargo_home or (work / "cargo-home")
    home.mkdir(parents=True, exist_ok=True)
    cargo = shutil.which("cargo")
    result = {
        "method": "cargo-update-offline",
        "disposable_copy": True,
        "resolved": False,
        "validated": False,
        "satisfies_target": False,
        "clean": False,
        "selected": {},
        "lock_diff": "",
        "checker": None,
    }
    if cargo is None:
        result["error"] = "cargo executable not found on PATH"
        return result
    if not copy_lock.exists():
        result["error"] = "original Cargo.lock not found in consumer checkout"
        return result

    pkg_args: List[str] = []
    if target_pkg:
        existing_versions = sorted(
            {
                entry["version"]
                for entry in (baseline_lock_versions or {}).get(target_pkg, [])
            },
            key=parse_semver,
        )
        if len(existing_versions) > 1:
            non_satisfying = [
                ver
                for ver in existing_versions
                if not target or not version_satisfies_policy(ver, target)
            ]
            for ver in non_satisfying or existing_versions:
                pkg_args.extend(["-p", "{}@{}".format(target_pkg, ver)])
        else:
            pkg_args.extend(["-p", target_pkg])

    cmd = [cargo, "update", "--offline", "--manifest-path", str(copy_manifest)] + pkg_args
    proc = run_command(
        cmd,
        copy_manifest.parent,
        cargo_env(home),
        timeout=timeout,
    )
    result["command"] = " ".join(["cargo", "update", "--offline"] + pkg_args)
    result["returncode"] = proc["returncode"]
    if proc["returncode"] != 0:
        result["error"] = proc["stderr"].strip()[:800]
        return result
    result["resolved"] = True
    lock_text = copy_lock.read_text(encoding="utf-8") if copy_lock.exists() else ""
    result["lock_diff"] = "".join(
        difflib.unified_diff(
            baseline_lock_text.splitlines(keepends=True),
            lock_text.splitlines(keepends=True),
            fromfile="baseline/Cargo.lock",
            tofile="targeted-update/Cargo.lock",
        )
    )
    lock_versions = read_lock_versions(copy_lock) if copy_lock.exists() else {}
    result["selected"] = {
        name: sorted({entry["version"] for entry in entries}, key=parse_semver)
        for name, entries in sorted(lock_versions.items())
    }
    if checker and inventory:
        checker_result = normalize_audit_obj(
            run_checker_offline(
                checker,
                copy_manifest,
                inventory,
                target_triple,
                features,
                default_features,
                home,
                timeout,
            )
        )
        result["checker"] = checker_result
        result["checker_status"] = checker_result.get("status")
        result["validated"] = checker_result.get("status") in ("clean", "duplicate")
    return result


def search_fix(
    registry: dict,
    roots: Sequence[dict],
    target_pkg: str,
    target: dict,
    baseline_lock_versions: Dict[str, List[dict]],
    managed_names: Sequence[str],
    allow_prerelease: bool,
    max_resolutions: int = 20,
    checker: Optional[pathlib.Path] = None,
    inventory: Optional[pathlib.Path] = None,
    target_triple: str = "",
    features: Sequence[str] = (),
    default_features: bool = True,
    work: Optional[pathlib.Path] = None,
    baseline_lock_text: str = "",
    baseline_checkout: Optional[pathlib.Path] = None,
    baseline_manifest: str = "Cargo.toml",
    baseline_lock: Optional[str] = None,
    cargo_home: Optional[pathlib.Path] = None,
    timeout: int = 120,
) -> dict:
    """Try offline targeted lock update first, then bounded coordinated manifest edits."""
    allow_prerelease = bool(allow_prerelease)
    attempts = 0
    managed = set(managed_names)

    # 1. Run an offline targeted `cargo update -p <target>` on a disposable copy
    #    of the original checkout/lock and validate it before trying any
    #    manifest edits or scratch registry resolutions. Every resolution
    #    attempt is charged to the same max_resolutions budget.
    targeted_lock_update = None
    if baseline_checkout is not None and work is not None:
        if attempts >= max_resolutions:
            return {
                "outcome": "bounded_exhausted",
                "attempts": attempts,
                "cap": max_resolutions,
                "exhausted": True,
                "evaluated_combinations": 0,
                "blocking_root_dependencies": [],
                "remaining_combinations": 1,
                "targeted_lock_update": targeted_lock_update,
            }
        attempts += 1
        targeted = _run_targeted_lock_update(
            baseline_checkout,
            baseline_manifest,
            baseline_lock,
            baseline_lock_text,
            work,
            cargo_home,
            timeout,
            checker,
            inventory,
            target_triple,
            features,
            default_features,
            target_pkg=target_pkg,
            target=target,
            baseline_lock_versions=baseline_lock_versions,
        )
        targeted_lock_text = targeted.get("lock_diff", "")
        lock_selected = targeted.get("selected", {})
        target_versions = lock_selected.get(target_pkg, [])
        targeted["satisfies_target"] = bool(target_versions) and all(
            version_satisfies_policy(v, target) for v in target_versions
        )
        targeted["clean"] = all(
            len(set(lock_selected.get(name, []))) <= 1 for name in managed
        )
        targeted_lock_update = targeted
        if (
            targeted.get("resolved")
            and targeted.get("satisfies_target")
            and targeted.get("clean")
            and targeted.get("checker_status") == "clean"
        ):
            proposed = {
                name: sorted(set(lock_selected.get(name, [])), key=parse_semver)
                for name in managed
                if lock_selected.get(name)
            }
            changed_lock = []
            for name, versions in sorted(lock_selected.items()):
                old = sorted(
                    {entry["version"] for entry in baseline_lock_versions.get(name, [])}
                )
                if sorted(set(versions)) != old:
                    changed_lock.append(name)
            result = {
                "outcome": "proposed",
                "proposed_version_set": proposed,
                "selected": lock_selected,
                "edits": {},
                "changed_lock_packages": changed_lock,
                "constraint_paths": [],
                "attempts": attempts,
                "cap": max_resolutions,
                "exhausted": False,
                "evaluated_combinations": 0,
                "score": [0, len(changed_lock)],
                "verification_level": "resolver+checker",
                "lock_diff": targeted_lock_text,
                "checker": targeted.get("checker"),
                "targeted_lock_update": targeted_lock_update,
            }
            return result

    # 2. Resolve current roots in the frozen registry snapshot to locate
    #    blocking constraints for coordinated manifest-edit search.
    if attempts >= max_resolutions:
        return {
            "outcome": "bounded_exhausted",
            "attempts": attempts,
            "cap": max_resolutions,
            "exhausted": True,
            "evaluated_combinations": 0,
            "blocking_root_dependencies": [],
            "remaining_combinations": 1,
            "targeted_lock_update": targeted_lock_update,
        }
    attempts += 1
    try:
        current_graph = resolve_registry(
            registry, roots, allow_prerelease, ignore_external=True
        )
    except ResolveFailure as exc:
        return {
            "outcome": "resolution_failure",
            "failure": {
                "message": exc.message,
                "package": exc.package,
                "requirement": exc.req,
                "path": exc.path,
                "available": exc.available,
            },
            "attempts": attempts,
            "exhausted": False,
            "cap": max_resolutions,
            "targeted_lock_update": targeted_lock_update,
        }

    def graph_satisfies(graph: dict) -> bool:
        versions = graph["selected"].get(target_pkg, [])
        return bool(versions) and all(version_satisfies_policy(v, target) for v in versions)

    def graph_clean(graph: dict) -> bool:
        for name in managed:
            if len(set(graph["selected"].get(name, []))) > 1:
                return False
        return True

    if targeted_lock_update is None:
        targeted_lock_update = {
            "method": "registry-resolution",
            "resolved": True,
            "validated": False,
            "satisfies_target": graph_satisfies(current_graph),
            "clean": graph_clean(current_graph),
            "selected": {
                name: sorted(set(versions), key=parse_semver)
                for name, versions in sorted(current_graph["selected"].items())
                if name in managed
            },
        }

    # Find blocking nodes/edges: selected target below policy and its parents.
    blockers: List[Tuple[Tuple[str, str], dict]] = []
    if not graph_satisfies(current_graph):
        for node_key, node in sorted(current_graph["nodes"].items()):
            if node_key[0] != target_pkg:
                continue
            if version_satisfies_policy(node_key[1], target):
                continue
            for edge in current_graph["edges"]:
                if edge["child_key"] == node_key and edge["parent_key"] is not None:
                    parent_node = current_graph["nodes"][edge["parent_key"]]
                    dep = parent_node["dep_edges"][edge["alias"]]["dep"]
                    blockers.append((edge["parent_key"], dep))
        uniq = {}
        for item in blockers:
            uniq[(item[0], item[1]["alias"], item[1]["package"], item[1]["req"])] = item
        blockers = sorted(
            uniq.values(), key=lambda item: (item[0][0], item[0][1], item[1]["alias"])
        )

    # Determine root dependencies whose subtree contains a blocker.
    def root_dep_for_node(node_key: Tuple[str, str]) -> Optional[str]:
        # BFS backwards to a root edge; return root edge alias.
        parents: Dict[Tuple[str, str], List[Tuple[Tuple[str, str], str]]] = {}
        for edge in current_graph["edges"]:
            if edge["parent_key"] is not None:
                parents.setdefault(edge["child_key"], []).append(
                    (edge["parent_key"], edge["alias"])
                )
        queue = [(node_key, None)]
        seen = set()
        while queue:
            current, first_alias = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            for edge in current_graph["root_edges"]:
                if edge["child_key"] == current:
                    return edge["alias"] if first_alias is None else first_alias
            for parent, alias in parents.get(current, []):
                queue.append((parent, first_alias if first_alias is not None else alias))
        return None

    blocking_root_aliases = []
    for node_key, _dep in blockers:
        alias = root_dep_for_node(node_key)
        if alias and alias not in blocking_root_aliases:
            blocking_root_aliases.append(alias)
    blocking_root_aliases.sort()

    root_by_alias = {dep["alias"]: dep for dep in roots}
    # Candidate version lists for blocking root dependencies.  A direct root
    # requirement on the target below policy must be edited even when no
    # non-root parent blocks it.
    must_edit_aliases = list(blocking_root_aliases)
    if not graph_satisfies(current_graph):
        for alias in sorted(root_by_alias):
            dep = root_by_alias[alias]
            if dep["package"] == target_pkg and alias not in must_edit_aliases:
                must_edit_aliases.append(alias)

    raw_candidate_lists: List[Tuple[str, List[Tuple[str, dict]]]] = []
    for alias in sorted(set(must_edit_aliases)):
        dep = root_by_alias[alias]
        versions = [
            (version, dep)
            for version in _candidate_versions(
                registry, dep["package"], target_pkg, target, allow_prerelease
            )
        ]
        raw_candidate_lists.append((alias, versions))
    raw_total = 1
    for _alias, versions in raw_candidate_lists:
        raw_total *= max(1, len(versions))

    def bounded_precheck_result(evaluated_combinations: int) -> dict:
        return {
            "outcome": "bounded_exhausted",
            "attempts": attempts,
            "cap": max_resolutions,
            "exhausted": True,
            "evaluated_combinations": evaluated_combinations,
            "blocking_root_dependencies": blocking_root_aliases,
            "remaining_combinations": max(1, raw_total - evaluated_combinations),
            "targeted_lock_update": targeted_lock_update,
        }

    candidate_lists: List[List[Tuple[str, dict]]] = []
    for alias, versions in raw_candidate_lists:
        dep = root_by_alias[alias]
        options = []
        for version, _ in versions:
            if attempts >= max_resolutions:
                return bounded_precheck_result(0)
            attempts += 1
            # Check whether this single root dependency version can reach a
            # policy-satisfying target without violating requirements.
            solo_roots = [dict(dep, req="={}".format(version))]
            try:
                solo_graph = resolve_registry(
                    registry, solo_roots, allow_prerelease, ignore_external=True
                )
            except ResolveFailure:
                continue
            if dep["package"] == target_pkg:
                if not version_satisfies_policy(version, target):
                    continue
            else:
                if not graph_satisfies(solo_graph):
                    continue
            options.append((version, dep))
        if not options:
            # Is this root dep itself on a blocking path? Report the precise
            # published edge that prevents the policy target.
            relevant = [item for item in blockers if root_dep_for_node(item[0]) == alias]
            if relevant:
                info = _finding_for_missing_parent(
                    registry, current_graph, target_pkg, target, relevant[:1],
                    allow_prerelease,
                )
                info["search"] = {
                    "attempts": attempts,
                    "cap": max_resolutions,
                    "exhausted": False,
                }
                info["outcome"] = "missing_parent"
                info["blocking_root_dependency"] = alias
                info["targeted_lock_update"] = targeted_lock_update
                return info
            continue
        # Options are sorted ascending (minimal fixed version first).
        candidate_lists.append(options)

    # Enumerate combinations lazily (itertools.product over ascending option
    # lists is already in minimal-version-first order); every resolution is
    # charged to the same 20-attempt budget.
    total_combinations = 1
    for options in candidate_lists:
        total_combinations *= len(options)

    evaluated = 0
    candidates = []
    for indices in itertools.product(*[range(len(options)) for options in candidate_lists]):
        if attempts >= max_resolutions:
            return {
                "outcome": "bounded_exhausted",
                "attempts": attempts,
                "cap": max_resolutions,
                "exhausted": True,
                "evaluated_combinations": evaluated,
                "blocking_root_dependencies": blocking_root_aliases,
                "remaining_combinations": max(1, total_combinations - evaluated),
                "targeted_lock_update": targeted_lock_update,
            }
        overrides = {}
        for options, pos in zip(candidate_lists, indices):
            version, dep = options[pos]
            overrides[dep["package"]] = "={}".format(version)
        overrides_roots = _roots_with_overrides(roots, overrides)
        attempts += 1
        evaluated += 1
        try:
            graph = resolve_registry(
                registry, overrides_roots, allow_prerelease, ignore_external=True
            )
        except ResolveFailure:
            # A coordinated set can still run into another missing edge.
            continue
        if not graph_satisfies(graph) or not graph_clean(graph):
            continue
        proposed = {
            name: sorted(set(versions), key=parse_semver)
            for name, versions in sorted(graph["selected"].items())
            if name in managed
        }
        changed_lock = []
        for name, versions in sorted(graph["selected"].items()):
            old = sorted({entry["version"] for entry in baseline_lock_versions.get(name, [])})
            if sorted(set(versions)) != old:
                changed_lock.append(name)
        # Fewer direct edits, fewer changed lock entries, lexical order.
        score = (
            len(overrides),
            len(changed_lock),
            tuple(sorted(proposed)),
        )
        candidates.append(
            {
                "score": score,
                "overrides": overrides,
                "roots": overrides_roots,
                "graph": graph,
                "proposed": proposed,
                "changed_lock": changed_lock,
            }
        )

    candidates.sort(key=lambda item: item["score"])
    fail_closed_kinds = (
        "missing_cache",
        "timeout",
        "malformed_metadata",
        "unsupported_platform",
        "inconclusive_join",
        "missing_cargo",
    )
    last_validation_error = None
    for idx, candidate in enumerate(candidates):
        overrides = candidate["overrides"]
        graph = candidate["graph"]
        verification_level = "resolution"
        lock_diff = ""
        checker_result = None
        selected_versions = graph["selected"]
        proposed_set = candidate["proposed"]
        changed_lock = candidate["changed_lock"]
        if checker and inventory and work:
            if baseline_checkout is None:
                last_validation_error = {
                    "error_kind": "missing_cache",
                    "error": "cannot validate candidate without consumer checkout and offline Cargo cache",
                }
                break
            if attempts >= max_resolutions:
                return {
                    "outcome": "bounded_exhausted",
                    "attempts": attempts,
                    "cap": max_resolutions,
                    "exhausted": True,
                    "evaluated_combinations": evaluated,
                    "blocking_root_dependencies": blocking_root_aliases,
                    "remaining_combinations": max(1, len(candidates) - idx),
                    "targeted_lock_update": targeted_lock_update,
                }
            attempts += 1
            home = cargo_home or (work / "cargo-home")
            validated = validate_candidate_offline(
                baseline_checkout,
                baseline_manifest,
                baseline_lock,
                overrides,
                registry.get("renames", {}),
                checker,
                inventory,
                target_triple,
                features,
                default_features,
                home,
                work,
                timeout=timeout,
                candidate_index=idx,
            )
            if not validated.get("ok"):
                err_kind = validated.get("error_kind", "resolution_failure")
                if err_kind in fail_closed_kinds:
                    last_validation_error = validated
                continue
            checker_result = validated["checker"]
            if checker_result.get("status") != "clean":
                if checker_result.get("status") == "error":
                    chk_kind = classify_cargo_error(
                        " ".join(checker_result.get("errors", []))
                    )
                    if chk_kind in fail_closed_kinds:
                        last_validation_error = {
                            "error_kind": chk_kind,
                            "error": "; ".join(checker_result.get("errors", [])),
                        }
                continue
            actual_selected = validated.get("selected", {})
            actual_target_versions = actual_selected.get(target_pkg, [])
            if not actual_target_versions or not all(
                version_satisfies_policy(v, target) for v in actual_target_versions
            ):
                continue
            selected_versions = actual_selected
            actual_lock_versions = validated.get("lock_versions") or {}
            proposed_set = {
                name: sorted(set(versions), key=parse_semver)
                for name, versions in sorted(actual_selected.items())
                if name in managed
                and (
                    not actual_lock_versions.get(name)
                    or any(
                        entry.get("source") is not None
                        for entry in actual_lock_versions.get(name, [])
                    )
                )
            }
            changed_lock = []
            for name, versions in sorted(actual_selected.items()):
                old = sorted(
                    {entry["version"] for entry in baseline_lock_versions.get(name, [])}
                )
                if sorted(set(versions)) != old:
                    changed_lock.append(name)
            verification_level = "resolver+checker"
            lock_diff = "".join(
                difflib.unified_diff(
                    baseline_lock_text.splitlines(keepends=True),
                    validated["lock_text"].splitlines(keepends=True),
                    fromfile="baseline/Cargo.lock",
                    tofile="proposed/Cargo.lock",
                )
            )
        result = {
            "outcome": "proposed",
            "proposed_version_set": proposed_set,
            "selected": selected_versions,
            "edits": overrides,
            "changed_lock_packages": changed_lock,
            "constraint_paths": constraint_paths(graph, target_pkg),
            "attempts": attempts,
            "cap": max_resolutions,
            "exhausted": False,
            "evaluated_combinations": evaluated,
            "score": [len(overrides), len(changed_lock)],
            "verification_level": verification_level,
            "lock_diff": lock_diff,
            "targeted_lock_update": targeted_lock_update,
        }
        if checker_result is not None:
            result["checker"] = checker_result
        return result
    if candidates:
        if last_validation_error is not None:
            return {
                "outcome": last_validation_error.get("error_kind", "missing_cache"),
                "error": last_validation_error.get("error", ""),
                "attempts": attempts,
                "cap": max_resolutions,
                "exhausted": False,
                "evaluated_combinations": evaluated,
                "targeted_lock_update": targeted_lock_update,
            }
        # A resolver success exists but offline checker verification failed;
        # never assert it as a tested remedy.
        return {
            "outcome": "no_candidate",
            "attempts": attempts,
            "cap": max_resolutions,
            "exhausted": False,
            "evaluated_combinations": evaluated,
            "targeted_lock_update": targeted_lock_update,
        }
    # No candidate worked; report the blocking edge if we found one.
    if blockers:
        info = _finding_for_missing_parent(
            registry, current_graph, target_pkg, target, blockers, allow_prerelease
        )
        info["outcome"] = "missing_parent"
        info["search"] = {
            "attempts": attempts,
            "cap": max_resolutions,
            "exhausted": False,
        }
        info["targeted_lock_update"] = targeted_lock_update
        return info
    return {
        "outcome": "no_candidate",
        "attempts": attempts,
        "cap": max_resolutions,
        "exhausted": False,
        "evaluated_combinations": evaluated,
        "targeted_lock_update": targeted_lock_update,
    }


# ---------------------------------------------------------------------------
# Locked graph scan with #197 result reuse


CARGO_INPUT_NAMES = {
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain",
    "rust-toolchain.toml",
}


def _find_ignored_cargo_inputs(checkout: pathlib.Path, rel_path: str) -> List[str]:
    """Return ignored Cargo input paths found at or under rel_path."""
    rel = rel_path.rstrip("/")
    if not rel or rel == "target":
        return []
    parts = pathlib.PurePosixPath(rel).parts
    if ".cargo" in parts or parts[-1] in CARGO_INPUT_NAMES:
        return [rel]
    full = checkout / rel
    if not full.is_dir():
        return []
    found: List[str] = []
    for root, dirs, files in os.walk(full):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "target"))
        root_rel = pathlib.Path(root).relative_to(checkout)
        if ".cargo" in root_rel.parts:
            found.append(root_rel.as_posix())
            continue
        for fname in sorted(files):
            if fname in CARGO_INPUT_NAMES:
                found.append((root_rel / fname).as_posix())
    return found


def verify_checkout_commit(checkout: pathlib.Path, expected_sha: str) -> dict:
    """Verify the checkout HEAD matches the configured pinned commit and is clean."""
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    head = run_command(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], checkout, env, timeout=30
    )
    if head["returncode"] != 0:
        return {
            "ok": False,
            "errors": [
                "checkout is not a verifiable git checkout: {}".format(
                    head["stderr"].strip()[:400]
                )
            ],
        }
    actual_sha = head["stdout"].strip()
    status = run_command(
        [
            "git",
            "-C",
            str(checkout),
            "status",
            "--porcelain",
            "-z",
            "--untracked-files=normal",
            "--ignored=matching",
        ],
        checkout,
        env,
        timeout=30,
    )
    if status["returncode"] != 0:
        return {
            "ok": False,
            "actual_sha": actual_sha,
            "errors": [
                "cannot inspect checkout status: {}".format(status["stderr"].strip()[:400])
            ],
        }
    dirty = []
    ignored_cargo: List[str] = []
    entries = status["stdout"].split("\0")
    idx = 0
    while idx < len(entries):
        entry = entries[idx]
        idx += 1
        if len(entry) < 4:
            continue
        code = entry[:2]
        path = entry[3:]
        if code[0] in ("R", "C"):
            idx += 1
        if code == "!!":
            ignored_cargo.extend(_find_ignored_cargo_inputs(checkout, path))
        elif code == "??" and path.rstrip("/") == "target":
            continue
        else:
            dirty.append("{} {}".format(code, path))
    errors = []
    if actual_sha != expected_sha:
        errors.append(
            "checkout HEAD {} does not match configured consumer sha {}".format(
                actual_sha, expected_sha
            )
        )
    if dirty:
        errors.append(
            "checkout working tree is dirty: {}".format("; ".join(dirty[:5]))
        )
    if ignored_cargo:
        uniq = sorted(set(ignored_cargo))
        errors.append(
            "checkout contains ignored Cargo inputs: {}".format("; ".join(uniq[:5]))
        )
    return {"ok": not errors, "actual_sha": actual_sha, "errors": errors}


def run_locked_scan(
    consumer: dict,
    configuration: dict,
    config_dir: pathlib.Path,
    checker: pathlib.Path,
    inventory: pathlib.Path,
    frozen: dict,
    work_root: pathlib.Path,
    timeout: int,
    prior_results: Sequence[dict],
    cargo_home: Optional[pathlib.Path] = None,
) -> dict:
    """Scan one consumer/config in disposable copies; never edits originals."""
    checkout = (config_dir / consumer["checkout"]).resolve()
    if not checkout.exists():
        return {
            "status": "missing",
            "reason_code": "partial_scan",
            "errors": ["consumer checkout not found: {}".format(checkout)],
        }
    verification = verify_checkout_commit(checkout, consumer["sha"])
    if not verification["ok"]:
        return {
            "status": "missing",
            "reason_code": "partial_scan",
            "errors": verification["errors"],
            "checkout_verified": False,
        }
    manifest_rel = consumer["manifest"]
    manifest_path = checkout / manifest_rel
    lock_rel = consumer.get("lock")
    if lock_rel is None:
        lock_path = manifest_path.parent / "Cargo.lock"
        lock_rel = str(lock_path.relative_to(checkout)) if lock_path.exists() else None
    else:
        lock_path = checkout / lock_rel
    lock_digest = sha256_file(lock_path) if lock_path.exists() else None
    manifest_digest = sha256_file(manifest_path) if manifest_path.exists() else None
    config_payload = {
        "target": configuration["target"],
        "features": sorted(set(configuration.get("features", []))),
        "default_features": bool(configuration.get("default_features", True)),
    }

    # Reuse a fresh #197 result only when every required identity matches.
    reuse_key = {
        "consumer": consumer["id"],
        "consumer_sha": consumer["sha"],
        "root": consumer["root"],
        "configuration": config_payload,
        "inventory_digest": frozen["inventory_digest"],
        "lock_digest": lock_digest,
        "checker_digest": frozen["checker_digest"],
    }
    for prior in prior_results:
        keys = prior.get("key", {})
        if (
            keys.get("consumer") == reuse_key["consumer"]
            and keys.get("consumer_sha") == reuse_key["consumer_sha"]
            and keys.get("root") == reuse_key["root"]
            and keys.get("configuration") == reuse_key["configuration"]
            and keys.get("inventory_digest") == reuse_key["inventory_digest"]
            and keys.get("lock_digest") == reuse_key["lock_digest"]
            and keys.get("checker_digest") == reuse_key["checker_digest"]
            and isinstance(prior.get("result"), dict)
        ):
            result = copy.deepcopy(prior["result"])
            result["reused_from"] = "issue-197"
            result["reuse_key"] = reuse_key
            result["inputs_unchanged"] = True
            result["checkout_verified"] = True
            result["checkout_sha"] = verification["actual_sha"]
            result["lock_digest"] = lock_digest
            result["manifest_digest"] = manifest_digest
            result["lock_versions"] = (
                read_lock_versions(lock_path) if lock_path.exists() else {}
            )
            result["git_pins"] = (
                git_pins_from_lock(lock_path) if lock_path.exists() else []
            )
            return result

    before = digest_inputs(checkout)
    def run_once(suffix: str) -> dict:
        copy_root = work_root / "{}-{}-{}".format(
            consumer["id"], configuration["id"], suffix
        )
        _copy_checkout_for_scan(checkout, copy_root)
        copy_manifest = copy_root / manifest_rel
        home = cargo_home or (work_root / "cargo-home")
        home.mkdir(parents=True, exist_ok=True)
        result = run_checker_offline(
            checker,
            copy_manifest,
            inventory,
            configuration["target"],
            configuration.get("features", []),
            bool(configuration.get("default_features", True)),
            home,
            timeout,
        )
        return result

    first = normalize_audit_obj(run_once("copy1"))
    first["checkout_verified"] = True
    first["checkout_sha"] = verification["actual_sha"]
    if first["status"] == "error":
        error_text = " ".join(first.get("errors", []))
        kind = classify_cargo_error(error_text)
        if kind == "resolution_failure" and not (
            "cargo metadata failed" in error_text or "cargo tree failed" in error_text
        ):
            kind = "tooling_error"
        # Missing cache/metadata/platform are unknown, never asserted failures.
        if kind in (
            "missing_cache",
            "timeout",
            "malformed_metadata",
            "unsupported_platform",
            "inconclusive_join",
            "tooling_error",
        ):
            second = None
            if kind not in (
                "missing_cache", "timeout", "inconclusive_join", "tooling_error"
            ):
                second = run_once("copy2")
            after = digest_inputs(checkout)
            first.update(
                {
                    "reason_code": kind,
                    "reproductions": 1 + (1 if second else 0),
                    "inputs_unchanged": before == after,
                    "lock_digest": lock_digest,
                    "manifest_digest": manifest_digest,
                    "lock_versions": read_lock_versions(lock_path) if lock_path.exists() else {},
                    "git_pins": git_pins_from_lock(lock_path) if lock_path.exists() else [],
                }
            )
            return first
        # Resolution failure: require two independent reproductions with
        # complete inputs and the same verified clean consumer SHA.
        second = normalize_audit_obj(run_once("copy2"))
        after_verification = verify_checkout_commit(checkout, consumer["sha"])
        first_error = " ".join(first.get("errors", []))
        second_error = " ".join(second.get("errors", []))
        def error_signature(text: str) -> str:
            return re.sub(r"-copy[12]\b", "-copy", text)
        after = digest_inputs(checkout)
        confirmed = (
            second.get("status") == "error"
            and error_signature(first_error) == error_signature(second_error)
            and before == after
            and after_verification["ok"]
            and after_verification.get("actual_sha") == verification.get("actual_sha")
            and lock_digest is not None
        )
        first.update(
            {
                "reason_code": "resolution_failure_confirmed" if confirmed else "inconclusive",
                "reproductions": 2,
                "reproduced": confirmed,
                "second_error": second_error,
                "inputs_unchanged": before == after,
                "checkout_verified": bool(after_verification["ok"]),
                "lock_digest": lock_digest,
                "manifest_digest": manifest_digest,
                "lock_versions": read_lock_versions(lock_path) if lock_path.exists() else {},
                "git_pins": git_pins_from_lock(lock_path) if lock_path.exists() else [],
            }
        )
        return first
    after = digest_inputs(checkout)
    first.update(
        {
            "inputs_unchanged": before == after,
            "lock_digest": lock_digest,
            "manifest_digest": manifest_digest,
            "lock_versions": read_lock_versions(lock_path) if lock_path.exists() else {},
            "git_pins": git_pins_from_lock(lock_path) if lock_path.exists() else [],
            "configuration": config_payload,
        }
    )
    return first


# ---------------------------------------------------------------------------
# Main audit flow


def compute_checker_digest(checker: pathlib.Path) -> str:
    h = hashlib.sha256()
    files = [checker]
    helper = checker.parent / "single_versions" / "checker.py"
    if helper.exists():
        files.append(helper)
    for path in files:
        h.update(path.name.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
    return h.hexdigest()


def audit(
    config_path: pathlib.Path,
    run_url: Optional[str],
    run_time: Optional[str],
    requirements_path: Optional[pathlib.Path],
    exceptions_path: Optional[pathlib.Path],
    mode: str,
    previous_state: Optional[pathlib.Path],
    scope: Optional[str],
) -> dict:
    config = load_config(config_path)
    config_dir = config_path.parent
    registry_path = (config_dir / config["registry"]).resolve()
    inventory_path = (config_dir / config["inventory"]).resolve()
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    if config.get("checker"):
        checker_path = (config_dir / config["checker"]).resolve()
    else:
        checker_path = (repo_root / "scripts" / "check-single-versions.py").resolve()
    if not checker_path.exists():
        raise AuditError("checker script not found: {}".format(checker_path))
    requirements_path = (
        (config_dir / config["requirements"]).resolve()
        if requirements_path is None and config.get("requirements")
        else requirements_path
    )
    exceptions_path = (
        (config_dir / config["exceptions"]).resolve()
        if exceptions_path is None and config.get("exceptions")
        else exceptions_path
    )
    if requirements_path is None:
        default_req = config_dir / "requirements.json"
        if default_req.exists():
            requirements_path = default_req
    if exceptions_path is None:
        default_exc = config_dir / "exceptions.json"
        if default_exc.exists():
            exceptions_path = default_exc

    registry = load_registry(registry_path)
    requirements, exceptions = load_policy(requirements_path, exceptions_path)
    inventory_bytes = inventory_path.read_bytes()
    inventory_digest = sha256_bytes(inventory_bytes)
    checker_digest = compute_checker_digest(checker_path)
    policy_digest = sha256_value({"requirements": requirements, "exceptions": exceptions})
    registry_digest = sha256_value(registry)
    if run_time is None:
        run_time = config.get("run_time")
    if run_time is None:
        run_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_time = parse_utc(run_time, "run_time").strftime("%Y-%m-%dT%H:%M:%SZ")
    if run_url is None:
        run_url = config.get("run_url")
    run = {"url": run_url, "time": run_time, "trigger": mode}

    cargo = shutil.which("cargo")
    cargo_version = "unknown"
    if cargo:
        proc = run_command([cargo, "--version"], config_dir, os.environ.copy(), timeout=30)
        if proc["returncode"] == 0:
            cargo_version = proc["stdout"].strip()

    allow_prerelease = bool(config.get("allow_prerelease", False))
    max_resolutions = int(config.get("max_candidate_resolutions", 20))
    if max_resolutions < 1 or max_resolutions > 20:
        raise AuditError("max_candidate_resolutions must be between 1 and 20 (default 20)")
    timeout = int(config.get("timeout_seconds", 120))
    output_scope = scope or config.get("scope", "public")

    consumers = [
        c for c in config["consumers"]
        if output_scope == "private" or c.get("scope", "public") == "public"
    ]
    visible_consumer_ids = {c["id"] for c in consumers}
    visible_requirements = [
        row for row in requirements
        if output_scope == "private"
        or "*" in row["consumers"]
        or any(cid in visible_consumer_ids for cid in row["consumers"])
    ]
    visible_exceptions = [
        row for row in exceptions
        if output_scope == "private" or row["consumer"] in visible_consumer_ids
    ]
    frozen_consumers = []
    for consumer in consumers:
        checkout = (config_dir / consumer["checkout"]).resolve()
        lock_rel = consumer.get("lock")
        lock_path = checkout / lock_rel if lock_rel else checkout / "Cargo.lock"
        frozen_consumers.append(
            {
                "id": consumer["id"],
                "repository": consumer.get("repository"),
                "sha": consumer["sha"],
                "root": consumer["root"],
                "configurations": [
                    {
                        "id": cfg["id"],
                        "target": cfg["target"],
                        "features": sorted(set(cfg.get("features", []))),
                        "default_features": bool(cfg.get("default_features", True)),
                    }
                    for cfg in consumer["configurations"]
                ],
                "lock_digest": sha256_file(lock_path) if lock_path.exists() else None,
                "manifest_digest": (
                    sha256_file(checkout / consumer["manifest"])
                    if (checkout / consumer["manifest"]).exists()
                    else None
                ),
                "published": consumer.get("published"),
                "published_probe": consumer.get("published_probe"),
            }
        )
    frozen = {
        "registry_digest": registry_digest,
        "registry_source": registry.get("source", "fixture"),
        "cargo_version": cargo_version,
        "policy_digest": policy_digest,
        "inventory_digest": inventory_digest,
        "checker_digest": checker_digest,
        "requirements_source": str(requirements_path) if requirements_path else None,
        "exceptions_source": str(exceptions_path) if exceptions_path else None,
        "consumers": frozen_consumers,
        "allow_prerelease": allow_prerelease,
        "max_candidate_resolutions": max_resolutions,
    }

    prior_results = []
    if config.get("prior_results"):
        prior_path = (config_dir / config["prior_results"]).resolve()
        prior_raw = read_json(prior_path, "prior results")
        if isinstance(prior_raw, dict):
            prior_results = prior_raw.get("results", [])
        elif isinstance(prior_raw, list):
            prior_results = prior_raw
        if not isinstance(prior_results, list):
            raise AuditError("prior results must contain a list")

    prev_state = None
    if previous_state is not None and previous_state.exists():
        prev_state = read_json(previous_state, "previous state")

    # Daily scans only changed inputs (a global input change reopens all
    # consumers); manual and weekly runs reconcile every consumer.
    global_fingerprint = sha256_value(
        {
            "registry_digest": registry_digest,
            "policy_digest": policy_digest,
            "inventory_digest": inventory_digest,
            "checker_digest": checker_digest,
            "allow_prerelease": allow_prerelease,
        }
    )
    current_state = {
        "schema": SCHEMA,
        "global_fingerprint": global_fingerprint,
        "consumers": {},
        "scopes": {},
        "complete": False,
    }
    consumer_fingerprints: Dict[str, str] = {}
    scope_fingerprints: Dict[str, str] = {}
    for consumer in consumers:
        frozen_consumer = next(
            (item for item in frozen_consumers if item["id"] == consumer["id"]),
            {},
        )
        fp_input = {
            "sha": consumer["sha"],
            "root": consumer["root"],
            "manifest": consumer["manifest"],
            "configurations": consumer["configurations"],
            "lock_digest": frozen_consumer.get("lock_digest"),
            "manifest_digest": frozen_consumer.get("manifest_digest"),
            "published": consumer.get("published"),
            "published_probe": consumer.get("published_probe"),
        }
        consumer_fingerprints[consumer["id"]] = sha256_value(fp_input)
        for configuration in consumer["configurations"]:
            scope_key = "{}:{}".format(consumer["id"], configuration["id"])
            scope_fp_input = {
                "sha": consumer["sha"],
                "root": consumer["root"],
                "manifest": consumer["manifest"],
                "configuration": configuration,
                "lock_digest": frozen_consumer.get("lock_digest"),
                "manifest_digest": frozen_consumer.get("manifest_digest"),
                "published": consumer.get("published"),
                "published_probe": consumer.get("published_probe"),
            }
            scope_fingerprints[scope_key] = sha256_value(scope_fp_input)

    decisions = []
    checked_scopes = []
    missing_scopes = []
    unchanged_scopes = []
    tested_coverage = []
    untested_coverage = []
    probe_results = []
    git_pins = []
    visibility = output_scope

    with tempfile.TemporaryDirectory(prefix="stack-audit-") as temp_name:
        work_root = pathlib.Path(temp_name)
        cargo_home = work_root / "cargo-home"
        config_cargo_home = config.get("cargo_home")
        if config_cargo_home:
            prepared_home = (config_dir / config_cargo_home).resolve()
            if not prepared_home.exists():
                raise AuditError(
                    "prepared offline Cargo cache not found: {}".format(prepared_home)
                )
            shutil.copytree(prepared_home, cargo_home, symlinks=True)
        else:
            cargo_home.mkdir()
        for consumer in consumers:
            checkout = (config_dir / consumer["checkout"]).resolve()
            lock_rel = consumer.get("lock")
            lock_path = checkout / lock_rel if lock_rel else checkout / "Cargo.lock"
            baseline_lock_text = lock_path.read_text(encoding="utf-8") if lock_path.exists() else ""
            baseline_lock_versions = read_lock_versions(lock_path) if lock_path.exists() else {}
            manifest_path = checkout / consumer["manifest"]
            root_package, manifest_roots = read_workspace_roots(manifest_path)
            for dep in manifest_roots:
                dep["package"] = registry.get("renames", {}).get(dep["package"], dep["package"])
            for configuration in consumer["configurations"]:
                scope_id = {
                    "consumer": consumer["id"],
                    "configuration": configuration["id"],
                }
                scope_key = "{}:{}".format(consumer["id"], configuration["id"])
                scope_fp = scope_fingerprints[scope_key]
                prev_scope = (
                    prev_state.get("scopes", {}).get(scope_key)
                    if isinstance(prev_state, dict)
                    and isinstance(prev_state.get("scopes"), dict)
                    else None
                )
                skip_reason = configuration.get("skip_reason") or consumer.get("skip_reason")
                is_unchanged_daily = (
                    mode == "daily"
                    and prev_state is not None
                    and prev_state.get("global_fingerprint") == global_fingerprint
                    and isinstance(prev_scope, dict)
                    and prev_scope.get("complete") is True
                    and prev_scope.get("fingerprint") == scope_fp
                    and checkout.exists()
                    and verify_checkout_commit(checkout, consumer["sha"])["ok"]
                )
                if skip_reason:
                    missing_scopes.append(
                        {
                            "consumer": consumer["id"],
                            "configuration": configuration["id"],
                            "reason": skip_reason,
                        }
                    )
                    untested_coverage.append(
                        {
                            "consumer": consumer["id"],
                            "configuration": configuration["id"],
                            "kind": "locked",
                            "state": "unknown",
                            "reason": skip_reason,
                        }
                    )
                    decisions.append(
                        make_decision(
                            run, consumer, configuration, "git", consumer["sha"],
                            "unknown", "partial_scan",
                            evidence={"reason": skip_reason, "scan_complete": False},
                            verification_level="none",
                            next_action="supply missing inputs and rerun",
                        )
                    )
                    current_state["scopes"][scope_key] = {
                        "fingerprint": scope_fp,
                        "complete": False,
                    }
                    continue
                if is_unchanged_daily:
                    unchanged_scopes.append(scope_id)
                    current_state["scopes"][scope_key] = {
                        "fingerprint": scope_fp,
                        "complete": True,
                    }
                    continue
                decisions_start = len(decisions)
                missing_start = len(missing_scopes)
                untested_start = len(untested_coverage)

                scan = run_locked_scan(
                    consumer,
                    configuration,
                    config_dir,
                    checker_path,
                    inventory_path,
                    frozen,
                    work_root,
                    timeout,
                    prior_results,
                    cargo_home,
                )
                if scan.get("status") == "missing":
                    missing_scopes.append(
                        {
                            "consumer": consumer["id"],
                            "configuration": configuration["id"],
                            "reason": scan.get("reason_code", "partial_scan"),
                        }
                    )
                    untested_coverage.append(
                        {
                            "consumer": consumer["id"],
                            "configuration": configuration["id"],
                            "kind": "locked",
                            "state": "unknown",
                            "reason": scan.get("reason_code", "partial_scan"),
                        }
                    )
                    decisions.append(
                        make_decision(
                            run, consumer, configuration, "git", consumer["sha"],
                            "unknown", "partial_scan",
                            evidence={"errors": scan.get("errors", [])},
                            verification_level="none",
                            next_action="restore checkout or mark configuration unsupported",
                        )
                    )
                    current_state["scopes"][scope_key] = {
                        "fingerprint": scope_fp,
                        "complete": False,
                    }
                    continue
                checked_scopes.append(scope_id)

                for pin in scan.get("git_pins", []):
                    entry = dict(pin)
                    entry.update(
                        {"consumer": consumer["id"], "configuration": configuration["id"]}
                    )
                    if entry not in git_pins:
                        git_pins.append(entry)

                checked_names = scan.get("checked", [])
                scan_status = scan.get("status")
                if scan_status == "clean":
                    tested_coverage.append(
                        {
                            "consumer": consumer["id"],
                            "configuration": configuration["id"],
                            "kind": "locked",
                            "state": "clean",
                            "reused": scan.get("reused_from") is not None,
                        }
                    )
                elif scan_status == "duplicate":
                    tested_coverage.append(
                        {
                            "consumer": consumer["id"],
                            "configuration": configuration["id"],
                            "kind": "locked",
                            "state": "duplicate",
                            "reused": scan.get("reused_from") is not None,
                        }
                    )
                elif scan_status == "error" and scan.get("reason_code") == "resolution_failure_confirmed":
                    tested_coverage.append(
                        {
                            "consumer": consumer["id"],
                            "configuration": configuration["id"],
                            "kind": "locked",
                            "state": "resolution_failure",
                            "reused": False,
                        }
                    )

                # ---- Locked graph outcomes ---------------------------------
                if scan_status == "duplicate":
                    for duplicate in scan.get("duplicates", []):
                        name = duplicate["name"]
                        ids = sorted(inst["id"] for inst in duplicate["instances"])
                        paths = [inst["path"] for inst in duplicate["instances"]]
                        source_only = duplicate_source_only(duplicate)
                        state, exception = match_exception(
                            exceptions, consumer, configuration, name, ids,
                            parse_utc(run_time, "run_time"),
                        )
                        if state == "exact":
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "report-only", "waived_split",
                                    managed_name=name,
                                    canonical_ids=ids,
                                    constraint_paths=paths,
                                    evidence={
                                        "source_only": source_only,
                                        "duplicates": duplicate["instances"],
                                        "exception": exception,
                                    },
                                    waiver_id=exception["id"],
                                    verification_level="checker",
                                    next_action="valid until {}; {}".format(
                                        exception["expiry"], exception["removal_condition"]
                                    ),
                                )
                            )
                        elif state in ("expired", "broadened"):
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "actionable",
                                    "expired_exception" if state == "expired" else "confirmed_split",
                                    managed_name=name,
                                    canonical_ids=ids,
                                    constraint_paths=paths,
                                    evidence={
                                        "source_only": source_only,
                                        "duplicates": duplicate["instances"],
                                        "exception": exception,
                                        "exception_state": state,
                                    },
                                    waiver_id=exception["id"],
                                    verification_level="checker",
                                    next_action="remove expired or broadened exception and fix split",
                                )
                            )
                        else:
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "actionable",
                                    "confirmed_source_split" if source_only else "confirmed_split",
                                    managed_name=name,
                                    canonical_ids=ids,
                                    constraint_paths=paths,
                                    evidence={
                                        "source_only": source_only,
                                        "duplicates": duplicate["instances"],
                                    },
                                    verification_level="checker",
                                    next_action="resolve managed package identity split",
                                )
                            )
                elif scan_status == "error":
                    kind = scan.get("reason_code") or classify_cargo_error(
                        " ".join(scan.get("errors", []))
                    )
                    if kind == "resolution_failure_confirmed":
                        decisions.append(
                            make_decision(
                                run, consumer, configuration, "git", consumer["sha"],
                                "actionable", "resolution_failure_confirmed",
                                evidence={
                                    "errors": scan.get("errors", []),
                                    "reproductions": scan.get("reproductions", 2),
                                    "reproduced": True,
                                    "inputs_unchanged": scan.get("inputs_unchanged"),
                                },
                                verification_level="checker",
                                next_action="complete supported inputs and fix resolution",
                            )
                        )
                    else:
                        reason = {
                            "missing_cache": "missing_cache",
                            "timeout": "timeout",
                            "malformed_metadata": "malformed_metadata",
                            "unsupported_platform": "unsupported_platform",
                            "inconclusive_join": "inconclusive_join",
                            "tooling_error": "tooling_error",
                        }.get(kind, "inconclusive")
                        decisions.append(
                            make_decision(
                                run, consumer, configuration, "git", consumer["sha"],
                                "unknown", reason,
                                evidence={
                                    "errors": scan.get("errors", []),
                                    "reproductions": scan.get("reproductions"),
                                    "scan_complete": False,
                                },
                                verification_level="none",
                                next_action="supply missing cache/inputs; scan incomplete",
                            )
                        )
                        untested_coverage.append(
                            {
                                "consumer": consumer["id"],
                                "configuration": configuration["id"],
                                "kind": "locked",
                                "state": "unknown",
                                "reason": reason,
                            }
                        )
                elif scan_status == "clean":
                    decisions.append(
                        make_decision(
                            run, consumer, configuration, "git", consumer["sha"],
                            "clean", "clean_locked_graph",
                            evidence={
                                "checked": checked_names,
                                "reused_from": scan.get("reused_from"),
                                "inputs_unchanged": scan.get("inputs_unchanged"),
                            },
                            verification_level="checker",
                            next_action="none",
                        )
                    )

                # ---- Policy requirements ----------------------------------
                locked_versions = _lock_version_map(
                    scan.get("lock_versions", baseline_lock_versions),
                    sorted(set(checked_names) | {row["package"] for row in requirements}),
                )
                policy_covered = set()
                for row in requirements:
                    if not _requirement_applies(row, consumer, configuration):
                        continue
                    targets = _target_versions_for_policy(row)
                    for target_pkg, target in targets.items():
                        current = locked_versions.get(target_pkg, [])
                        satisfied = bool(current) and all(
                            version_satisfies_policy(v, target) for v in current
                        )
                        if satisfied:
                            continue
                        policy_covered.add(target_pkg)
                        due_text = row.get("due")
                        due = parse_utc(due_text, "requirement due") if due_text else None
                        overdue = due is not None and due <= parse_utc(run_time, "run_time")
                        if row["kind"] == "migration" and due is None:
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "report-only", "migration_without_due_date",
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    evidence={
                                        "current_versions": current,
                                        "target": target,
                                        "requirement": row,
                                    },
                                    verification_level="resolution",
                                    next_action="add a reviewed UTC due date before treating as actionable",
                                )
                            )
                            continue
                        if row["kind"] == "migration" and not overdue:
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "report-only", "migration_not_due",
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    evidence={
                                        "current_versions": current,
                                        "target": target,
                                        "due": due_text,
                                        "requirement": row,
                                    },
                                    verification_level="resolution",
                                    next_action="planned migration due {}".format(due_text),
                                )
                            )
                            continue
                        # Mandatory minimum missed or overdue migration.
                        roots_for_search = manifest_roots
                        if not roots_for_search:
                            # Fall back to lock top-level? Cannot diagnose safely.
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "unknown", "partial_scan",
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    evidence={
                                        "current_versions": current,
                                        "reason": "consumer manifest dependencies unavailable",
                                    },
                                    verification_level="none",
                                    next_action="provide readable consumer manifest",
                                )
                            )
                            continue
                        search = search_fix(
                            registry,
                            roots_for_search,
                            target_pkg,
                            target,
                            baseline_lock_versions,
                            checked_names,
                            allow_prerelease,
                            max_resolutions,
                            checker_path,
                            inventory_path,
                            configuration["target"],
                            configuration.get("features", []),
                            bool(configuration.get("default_features", True)),
                            work_root / "search-{}-{}-{}".format(
                                consumer["id"], configuration["id"], target_pkg
                            ),
                            baseline_lock_text,
                            baseline_checkout=checkout,
                            baseline_manifest=consumer["manifest"],
                            baseline_lock=lock_rel,
                            cargo_home=cargo_home,
                            timeout=timeout,
                        )
                        outcome = search.get("outcome")
                        if outcome == "proposed":
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "actionable",
                                    "mandatory_minimum_missed"
                                    if row["kind"] == "minimum"
                                    else "overdue_migration",
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    constraint_paths=search.get("constraint_paths", []),
                                    evidence={
                                        "current_versions": current,
                                        "target": target,
                                        "edits": search.get("edits"),
                                        "changed_lock_packages": search.get(
                                            "changed_lock_packages", []
                                        ),
                                        "lock_diff": search.get("lock_diff", ""),
                                        "selected_versions": search.get("selected", {}),
                                        "targeted_lock_update": search.get(
                                            "targeted_lock_update"
                                        ),
                                        "search": {
                                            "attempts": search.get("attempts"),
                                            "cap": search.get("cap"),
                                            "exhausted": False,
                                        },
                                        "checker": search.get("checker"),
                                    },
                                    proposed_version_set=search.get(
                                        "proposed_version_set", {}
                                    ),
                                    verification_level=search.get(
                                        "verification_level", "resolution"
                                    ),
                                    next_action="apply coordinated published update: {}".format(
                                        ", ".join(
                                            "{}={}".format(k, ",".join(v))
                                            for k, v in sorted(
                                                search.get("proposed_version_set", {}).items()
                                            )
                                        )
                                    ),
                                )
                            )
                        elif outcome == "missing_parent":
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "actionable", "missing_parent",
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    constraint_paths=search.get("constraints", []),
                                    evidence={
                                        "current_versions": current,
                                        "target": target,
                                        "blocking_edge": search.get("blocking_edge"),
                                        "published_version": search.get("published_version"),
                                        "blocked_by": search.get("blocked_by"),
                                        "next_prerequisite": search.get("next_prerequisite"),
                                        "targeted_lock_update": search.get(
                                            "targeted_lock_update"
                                        ),
                                        "search": search.get("search"),
                                    },
                                    verification_level="resolution",
                                    next_action="wait for upstream prerequisite: {}".format(
                                        search.get("next_prerequisite")
                                    ),
                                )
                            )
                        elif outcome == "bounded_exhausted":
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "unknown", "bounded_search_exhausted",
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    evidence={
                                        "current_versions": current,
                                        "target": target,
                                        "search": {
                                            "attempts": search.get("attempts"),
                                            "cap": search.get("cap"),
                                            "exhausted": True,
                                            "remaining_combinations": search.get(
                                                "remaining_combinations"
                                            ),
                                        },
                                    },
                                    verification_level="resolution",
                                    next_action="inspect remaining candidates; possibility not ruled out",
                                )
                            )
                            missing_scopes.append(
                                {
                                    "consumer": consumer["id"],
                                    "configuration": configuration["id"],
                                    "reason": "bounded_search_exhausted",
                                }
                            )
                        elif outcome in (
                            "missing_cache",
                            "timeout",
                            "malformed_metadata",
                            "unsupported_platform",
                            "inconclusive_join",
                            "missing_cargo",
                        ):
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "unknown", outcome,
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    evidence={
                                        "current_versions": current,
                                        "target": target,
                                        "error": search.get("error"),
                                        "targeted_lock_update": search.get(
                                            "targeted_lock_update"
                                        ),
                                        "search": {
                                            "attempts": search.get("attempts"),
                                            "cap": search.get("cap"),
                                            "exhausted": False,
                                        },
                                        "scan_complete": False,
                                    },
                                    verification_level="none",
                                    next_action="prepare offline Cargo cache with replacement crates and rerun",
                                )
                            )
                            missing_scopes.append(
                                {
                                    "consumer": consumer["id"],
                                    "configuration": configuration["id"],
                                    "reason": outcome,
                                }
                            )
                            untested_coverage.append(
                                {
                                    "consumer": consumer["id"],
                                    "configuration": configuration["id"],
                                    "kind": "candidate_validation",
                                    "state": "unknown",
                                    "reason": outcome,
                                }
                            )
                        elif outcome == "resolution_failure":
                            failure = search.get("failure", {})
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "unknown", "resolution_failure",
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    evidence={
                                        "current_versions": current,
                                        "target": target,
                                        "failure": failure,
                                    },
                                    verification_level="none",
                                    next_action="complete frozen registry inputs",
                                )
                            )
                        else:
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "unknown", "incomplete_search",
                                    managed_name=target_pkg,
                                    policy_id=row["id"],
                                    evidence={
                                        "current_versions": current,
                                        "target": target,
                                        "search": search,
                                    },
                                    verification_level="resolution",
                                    next_action="inspect blockers and rerun",
                                )
                            )

                # ---- Informational newer versions and single-bump probe ----
                if scan_status == "clean" and manifest_roots:
                    direct_packages = {dep["package"] for dep in manifest_roots}
                    for pkg in sorted(direct_packages):
                        if pkg in policy_covered:
                            continue
                        locked = sorted(
                            {entry["version"] for entry in baseline_lock_versions.get(pkg, [])},
                            key=parse_semver,
                        )
                        if not locked:
                            continue
                        current_ver = locked[-1]
                        available = _allowed_versions(registry, pkg, allow_prerelease)
                        newer = [
                            v for v in available
                            if compare_versions(v["version"], current_ver) > 0
                        ]
                        if not newer:
                            continue
                        newest = newer[0]["version"]
                        # Hypothetical single-package bump only.
                        overrides = {pkg: "={}".format(newest)}
                        try:
                            probe_graph = resolve_registry(
                                registry,
                                _roots_with_overrides(manifest_roots, overrides),
                                allow_prerelease,
                                ignore_external=True,
                            )
                            split_names = sorted(
                                name for name in checked_names
                                if len(set(probe_graph["selected"].get(name, []))) > 1
                            )
                            if split_names:
                                decisions.append(
                                    make_decision(
                                        run, consumer, configuration, "git", consumer["sha"],
                                        "report-only", "single_package_hypothetical_split",
                                        managed_name=pkg,
                                        constraint_paths=constraint_paths(probe_graph, pkg),
                                        evidence={
                                            "current_version": current_ver,
                                            "hypothetical_version": newest,
                                            "split_names": split_names,
                                            "selected": probe_graph["selected"],
                                        },
                                        verification_level="resolution",
                                        next_action="informational only; no mandatory rule applies",
                                    )
                                )
                            else:
                                decisions.append(
                                    make_decision(
                                        run, consumer, configuration, "git", consumer["sha"],
                                        "report-only", "compatible_newer_version",
                                        managed_name=pkg,
                                        evidence={
                                            "current_version": current_ver,
                                            "newer_version": newest,
                                        },
                                        proposed_version_set={
                                            name: versions
                                            for name, versions in sorted(
                                                probe_graph["selected"].items()
                                            )
                                            if name in checked_names
                                        },
                                        verification_level="resolution",
                                        next_action="informational only; no mandatory rule applies",
                                    )
                                )
                        except ResolveFailure as exc:
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "git", consumer["sha"],
                                    "report-only", "compatible_newer_version",
                                    managed_name=pkg,
                                    evidence={
                                        "current_version": current_ver,
                                        "newer_version": newest,
                                        "note": "single-package resolution failed: {}".format(
                                            exc.message
                                        ),
                                    },
                                    verification_level="resolution",
                                    next_action="informational only",
                                )
                            )

                # ---- Published-version fresh downstream probe ------------
                published = consumer.get("published")
                probe_spec = consumer.get("published_probe") or {}
                if published or probe_spec:
                    if isinstance(published, str):
                        pub_pkg, pub_ver = published, probe_spec.get("version")
                    elif isinstance(published, dict):
                        pub_pkg = published.get("package") or published.get("name")
                        pub_ver = published.get("version")
                    else:
                        pub_pkg = probe_spec.get("package")
                        pub_ver = probe_spec.get("version")
                    if not pub_pkg or not pub_ver:
                        decisions.append(
                            make_decision(
                                run, consumer, configuration, "published",
                                str(pub_ver or "unknown"), "unknown", "partial_scan",
                                evidence={"reason": "published package/version incomplete"},
                                verification_level="none",
                                next_action="supply published package/version",
                            )
                        )
                    else:
                        probe_roots = [
                            {
                                "alias": pub_pkg,
                                "package": pub_pkg,
                                "req": "={}".format(pub_ver),
                                "features": sorted(set(probe_spec.get("features", []))),
                                "default_features": bool(
                                    probe_spec.get("default_features", True)
                                ),
                                "source": CRATES_IO_SOURCE,
                            }
                        ]
                        for extra in probe_spec.get("extra_dependencies", []):
                            probe_roots.append(
                                {
                                    "alias": extra.get("alias", extra["package"]),
                                    "package": extra["package"],
                                    "req": extra.get("req", extra.get("version", "*")),
                                    "features": sorted(set(extra.get("features", []))),
                                    "default_features": bool(
                                        extra.get("default_features", True)
                                    ),
                                    "source": CRATES_IO_SOURCE,
                                }
                            )
                        probe_work = work_root / "published-{}-{}".format(
                            consumer["id"], configuration["id"]
                        )
                        validated = validate_published_probe_offline(
                            probe_roots,
                            checker_path,
                            inventory_path,
                            configuration["target"],
                            configuration.get("features", []),
                            bool(configuration.get("default_features", True)),
                            cargo_home,
                            probe_work,
                            timeout,
                        )
                        if not validated.get("ok"):
                            kind = validated.get("error_kind", "resolution_failure")
                            probe_results.append(
                                {
                                    "consumer": consumer["id"],
                                    "configuration": configuration["id"],
                                    "kind": "published_probe",
                                    "published": "{}@{}".format(pub_pkg, pub_ver),
                                    "status": "unknown",
                                    "reason": kind,
                                }
                            )
                            untested_coverage.append(
                                {
                                    "consumer": consumer["id"],
                                    "configuration": configuration["id"],
                                    "kind": "published_probe",
                                    "state": "unknown",
                                    "reason": kind,
                                }
                            )
                            decisions.append(
                                make_decision(
                                    run, consumer, configuration, "published",
                                    "{}@{}".format(pub_pkg, pub_ver),
                                    "unknown", kind,
                                    evidence={"probe_error": validated.get("error")},
                                    verification_level="none",
                                    next_action="supply registry/cache inputs; probe incomplete",
                                )
                            )
                        else:
                            probe_result = validated["checker"]
                            probe_selected = validated.get("selected", {})
                            probe_lock_diff = "".join(
                                difflib.unified_diff(
                                    baseline_lock_text.splitlines(keepends=True),
                                    validated["lock_text"].splitlines(keepends=True),
                                    fromfile="baseline/Cargo.lock",
                                    tofile="published-probe/Cargo.lock",
                                )
                            )
                            probe_results.append(
                                {
                                    "consumer": consumer["id"],
                                    "configuration": configuration["id"],
                                    "kind": "published_probe",
                                    "published": "{}@{}".format(pub_pkg, pub_ver),
                                    "status": probe_result.get("status"),
                                    "selected": probe_selected,
                                    "lock_diff": probe_lock_diff,
                                }
                            )
                            if probe_result.get("status") == "duplicate":
                                tested_coverage.append(
                                    {
                                        "consumer": consumer["id"],
                                        "configuration": configuration["id"],
                                        "kind": "published_probe",
                                        "state": "duplicate",
                                    }
                                )
                                for duplicate in probe_result.get("duplicates", []):
                                    name = duplicate["name"]
                                    ids = sorted(
                                        normalize_audit_text(inst["id"])
                                        for inst in duplicate["instances"]
                                    )
                                    paths = [
                                        [
                                            normalize_audit_text(part)
                                            if isinstance(part, str)
                                            else part
                                            for part in inst["path"]
                                        ]
                                        for inst in duplicate["instances"]
                                    ]
                                    source_only = duplicate_source_only(duplicate)
                                    state, exception = match_exception(
                                        exceptions,
                                        consumer,
                                        configuration,
                                        name,
                                        ids,
                                        parse_utc(run_time, "run_time"),
                                    )
                                    base_evidence = {
                                        "duplicates": duplicate["instances"],
                                        "selected": probe_selected,
                                        "lock_diff": probe_lock_diff,
                                        "source_only": source_only,
                                        "published_probe": "{}@{}".format(
                                            pub_pkg, pub_ver
                                        ),
                                    }
                                    if state == "exact":
                                        evidence = dict(base_evidence)
                                        evidence["exception"] = exception
                                        decisions.append(
                                            make_decision(
                                                run, consumer, configuration, "published",
                                                "{}@{}".format(pub_pkg, pub_ver),
                                                "report-only", "waived_split",
                                                managed_name=name,
                                                canonical_ids=ids,
                                                constraint_paths=paths,
                                                evidence=evidence,
                                                waiver_id=exception["id"],
                                                verification_level="checker",
                                                next_action="valid until {}; {}".format(
                                                    exception["expiry"],
                                                    exception["removal_condition"],
                                                ),
                                            )
                                        )
                                    elif state in ("expired", "broadened"):
                                        evidence = dict(base_evidence)
                                        evidence["exception"] = exception
                                        evidence["exception_state"] = state
                                        decisions.append(
                                            make_decision(
                                                run, consumer, configuration, "published",
                                                "{}@{}".format(pub_pkg, pub_ver),
                                                "actionable",
                                                "expired_exception"
                                                if state == "expired"
                                                else "stale_published_downstream",
                                                managed_name=name,
                                                canonical_ids=ids,
                                                constraint_paths=paths,
                                                evidence=evidence,
                                                waiver_id=exception["id"],
                                                verification_level="checker",
                                                next_action="remove expired or broadened exception and fix split",
                                            )
                                        )
                                    else:
                                        decisions.append(
                                            make_decision(
                                                run, consumer, configuration, "published",
                                                "{}@{}".format(pub_pkg, pub_ver),
                                                "actionable",
                                                "stale_published_downstream",
                                                managed_name=name,
                                                canonical_ids=ids,
                                                constraint_paths=paths,
                                                evidence=base_evidence,
                                                verification_level="checker",
                                                next_action="publish coordinated upstream version; current published requirements split downstream",
                                            )
                                        )
                            elif probe_result.get("status") == "clean":
                                tested_coverage.append(
                                    {
                                        "consumer": consumer["id"],
                                        "configuration": configuration["id"],
                                        "kind": "published_probe",
                                        "state": "clean",
                                    }
                                )
                            else:
                                err_kind = classify_cargo_error(
                                    " ".join(probe_result.get("errors", []))
                                )
                                untested_coverage.append(
                                    {
                                        "consumer": consumer["id"],
                                        "configuration": configuration["id"],
                                        "kind": "published_probe",
                                        "state": "unknown",
                                        "reason": err_kind,
                                    }
                                )
                                decisions.append(
                                    make_decision(
                                        run, consumer, configuration, "published",
                                        "{}@{}".format(pub_pkg, pub_ver),
                                        "unknown", err_kind,
                                        evidence={
                                            "errors": probe_result.get("errors", []),
                                            "selected": probe_selected,
                                        },
                                        verification_level="checker",
                                        next_action="rerun published probe with complete inputs",
                                    )
                                )
                scope_complete = (
                    len(missing_scopes) == missing_start
                    and len(untested_coverage) == untested_start
                    and not any(
                        d["status"] == "unknown" for d in decisions[decisions_start:]
                    )
                )
                current_state["scopes"][scope_key] = {
                    "fingerprint": scope_fp,
                    "complete": scope_complete,
                }

    # Deduplicate stable outputs.
    decisions.sort(
        key=lambda d: (
            d["consumer"],
            d["configuration"],
            d["baseline"]["kind"],
            d["status"],
            d["reason_code"],
            d["managed_name"] or "",
            d["policy_id"] or "",
            d["baseline"]["value"],
        )
    )
    git_pins.sort(key=lambda p: (p.get("consumer", ""), p["name"], p["version"], p["source"]))
    complete = not missing_scopes and not any(
        d["status"] == "unknown" for d in decisions
    )
    for consumer in consumers:
        cid = consumer["id"]
        all_complete = all(
            current_state["scopes"].get("{}:{}".format(cid, cfg["id"]), {}).get("complete")
            is True
            for cfg in consumer["configurations"]
        )
        if all_complete:
            current_state["consumers"][cid] = consumer_fingerprints[cid]
    current_state["complete"] = complete
    report = {
        "schema": SCHEMA,
        "kind": "stack-audit",
        "visibility": visibility,
        "run": run,
        "frozen": frozen,
        "scopes": {
            "checked": sorted(checked_scopes, key=lambda s: (s["consumer"], s["configuration"])),
            "missing": sorted(missing_scopes, key=lambda s: (s["consumer"], s["configuration"])),
            "unchanged": sorted(unchanged_scopes, key=lambda s: (s["consumer"], s["configuration"])),
        },
        "complete": complete,
        "coverage": {
            "tested": sorted(
                tested_coverage,
                key=lambda item: (
                    item["consumer"], item["configuration"], item["kind"], item["state"]
                ),
            ),
            "untested": sorted(
                untested_coverage,
                key=lambda item: (
                    item["consumer"], item["configuration"], item["kind"], item.get("reason", "")
                ),
            ),
        },
        "git_pins": git_pins,
        "exceptions": visible_exceptions,
        "requirements": visible_requirements,
        "decisions": decisions,
        "published_probes": sorted(
            probe_results,
            key=lambda item: (item["consumer"], item["configuration"], item["kind"]),
        ),
        "state": current_state,
    }
    return normalize_audit_obj(report)


# ---------------------------------------------------------------------------
# Markdown and CLI


def render_markdown(report: dict) -> str:
    run = report["run"]
    frozen = report["frozen"]
    lines = [
        "# Stack dependency migration audit",
        "",
        "- visibility: {}".format(report["visibility"]),
        "- run URL: {}".format(run.get("url") or "(none)"),
        "- run time UTC: {}".format(run.get("time")),
        "- trigger: {}".format(run.get("trigger")),
        "- complete: {}".format("yes" if report["complete"] else "no (incomplete)"),
        "",
        "## Frozen inputs",
        "",
        "- registry digest: `{}`".format(frozen["registry_digest"]),
        "- policy digest: `{}`".format(frozen["policy_digest"]),
        "- inventory digest: `{}`".format(frozen["inventory_digest"]),
        "- checker digest: `{}`".format(frozen["checker_digest"]),
        "- Cargo version: `{}`".format(frozen["cargo_version"]),
        "- prerelease candidates allowed: {}".format(frozen["allow_prerelease"]),
        "- candidate resolution cap: {}".format(frozen["max_candidate_resolutions"]),
        "",
        "| consumer | SHA | root | configuration | target | lock digest | baseline |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for consumer in frozen["consumers"]:
        for cfg in consumer["configurations"]:
            pub = consumer.get("published")
            baseline = (
                "published {}".format(pub if isinstance(pub, str) else json.dumps(pub, sort_keys=True))
                if pub
                else "git {}".format(consumer["sha"][:12])
            )
            lines.append(
                "| {} | `{}` | {} | {} | {} | `{}` | {} |".format(
                    consumer["id"],
                    consumer["sha"],
                    consumer["root"],
                    cfg["id"],
                    cfg["target"],
                    (consumer["lock_digest"] or "none")[:16],
                    baseline,
                )
            )
    lines += ["", "## Checked and missing scopes", ""]
    checked = report["scopes"]["checked"]
    lines.append(
        "Checked: {}".format(
            ", ".join("{}:{}".format(s["consumer"], s["configuration"]) for s in checked)
            or "(none)"
        )
    )
    missing = report["scopes"]["missing"]
    lines.append(
        "Missing: {}".format(
            ", ".join(
                "{}:{} ({})".format(s["consumer"], s["configuration"], s["reason"])
                for s in missing
            )
            or "(none)"
        )
    )
    unchanged = report["scopes"]["unchanged"]
    if unchanged:
        lines.append(
            "Unchanged (daily reuse of previous scan scope): {}".format(
                ", ".join("{}:{}".format(s["consumer"], s["configuration"]) for s in unchanged)
            )
        )
    lines += ["", "## Coverage (tested vs untested)", ""]
    for item in report["coverage"]["tested"]:
        extra = " (reused #197 result)" if item.get("reused") else ""
        lines.append(
            "- tested: {} / {} / {} = {}{}".format(
                item["consumer"], item["configuration"], item["kind"], item["state"], extra
            )
        )
    if not report["coverage"]["tested"]:
        lines.append("- tested: (none)")
    for item in report["coverage"]["untested"]:
        lines.append(
            "- untested: {} / {} / {} = {} ({})".format(
                item["consumer"],
                item["configuration"],
                item["kind"],
                item["state"],
                item.get("reason", ""),
            )
        )
    if not report["coverage"]["untested"]:
        lines.append("- untested: (none)")
    lines += ["", "## Git pins and exceptions (kept visible)", ""]
    for pin in report["git_pins"]:
        lines.append(
            "- git pin [{} / {}]: {} {} `{}`".format(
                pin.get("consumer", "?"),
                pin.get("configuration", "?"),
                pin["name"],
                pin["version"],
                pin["source"],
            )
        )
    if not report["git_pins"]:
        lines.append("- git pins: none observed in locked graphs")
    for exc in report["exceptions"]:
        lines.append(
            "- exception {}: {} {} config={} ids={} owner={} expiry={}".format(
                exc["id"],
                exc["consumer"],
                exc["managed_name"],
                exc["configuration"],
                ", ".join(sorted(exc["ids"])),
                exc["owner"],
                exc["expiry"],
            )
        )
    if not report["exceptions"]:
        lines.append("- exceptions: none reviewed")
    lines += ["", "## Decisions", ""]
    if not report["decisions"]:
        lines.append("- no decisions")
    for dec in report["decisions"]:
        lines.append(
            "### {} / {} / {} / {}".format(
                dec["consumer"], dec["configuration"], dec["baseline"]["kind"],
                dec["baseline"]["value"],
            )
        )
        lines.append(
            "- status: **{}** (`{}`)".format(dec["status"], dec["reason_code"])
        )
        if dec["managed_name"]:
            lines.append("- managed name: {}".format(dec["managed_name"]))
        if dec["policy_id"]:
            lines.append("- policy: {}".format(dec["policy_id"]))
        if dec["waiver"]:
            lines.append("- waiver: {}".format(dec["waiver"]))
        if dec["canonical_ids"]:
            lines.append("- canonical IDs: {}".format(", ".join(dec["canonical_ids"])))
        for path in dec["constraint_paths"]:
            rendered = " -> ".join(
                item if isinstance(item, str) else json.dumps(item, sort_keys=True)
                for item in path
            )
            lines.append("- constraint path: {}".format(rendered))
        if dec["proposed_version_set"]:
            lines.append(
                "- proposed version set: {}".format(
                    ", ".join(
                        "{}={}".format(k, ",".join(v))
                        for k, v in sorted(dec["proposed_version_set"].items())
                    )
                )
            )
        ev = dec.get("evidence", {})
        if ev.get("blocking_edge"):
            lines.append(
                "- blocking edge: {} (published {}); prerequisite: {}".format(
                    ev["blocking_edge"],
                    ev.get("published_version"),
                    ev.get("next_prerequisite"),
                )
            )
        if ev.get("search"):
            lines.append(
                "- search: attempts={} cap={} exhausted={}".format(
                    ev["search"].get("attempts"),
                    ev["search"].get("cap"),
                    ev["search"].get("exhausted"),
                )
            )
        lines.append("- verification level: {}".format(dec["verification_level"]))
        lines.append("- next action: {}".format(dec["next_action"]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


class CliParser(argparse.ArgumentParser):
    def error(self, message):
        raise AuditError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = CliParser(description="Read-only downstream dependency migration audit (#198).")
    parser.add_argument("--config", required=True, help="frozen audit input config JSON")
    parser.add_argument("--run-url", default=None, help="run URL recorded in the report")
    parser.add_argument("--run-time", default=None, help="UTC run timestamp (default: now)")
    parser.add_argument("--requirements", default=None, help="optional stack/requirements.json")
    parser.add_argument("--exceptions", default=None, help="optional reviewed exceptions JSON")
    parser.add_argument(
        "--mode", choices=("manual", "daily", "weekly"), default="manual",
        help="manual run, daily changed-input scan, or weekly full reconciliation",
    )
    parser.add_argument("--previous-state", default=None, help="state JSON from a prior run")
    parser.add_argument("--state-out", default=None, help="write state JSON for daily scans")
    parser.add_argument("--scope", choices=("public", "private"), default=None)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--output", default=None, help="output file (default: stdout)")
    parser.add_argument("--markdown-out", default=None, help="also write Markdown summary")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    json_requested = not (
        "markdown" in raw
        or "--format=markdown" in raw
    )
    try:
        args = parser.parse_args(raw)
        report = audit(
            pathlib.Path(args.config).resolve(),
            args.run_url,
            args.run_time,
            pathlib.Path(args.requirements).resolve() if args.requirements else None,
            pathlib.Path(args.exceptions).resolve() if args.exceptions else None,
            args.mode,
            pathlib.Path(args.previous_state).resolve() if args.previous_state else None,
            args.scope,
        )
        if args.state_out:
            write_json(pathlib.Path(args.state_out), report["state"])
        if args.markdown_out:
            path = pathlib.Path(args.markdown_out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_markdown(report), encoding="utf-8")
        if args.format == "markdown":
            sys.stdout.write(render_markdown(report))
        else:
            text = json.dumps(report, sort_keys=True, indent=2) + "\n"
            if args.output:
                path = pathlib.Path(args.output)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
        return 0 if report["complete"] else 1
    except AuditError as exc:
        if json_requested:
            sys.stdout.write(
                json.dumps(
                    {
                        "schema": SCHEMA,
                        "kind": "stack-audit",
                        "status": "error",
                        "errors": [str(exc)],
                        "reason_code": exc.reason_code,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        else:
            sys.stderr.write("error: {}\n".format(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
