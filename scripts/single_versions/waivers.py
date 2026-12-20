"""Reviewed waiver (grandfathering) policy for single-version enforcement.

A waiver temporarily grandfathers one specific pre-existing split bound to:
- repository (`owner/repo`),
- workspace root (relative POSIX manifest path, e.g. `Cargo.toml`),
- stable configuration ID,
- canonical managed package name,
- exact set of `(version, normalized_source)` identities,
- owner, reason, tracking URL, UTC expiry and deletion condition.

Path sources are normalized relative to the consumer repository root so the
same policy entry works identically across machines and disposable copies.
An expired entry, a broadened/shifted ID set or any resolution error is never
waived; matched waivers are reported visibly and stale waivers are flagged for
deletion.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote

from single_versions.checker import CheckError, PACKAGE_NAME_RE

WAIVER_SCHEMA = 1
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
PATH_ID_RE = re.compile(r"path\+file://([^#)\s]+)")
REQUIRED_WAIVER_KEYS = frozenset(
    {
        "repo",
        "root",
        "configuration",
        "name",
        "instances",
        "owner",
        "reason",
        "tracking_url",
        "expires_at",
        "deletion_condition",
    }
)


def parse_utc_timestamp(value: str, field_name: str = "expires_at") -> datetime:
    """Parse an ISO-8601 UTC timestamp string into a timezone-aware datetime."""
    if not isinstance(value, str) or not value.strip():
        raise CheckError("{} must be a nonempty UTC ISO-8601 timestamp".format(field_name))
    raw = value.strip()
    if raw.endswith("Z"):
        iso = raw[:-1] + "+00:00"
    elif raw.endswith("+00:00") or raw.endswith("-00:00"):
        iso = raw
    else:
        raise CheckError(
            "{} must specify UTC ('Z' or '+00:00'): {!r}".format(field_name, value)
        )
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise CheckError(
            "invalid UTC ISO-8601 timestamp for {} ({!r}): {}".format(
                field_name, value, exc
            )
        )
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise CheckError("{} must be in UTC: {!r}".format(field_name, value))
    return parsed.astimezone(timezone.utc)


def normalize_relative_root(root: str) -> str:
    """Validate and canonicalize a workspace manifest path relative to repo root."""
    if not isinstance(root, str) or not root.strip():
        raise CheckError("workspace root path must be a nonempty string")
    if "\\" in root:
        raise CheckError("workspace root path must use POSIX '/' separators: {!r}".format(root))
    raw = root.strip()
    if raw.startswith("/"):
        raise CheckError("workspace root path must be relative, not absolute: {!r}".format(root))
    parts = [part for part in raw.split("/") if part and part != "."]
    if not parts or any(part == ".." for part in parts):
        raise CheckError("workspace root path must not escape repository root: {!r}".format(root))
    if parts[-1] != "Cargo.toml":
        raise CheckError("workspace root path must end with Cargo.toml: {!r}".format(root))
    return "/".join(parts)


def normalize_instance_source(
    pkg_id: str, source: Optional[str], repo_root: str
) -> str:
    """Normalize a Cargo package source across machines.

    Registry and git sources are returned unchanged. Local path sources
    (`source is None`) are extracted from `pkg_id` and normalized relative to
    `repo_root` as `path:.` or `path:<posix/rel/dir>`.
    """
    if source is not None:
        if not isinstance(source, str) or not source:
            raise CheckError("invalid non-null source for package {!r}".format(pkg_id))
        return source
    match = PATH_ID_RE.search(pkg_id or "")
    if not match:
        raise CheckError(
            "cannot extract local path from Cargo package ID {!r}".format(pkg_id)
        )
    raw_path = unquote(match.group(1))
    # Handle Windows file URI prefix `/C:/...` if ever encountered.
    if re.match(r"^/[A-Za-z]:/", raw_path):
        raw_path = raw_path[1:]
    real_repo = os.path.realpath(repo_root)
    real_pkg = os.path.realpath(raw_path)
    try:
        rel = os.path.relpath(real_pkg, real_repo)
    except ValueError as exc:
        raise CheckError(
            "cannot normalize path package {!r} relative to {!r}: {}".format(
                raw_path, repo_root, exc
            )
        )
    rel_posix = rel.replace("\\", "/")
    if rel_posix == ".." or rel_posix.startswith("../"):
        raise CheckError(
            "path package {!r} is outside repository root {!r}".format(
                raw_path, repo_root
            )
        )
    return "path:." if rel_posix == "." else "path:" + rel_posix


def _validate_waiver_source(source: str) -> str:
    if not isinstance(source, str) or not source.strip():
        raise CheckError("waiver instance 'source' must be a nonempty string")
    value = source.strip()
    if value.startswith("path:"):
        rel = value[len("path:") :]
        if not rel or "\\" in rel or rel.startswith("/"):
            raise CheckError(
                "waiver path source must be workspace-relative POSIX ('path:.' or 'path:dir/sub'): {!r}".format(
                    source
                )
            )
        if rel != ".":
            parts = rel.split("/")
            if any(part in ("", ".", "..") for part in parts):
                raise CheckError(
                    "waiver path source must be canonical without '.', '..' or empty segments: {!r}".format(
                        source
                    )
                )
    return value


def load_waivers(path: str) -> List[dict]:
    """Load and strictly validate a schema-1 waivers JSON file."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        raise CheckError("waivers file not found: {}".format(path))
    except (OSError, ValueError) as exc:
        raise CheckError("cannot read waivers {}: {}".format(path, exc))

    if not isinstance(raw, dict):
        raise CheckError("waivers file must be a JSON object")
    if set(raw.keys()) != {"schema", "waivers"}:
        raise CheckError("waivers file must contain exactly the keys 'schema' and 'waivers'")
    schema = raw.get("schema")
    if isinstance(schema, bool) or schema != WAIVER_SCHEMA:
        raise CheckError("unsupported waivers schema: {!r} (expected 1)".format(schema))
    entries = raw.get("waivers")
    if not isinstance(entries, list):
        raise CheckError("waivers 'waivers' must be a list")

    validated: List[dict] = []
    seen_keys = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise CheckError("waiver entry {} must be a JSON object".format(index))
        if set(entry.keys()) != REQUIRED_WAIVER_KEYS:
            missing = sorted(REQUIRED_WAIVER_KEYS - set(entry.keys()))
            extra = sorted(set(entry.keys()) - REQUIRED_WAIVER_KEYS)
            raise CheckError(
                "waiver entry {} has invalid keys (missing={}, extra={})".format(
                    index, missing, extra
                )
            )
        repo = entry["repo"]
        if not isinstance(repo, str) or not REPO_RE.match(repo):
            raise CheckError("waiver entry {} has invalid repo {!r}".format(index, repo))
        root = normalize_relative_root(entry["root"])
        configuration = entry["configuration"]
        if not isinstance(configuration, str) or not configuration.strip():
            raise CheckError("waiver entry {} configuration must be nonempty".format(index))
        configuration = configuration.strip()
        name = entry["name"]
        if not isinstance(name, str) or not PACKAGE_NAME_RE.match(name):
            raise CheckError(
                "waiver entry {} has invalid canonical package name {!r}".format(index, name)
            )
        key = (repo, root, configuration, name)
        if key in seen_keys:
            raise CheckError(
                "duplicate waiver entry for repo={} root={} configuration={} name={}".format(
                    repo, root, configuration, name
                )
            )
        seen_keys.add(key)

        raw_instances = entry["instances"]
        if not isinstance(raw_instances, list) or len(raw_instances) < 2:
            raise CheckError(
                "waiver entry {} must specify at least 2 distinct instances".format(index)
            )
        parsed_instances: List[Tuple[str, str]] = []
        seen_inst = set()
        for inst_idx, inst in enumerate(raw_instances):
            if not isinstance(inst, dict) or set(inst.keys()) != {"version", "source"}:
                raise CheckError(
                    "waiver entry {} instance {} must contain exactly 'version' and 'source'".format(
                        index, inst_idx
                    )
                )
            version = inst["version"]
            if not isinstance(version, str) or not version.strip():
                raise CheckError(
                    "waiver entry {} instance {} version must be nonempty".format(
                        index, inst_idx
                    )
                )
            source = _validate_waiver_source(inst["source"])
            pair = (version.strip(), source)
            if pair in seen_inst:
                raise CheckError(
                    "waiver entry {} contains duplicate instance ({!r}, {!r})".format(
                        index, pair[0], pair[1]
                    )
                )
            seen_inst.add(pair)
            parsed_instances.append(pair)
        parsed_instances.sort()

        for text_field in ("owner", "reason", "deletion_condition"):
            val = entry[text_field]
            if not isinstance(val, str) or not val.strip():
                raise CheckError(
                    "waiver entry {} {} must be a nonempty string".format(index, text_field)
                )
        tracking_url = entry["tracking_url"]
        if not isinstance(tracking_url, str) or not tracking_url.startswith("https://"):
            raise CheckError(
                "waiver entry {} tracking_url must start with 'https://': {!r}".format(
                    index, tracking_url
                )
            )
        expires_dt = parse_utc_timestamp(entry["expires_at"], "expires_at")

        validated.append(
            {
                "repo": repo,
                "root": root,
                "configuration": configuration,
                "name": name,
                "instances": [
                    {"version": ver, "source": src} for ver, src in parsed_instances
                ],
                "owner": entry["owner"].strip(),
                "reason": entry["reason"].strip(),
                "tracking_url": tracking_url.strip(),
                "expires_at": expires_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "deletion_condition": entry["deletion_condition"].strip(),
            }
        )
    return validated


def _instance_pairs(instances: Sequence[dict]) -> List[Tuple[str, str]]:
    return sorted(
        (inst["version"], inst["normalized_source"]) for inst in instances
    )


def _waiver_pairs(waiver: dict) -> List[Tuple[str, str]]:
    return sorted((inst["version"], inst["source"]) for inst in waiver["instances"])


def _format_pairs(pairs: Sequence[Tuple[str, str]]) -> List[dict]:
    return [{"version": ver, "source": src} for ver, src in sorted(pairs)]


def evaluate_waivers(
    repo: str,
    root: str,
    configuration: str,
    duplicates: Sequence[dict],
    waivers: Sequence[dict],
    now_utc: datetime,
    repo_root: str,
) -> dict:
    """Evaluate duplicates for one `(repo, root, configuration)` against waivers.

    Every instance in `duplicates` gets `normalized_source` attached on a fresh
    copy so reports are self-contained and machine-independent.
    """
    normalized_root = normalize_relative_root(root)
    if now_utc.tzinfo is None:
        raise CheckError("now_utc must be timezone-aware UTC")
    now_utc = now_utc.astimezone(timezone.utc)

    scoped: Dict[str, dict] = {}
    for entry in waivers:
        if (
            entry["repo"] == repo
            and entry["root"] == normalized_root
            and entry["configuration"] == configuration
        ):
            scoped[entry["name"]] = entry

    enriched_duplicates: List[dict] = []
    for dup in duplicates:
        enriched_instances = []
        for inst in dup["instances"]:
            norm_src = normalize_instance_source(
                inst["id"], inst.get("source"), repo_root
            )
            item = dict(inst)
            item["normalized_source"] = norm_src
            enriched_instances.append(item)
        enriched_duplicates.append(
            {"name": dup["name"], "instances": enriched_instances}
        )

    matched_waivers: List[dict] = []
    waived_duplicates: List[dict] = []
    unwaived_duplicates: List[dict] = []
    expired_waivers: List[dict] = []
    mismatched_waivers: List[dict] = []
    stale_waivers: List[dict] = []

    observed_names = set()
    for dup in enriched_duplicates:
        name = dup["name"]
        observed_names.add(name)
        waiver = scoped.get(name)
        if waiver is None:
            unwaived_duplicates.append(dup)
            continue

        expires_dt = parse_utc_timestamp(waiver["expires_at"])
        observed_pairs = _instance_pairs(dup["instances"])
        expected_pairs = _waiver_pairs(waiver)

        if now_utc >= expires_dt:
            expired_waivers.append(
                {
                    "waiver": waiver,
                    "still_present": True,
                    "observed_instances": _format_pairs(observed_pairs),
                }
            )
            unwaived_duplicates.append(dup)
            continue

        if observed_pairs == expected_pairs:
            matched_waivers.append(
                {
                    "waiver": waiver,
                    "observed_instances": _format_pairs(observed_pairs),
                }
            )
            waived_duplicates.append(dup)
        else:
            observed_set = set(observed_pairs)
            expected_set = set(expected_pairs)
            mismatched_waivers.append(
                {
                    "waiver": waiver,
                    "expected_instances": _format_pairs(expected_pairs),
                    "observed_instances": _format_pairs(observed_pairs),
                    "extra_instances": _format_pairs(sorted(observed_set - expected_set)),
                    "missing_instances": _format_pairs(sorted(expected_set - observed_set)),
                }
            )
            unwaived_duplicates.append(dup)

    for name in sorted(scoped):
        if name in observed_names:
            continue
        waiver = scoped[name]
        expires_dt = parse_utc_timestamp(waiver["expires_at"])
        is_expired = now_utc >= expires_dt
        stale_waivers.append(
            {
                "waiver": waiver,
                "expired": is_expired,
                "action": "delete stale waiver entry",
            }
        )
        if is_expired:
            expired_waivers.append(
                {
                    "waiver": waiver,
                    "still_present": False,
                    "observed_instances": [],
                }
            )

    return {
        "duplicates": enriched_duplicates,
        "waived_duplicates": waived_duplicates,
        "unwaived_duplicates": unwaived_duplicates,
        "matched_waivers": matched_waivers,
        "mismatched_waivers": mismatched_waivers,
        "expired_waivers": expired_waivers,
        "stale_waivers": stale_waivers,
    }
