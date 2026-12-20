#!/usr/bin/env python3
"""Inventory tensor4all Rust workspaces and generate the #195 package list.

Two read-only phases are kept separate:

``discover``
    Reads the accessible organization repository list (through a paginated
    GitHub API client or an offline API fixture), records each repository's
    default-branch SHA and tracked Cargo.toml paths, and compares the result
    with the reviewed ``stack/workspaces.json`` manifest.

``generate``
    Reads disposable local checkouts and ``stack/workspaces.json``, runs
    ``cargo metadata --no-deps --format-version 1`` on every reviewed workspace
    root, and writes ``stack/owned.json`` plus a coverage report.  It never
    modifies a checkout and never contacts the network or GitHub.

See ``docs/design/stack-inventory.md`` for the contract and regeneration steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

SCHEMA = 1
PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")


class InventoryError(Exception):
    """A reviewed input or offline operation is invalid."""


class Inaccessible(Exception):
    """A repository, revision or tree could not be read completely."""


# ---------------------------------------------------------------------------
# Reviewed manifest
# ---------------------------------------------------------------------------


def _require_scope(value, default, where):
    scope = value if value is not None else default
    if scope not in ("public", "private"):
        raise InventoryError("{} has invalid scope: {!r}".format(where, scope))
    return scope


def load_manifest(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        raise InventoryError("manifest not found: {}".format(path))
    except (OSError, ValueError) as exc:
        raise InventoryError("cannot read manifest {}: {}".format(path, exc))

    if not isinstance(raw, dict):
        raise InventoryError("manifest must be a JSON object")
    if raw.get("schema") != SCHEMA or isinstance(raw.get("schema"), bool):
        raise InventoryError("unsupported manifest schema (expected 1)")
    organization = raw.get("organization")
    if not isinstance(organization, str) or not organization:
        raise InventoryError("manifest organization must be a nonempty string")
    visibility = _require_scope(raw.get("visibility"), "public", "manifest")
    repos_raw = raw.get("repositories")
    if not isinstance(repos_raw, list):
        raise InventoryError("manifest repositories must be a list")
    unresolved_raw = raw.get("unresolved", [])
    if not isinstance(unresolved_raw, list):
        raise InventoryError("manifest unresolved must be a list")

    repositories = []
    seen_repos = set()
    for index, repo_raw in enumerate(repos_raw):
        where = "repositories[{}]".format(index)
        if not isinstance(repo_raw, dict):
            raise InventoryError("{} must be an object".format(where))
        name = repo_raw.get("name")
        if not isinstance(name, str) or not name:
            raise InventoryError("{}.name must be a nonempty string".format(where))
        if name in seen_repos:
            raise InventoryError("duplicate repository in manifest: {}".format(name))
        seen_repos.add(name)
        scope = _require_scope(repo_raw.get("scope"), visibility, where)
        repo_visibility = _require_scope(repo_raw.get("visibility"), scope, where)
        if repo_visibility != scope:
            raise InventoryError(
                "{} has contradictory scope {!r} and visibility {!r}".format(
                    where, scope, repo_visibility
                )
            )
        roots_raw = repo_raw.get("roots", [])
        exclusions_raw = repo_raw.get("exclusions", [])
        historical_raw = repo_raw.get("historical_names", [])
        if not isinstance(roots_raw, list) or not isinstance(exclusions_raw, list):
            raise InventoryError("{} roots and exclusions must be lists".format(where))
        if not isinstance(historical_raw, list):
            raise InventoryError("{}.historical_names must be a list".format(where))
        roots = []
        seen_root_paths = set()
        for root_index, root_raw in enumerate(roots_raw):
            root_where = "{}.roots[{}]".format(where, root_index)
            if not isinstance(root_raw, dict):
                raise InventoryError("{} must be an object".format(root_where))
            manifest_path = root_raw.get("manifest")
            if not isinstance(manifest_path, str) or not manifest_path:
                raise InventoryError("{}.manifest must be a nonempty string".format(root_where))
            if manifest_path in seen_root_paths:
                raise InventoryError(
                    "{} duplicates workspace manifest {}".format(where, manifest_path)
                )
            seen_root_paths.add(manifest_path)
            role = root_raw.get("role")
            if role not in ("producer", "consumer", "both"):
                raise InventoryError("{}.role must be producer, consumer or both".format(root_where))
            lock_policy = root_raw.get("lock_policy")
            if lock_policy not in ("tracked", "ephemeral"):
                raise InventoryError("{}.lock_policy must be tracked or ephemeral".format(root_where))
            configs = root_raw.get("supported_configurations")
            if not isinstance(configs, list) or not configs:
                raise InventoryError(
                    "{}.supported_configurations must be a nonempty list".format(root_where)
                )
            for config_index, config in enumerate(configs):
                if not isinstance(config, dict):
                    raise InventoryError("configuration must be an object")
                for key in ("id", "target"):
                    if not isinstance(config.get(key), str) or not config.get(key):
                        raise InventoryError(
                            "{} configuration needs string {}".format(root_where, key)
                        )
                if not isinstance(config.get("default_features"), bool):
                    raise InventoryError(
                        "{} configuration needs boolean default_features".format(root_where)
                    )
                features = config.get("features")
                if not isinstance(features, list) or not all(
                    isinstance(item, str) for item in features
                ):
                    raise InventoryError(
                        "{} configuration needs string list features".format(root_where)
                    )
            checks = root_raw.get("existing_checks", [])
            if not isinstance(checks, list) or not all(isinstance(c, str) for c in checks):
                raise InventoryError("{}.existing_checks must be a string list".format(root_where))
            owner = root_raw.get("owner")
            if not isinstance(owner, str) or not owner:
                raise InventoryError("{}.owner must be a nonempty string".format(root_where))
            roots.append(
                {
                    "manifest": manifest_path,
                    "role": role,
                    "lock_policy": lock_policy,
                    "supported_configurations": configs,
                    "existing_checks": checks,
                    "owner": owner,
                    "scope": _require_scope(root_raw.get("scope"), scope, root_where),
                }
            )
        exclusions = []
        seen_exclusions = set()
        for exc_index, exc_raw in enumerate(exclusions_raw):
            exc_where = "{}.exclusions[{}]".format(where, exc_index)
            if not isinstance(exc_raw, dict):
                raise InventoryError("{} must be an object".format(exc_where))
            exc_path = exc_raw.get("path")
            reason = exc_raw.get("reason")
            if not isinstance(exc_path, str) or not exc_path:
                raise InventoryError("{}.path must be a nonempty string".format(exc_where))
            if not isinstance(reason, str) or not reason:
                raise InventoryError("{}.reason must be a nonempty string".format(exc_where))
            if exc_path in seen_root_paths:
                raise InventoryError(
                    "{} is both a workspace root and an exclusion".format(exc_path)
                )
            if exc_path in seen_exclusions:
                raise InventoryError(
                    "{} duplicates exclusion in {}".format(exc_path, where)
                )
            seen_exclusions.add(exc_path)
            exclusions.append(
                {
                    "path": exc_path,
                    "reason": reason,
                    "scope": _require_scope(exc_raw.get("scope"), scope, exc_where),
                }
            )
        historical_names = []
        for historical in historical_raw:
            if not isinstance(historical, str) or not PACKAGE_NAME_RE.match(historical):
                raise InventoryError(
                    "{} has invalid historical package name: {!r}".format(where, historical)
                )
            historical_names.append(historical)
        repositories.append(
            {
                "name": name,
                "visibility": repo_visibility,
                "scope": scope,
                "classification": repo_raw.get("classification", "product"),
                "role": repo_raw.get("role", "both"),
                "fork": bool(repo_raw.get("fork", False)),
                "archived": bool(repo_raw.get("archived", False)),
                "roots": roots,
                "exclusions": exclusions,
                "historical_names": sorted(set(historical_names)),
            }
        )
    unresolved = []
    for index, item in enumerate(unresolved_raw):
        where = "unresolved[{}]".format(index)
        if not isinstance(item, dict):
            raise InventoryError("{} must be an object".format(where))
        repo = item.get("repo")
        reason = item.get("reason")
        if not isinstance(repo, str) or not repo:
            raise InventoryError("{}.repo must be a nonempty string".format(where))
        if not isinstance(reason, str) or not reason:
            raise InventoryError("{}.reason must be a nonempty string".format(where))
        unresolved.append(
            {
                "repo": repo,
                "manifest": item.get("manifest"),
                "reason": reason,
                "scope": _require_scope(item.get("scope"), visibility, where),
            }
        )
    return {
        "schema": SCHEMA,
        "organization": organization,
        "visibility": visibility,
        "repositories": repositories,
        "unresolved": unresolved,
    }


def _in_scope(entry, scope):
    return entry.get("scope", "public") == scope


# ---------------------------------------------------------------------------
# API clients and discovery
# ---------------------------------------------------------------------------


class FixtureClient:
    """Offline client backed by a checked-in API response fixture."""

    def __init__(self, fixture):
        if not isinstance(fixture, dict):
            raise InventoryError("API fixture must be an object")
        pages = fixture.get("repository_pages")
        if not isinstance(pages, list) or not pages:
            raise InventoryError("API fixture needs nonempty repository_pages")
        self.pages = pages
        self.commits = fixture.get("commits", {})
        self.trees = fixture.get("trees", {})

    def list_repos(self, organization, per_page):
        for page in self.pages:
            if not isinstance(page, list):
                raise InventoryError("API fixture repository page must be a list")
            yield page

    def default_branch_sha(self, organization, repo, branch):
        key = "{}/{}".format(organization, repo)
        if key not in self.commits:
            raise Inaccessible("no commit fixture for {}".format(key))
        value = self.commits[key]
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and isinstance(value.get("sha"), str):
            return value["sha"]
        raise Inaccessible("invalid commit fixture for {}".format(key))

    def tree(self, organization, repo, sha, recursive):
        key = "{}/{}@{}".format(organization, repo, sha)
        if key not in self.trees:
            raise Inaccessible("no tree fixture for {}".format(key))
        entry = self.trees[key]
        if recursive and isinstance(entry, dict) and "recursive" in entry:
            entry = entry["recursive"]
        if not isinstance(entry, dict) or not isinstance(entry.get("tree"), list):
            raise Inaccessible("invalid tree fixture for {}".format(key))
        return entry


class GhApiClient:
    """Read-only GitHub client using ``gh api`` and explicit page loops."""

    def __init__(self):
        self.gh = shutil.which("gh")
        if self.gh is None:
            raise InventoryError("gh executable not found on PATH for discovery")

    def _api(self, endpoint):
        try:
            proc = subprocess.run(
                [self.gh, "api", "-H", "Accept: application/vnd.github+json", endpoint],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            raise Inaccessible("gh api {} timed out".format(endpoint))
        except OSError as exc:
            raise Inaccessible("gh api {} failed to start: {}".format(endpoint, exc))
        if proc.returncode != 0:
            raise Inaccessible("gh api {} failed: {}".format(endpoint, " ".join(proc.stderr.split())))
        try:
            return json.loads(proc.stdout)
        except ValueError as exc:
            raise Inaccessible("gh api {} returned invalid JSON: {}".format(endpoint, exc))

    def list_repos(self, organization, per_page):
        page = 1
        while True:
            endpoint = "orgs/{}/repos?type=all&per_page={}&page={}".format(
                organization, per_page, page
            )
            data = self._api(endpoint)
            if not isinstance(data, list):
                raise Inaccessible("repository page {} is not a list".format(page))
            yield data
            if len(data) < per_page:
                break
            page += 1

    def default_branch_sha(self, organization, repo, branch):
        data = self._api("repos/{}/{}/commits/{}".format(organization, repo, branch))
        if not isinstance(data, dict) or not isinstance(data.get("sha"), str):
            raise Inaccessible("commit response has no sha for {}".format(repo))
        return data["sha"]

    def tree(self, organization, repo, sha, recursive):
        endpoint = "repos/{}/{}/git/trees/{}".format(organization, repo, sha)
        if recursive:
            endpoint += "?recursive=1"
        data = self._api(endpoint)
        if not isinstance(data, dict) or not isinstance(data.get("tree"), list):
            raise Inaccessible("tree response is incomplete for {}".format(repo))
        return data


def _walk_tree(client, organization, repo, sha, recursive):
    """List tracked Cargo.toml paths; descend subtrees when truncated."""
    if recursive:
        response = client.tree(organization, repo, sha, recursive=True)
        if not response.get("truncated"):
            return _cargo_paths(response["tree"])
        # Truncated listings cannot be trusted; walk non-recursively instead.
    found = []

    def visit(tree_sha, prefix, ancestors):
        if tree_sha in ancestors:
            raise Inaccessible("tree cycle while listing {}".format(repo))
        response = client.tree(organization, repo, tree_sha, recursive=False)
        if response.get("truncated"):
            raise Inaccessible("incomplete tree listing for {}".format(repo))
        next_ancestors = set(ancestors)
        next_ancestors.add(tree_sha)
        for item in response.get("tree", []):
            if not isinstance(item, dict):
                raise Inaccessible("malformed tree entry in {}".format(repo))
            item_type = item.get("type")
            item_path = item.get("path")
            item_sha = item.get("sha")
            if not isinstance(item_path, str) or not isinstance(item_sha, str):
                raise Inaccessible("tree entry without path/sha in {}".format(repo))
            full = item_path if prefix == "" else prefix + "/" + item_path
            if item_type == "tree":
                visit(item_sha, full, next_ancestors)
            elif item_type == "blob" and full.rsplit("/", 1)[-1] == "Cargo.toml":
                found.append(full)
        return None

    if not recursive:
        visit(sha, "", set())
        return sorted(set(found))
    # Recursive response was truncated: descend using non-recursive tree calls.
    # The recursive partial list is ignored; walking from the root is complete.
    return sorted(set(_walk_tree(client, organization, repo, sha, recursive=False)))


def _cargo_paths(tree_entries):
    found = []
    for item in tree_entries:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "blob":
            path = item.get("path")
            if isinstance(path, str) and path.rsplit("/", 1)[-1] == "Cargo.toml":
                found.append(path)
    return sorted(set(found))


def discover(manifest, client, scope, per_page=100):
    if per_page < 1:
        raise InventoryError("--per-page must be at least 1")
    organization = manifest["organization"]
    repositories_seen = {}
    pages = 0
    denominator = 0
    for page in client.list_repos(organization, per_page):
        pages += 1
        for repo in page:
            if not isinstance(repo, dict) or not isinstance(repo.get("name"), str):
                raise InventoryError("repository list entry has no name")
            raw_visibility = repo.get("visibility", "public")
            repo_visibility = (
                "private"
                if repo.get("private") is True or raw_visibility != "public"
                else "public"
            )
            if repo_visibility != scope:
                continue
            name = repo["name"]
            if name in repositories_seen:
                continue
            repositories_seen[name] = repo
            denominator += 1

    reviewed = {
        repo["name"]: repo
        for repo in manifest["repositories"]
        if _in_scope(repo, scope)
    }
    reviewed_exclusions = {}
    for repo in manifest["repositories"]:
        if not _in_scope(repo, scope):
            continue
        for exclusion in repo["exclusions"]:
            if _in_scope(exclusion, scope):
                reviewed_exclusions[(repo["name"], exclusion["path"])] = exclusion
    reviewed_roots = {}
    for repo in manifest["repositories"]:
        if not _in_scope(repo, scope):
            continue
        for root in repo["roots"]:
            if _in_scope(root, scope):
                reviewed_roots[(repo["name"], root["manifest"])] = root
    reviewed_unresolved = {
        (item["repo"], item.get("manifest")): item
        for item in manifest["unresolved"]
        if _in_scope(item, scope)
    }

    repo_reports = []
    unmapped_manifests = []
    unknown = []
    active_repos = 0
    scanned_cargo_paths = 0
    for name in sorted(repositories_seen):
        raw = repositories_seen[name]
        archived = bool(raw.get("archived", False))
        fork = bool(raw.get("isFork", raw.get("fork", False)))
        report = {
            "name": name,
            "archived": archived,
            "fork": fork,
            "status": "unknown",
            "default_branch": None,
            "sha": None,
            "cargo_manifests": [],
            "visibility": scope,
        }
        if archived:
            report["status"] = "archived"
            repo_reports.append(report)
            continue
        default_branch = raw.get("default_branch")
        if isinstance(default_branch, dict):
            default_branch = default_branch.get("name")
        if not isinstance(default_branch, str) or not default_branch:
            default_branch = "main"
        report["default_branch"] = default_branch
        try:
            sha = client.default_branch_sha(organization, name, default_branch)
            report["sha"] = sha
            manifests = _walk_tree(client, organization, name, sha, recursive=True)
        except Inaccessible as exc:
            report["status"] = "inaccessible"
            report["reason"] = str(exc)
            unknown.append({"repo": name, "reason": str(exc)})
            repo_reports.append(report)
            continue
        report["cargo_manifests"] = manifests
        scanned_cargo_paths += len(manifests)
        if not manifests:
            report["status"] = "no-cargo"
            repo_reports.append(report)
            continue
        report["status"] = "active"
        active_repos += 1
        if name not in reviewed:
            report["unregistered"] = True
        for cargo_path in manifests:
            if (name, cargo_path) in reviewed_roots:
                continue
            if (name, cargo_path) in reviewed_exclusions:
                continue
            if (name, cargo_path) in reviewed_unresolved:
                continue
            unmapped_manifests.append({"repo": name, "path": cargo_path})
        repo_reports.append(report)

    missing_reviewed = []
    for repo_name in sorted(reviewed):
        expected = reviewed[repo_name]
        raw = repositories_seen.get(repo_name)
        if raw is None:
            missing_reviewed.append(
                {"repo": repo_name, "path": None, "kind": "repository"}
            )
            continue
        archived = bool(raw.get("archived", False))
        fork = bool(raw.get("isFork", raw.get("fork", False)))
        if archived != expected["archived"]:
            missing_reviewed.append(
                {"repo": repo_name, "path": None, "kind": "archived"}
            )
        if fork != expected["fork"]:
            missing_reviewed.append(
                {"repo": repo_name, "path": None, "kind": "fork"}
            )
    for (repo_name, cargo_path) in sorted(reviewed_roots):
        if repo_name not in repositories_seen:
            missing_reviewed.append({"repo": repo_name, "path": cargo_path, "kind": "root"})
        else:
            report = next(r for r in repo_reports if r["name"] == repo_name)
            if cargo_path not in report["cargo_manifests"]:
                missing_reviewed.append({"repo": repo_name, "path": cargo_path, "kind": "root"})
    for (repo_name, cargo_path) in sorted(reviewed_exclusions):
        if repo_name not in repositories_seen:
            missing_reviewed.append(
                {"repo": repo_name, "path": cargo_path, "kind": "exclusion"}
            )
        else:
            report = next(r for r in repo_reports if r["name"] == repo_name)
            if cargo_path not in report["cargo_manifests"]:
                missing_reviewed.append(
                    {"repo": repo_name, "path": cargo_path, "kind": "exclusion"}
                )
    unresolved_report = sorted(
        [
            {
                "repo": item["repo"],
                "manifest": item.get("manifest"),
                "reason": item["reason"],
            }
            for item in manifest["unresolved"]
            if _in_scope(item, scope)
        ],
        key=lambda item: (item["repo"], item.get("manifest") or "", item["reason"]),
    )

    complete = (
        not unknown
        and not unmapped_manifests
        and not missing_reviewed
        and not unresolved_report
        and not any(r.get("unregistered") for r in repo_reports)
    )
    sorted_repo_reports = sorted(repo_reports, key=lambda item: item["name"])
    return {
        "schema": SCHEMA,
        "phase": "discover",
        "organization": organization,
        "visibility": scope,
        "complete": complete,
        "coverage_percent": 100 if complete else None,
        "summary": {
            "repositories_total": denominator,
            "repositories_scanned": denominator
            - sum(1 for r in repo_reports if r["status"] in ("archived", "inaccessible")),
            "repositories_active": active_repos,
            "repositories_archived": sum(
                1 for r in repo_reports if r["status"] == "archived"
            ),
            "repositories_no_cargo": sum(
                1 for r in repo_reports if r["status"] == "no-cargo"
            ),
            "repositories_inaccessible": sum(
                1 for r in repo_reports if r["status"] == "inaccessible"
            ),
            "cargo_manifest_paths": scanned_cargo_paths,
            "pages": pages,
        },
        "repositories": sorted_repo_reports,
        "unregistered_repositories": sorted(
            r["name"] for r in repo_reports if r.get("unregistered")
        ),
        "unmapped_manifests": sorted(
            unmapped_manifests, key=lambda item: (item["repo"], item["path"])
        ),
        "missing_reviewed": sorted(
            missing_reviewed,
            key=lambda item: (item["repo"], item.get("path") or "", item["kind"]),
        ),
        "unresolved": unresolved_report,
        "unknown": sorted(unknown, key=lambda item: item["repo"]),
    }


# ---------------------------------------------------------------------------
# Offline generation
# ---------------------------------------------------------------------------


def _git_revision(checkout):
    try:
        proc = subprocess.run(
            ["git", "-C", checkout, "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        raise InventoryError("git rev-parse timed out in {}".format(checkout))
    except OSError as exc:
        raise InventoryError("git rev-parse failed in {}: {}".format(checkout, exc))
    if proc.returncode != 0:
        raise InventoryError(
            "cannot read git revision in {}: {}".format(checkout, " ".join(proc.stderr.split()))
        )
    sha = proc.stdout.strip()
    if not re.match(r"^[0-9a-f]{40}$", sha):
        raise InventoryError("invalid git revision in {}: {!r}".format(checkout, sha))
    return sha


def _run_metadata(checkout, manifest_path):
    env = os.environ.copy()
    env["CARGO_TERM_COLOR"] = "never"
    env["CARGO_NET_OFFLINE"] = "true"
    cargo = shutil.which("cargo")
    if cargo is None:
        raise InventoryError("cargo executable not found on PATH")
    try:
        proc = subprocess.run(
            [
                cargo,
                "metadata",
                "--no-deps",
                "--offline",
                "--format-version",
                "1",
                "--manifest-path",
                os.path.join(checkout, manifest_path),
            ],
            cwd=checkout,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        raise InventoryError(
            "cargo metadata timed out for {} in {}".format(manifest_path, checkout)
        )
    except OSError as exc:
        raise InventoryError(
            "cargo metadata failed to start for {}: {}".format(manifest_path, exc)
        )
    if proc.returncode != 0:
        raise InventoryError(
            "cargo metadata failed for {} in {}: {}".format(
                manifest_path, checkout, " ".join(proc.stderr.split())[:500]
            )
        )
    try:
        data = json.loads(proc.stdout)
    except ValueError as exc:
        raise InventoryError("cargo metadata returned invalid JSON: {}".format(exc))
    if not isinstance(data, dict) or not isinstance(data.get("packages"), list):
        raise InventoryError("cargo metadata output is missing packages")
    return data


def _canonical_json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def generate(manifest, checkouts_dir, scope, previous_owned=None, previous_coverage=None):
    organization = manifest["organization"]
    roots_out = []
    packages_detail = []
    exclusions_out = []
    unresolved_out = []
    sources = {}
    ambiguous = {}

    repo_map = {
        repo["name"]: repo
        for repo in manifest["repositories"]
        if _in_scope(repo, scope)
    }

    for repo in sorted(manifest["repositories"], key=lambda item: item["name"]):
        if not _in_scope(repo, scope):
            continue
        for exclusion in repo["exclusions"]:
            if not _in_scope(exclusion, scope):
                continue
            exclusions_out.append(
                {
                    "repo": repo["name"],
                    "path": exclusion["path"],
                    "reason": exclusion["reason"],
                }
            )
        for historical in repo["historical_names"]:
            packages_detail.append(
                {
                    "name": historical,
                    "repo": repo["name"],
                    "manifest": None,
                    "version": None,
                    "publishable": None,
                    "sha": None,
                    "historical": True,
                }
            )
        checkout = os.path.join(checkouts_dir, repo["name"])
        repo_sha = None
        for root in repo["roots"]:
            if not _in_scope(root, scope):
                continue
            root_record = {
                "repo": repo["name"],
                "manifest": root["manifest"],
                "role": root["role"],
                "lock_policy": root["lock_policy"],
                "supported_configurations": root["supported_configurations"],
                "existing_checks": root["existing_checks"],
                "owner": root["owner"],
                "status": "unresolved",
                "sha": None,
                "members": [],
            }
            if not os.path.isdir(checkout):
                reason = "checkout unavailable in offline generation input"
                unresolved_out.append(
                    {
                        "repo": repo["name"],
                        "manifest": root["manifest"],
                        "reason": reason,
                    }
                )
                roots_out.append(root_record)
                continue
            if repo_sha is None:
                try:
                    repo_sha = _git_revision(checkout)
                    sources[repo["name"]] = repo_sha
                except InventoryError as exc:
                    repo_sha = False
                    reason = str(exc)
                    unresolved_out.append(
                        {
                            "repo": repo["name"],
                            "manifest": root["manifest"],
                            "reason": reason,
                        }
                    )
                    roots_out.append(root_record)
                    continue
            if repo_sha is False:
                unresolved_out.append(
                    {
                        "repo": repo["name"],
                        "manifest": root["manifest"],
                        "reason": "checkout revision unavailable",
                    }
                )
                roots_out.append(root_record)
                continue
            root_record["sha"] = repo_sha
            try:
                metadata = _run_metadata(checkout, root["manifest"])
                expected_root = os.path.join(checkout, root["manifest"])
                expected_root_dir = os.path.realpath(os.path.dirname(expected_root))
                workspace_root = metadata.get("workspace_root")
                if not isinstance(workspace_root, str) or os.path.realpath(
                    workspace_root
                ) != expected_root_dir:
                    resolved_root = (
                        os.path.relpath(workspace_root, checkout).replace(os.sep, "/")
                        if isinstance(workspace_root, str)
                        else "unknown"
                    )
                    raise InventoryError(
                        "manifest {} belongs to workspace root {} instead of the reviewed root".format(
                            root["manifest"], resolved_root
                        )
                    )
                members = set(metadata.get("workspace_members") or [])
                if not members:
                    raise InventoryError(
                        "workspace {} has no members".format(root["manifest"])
                    )
                packages_by_id = {
                    pkg.get("id"): pkg for pkg in metadata.get("packages", [])
                }
                member_records = []
                for member_id in sorted(members):
                    pkg = packages_by_id.get(member_id)
                    if pkg is None:
                        raise InventoryError(
                            "workspace member {} missing from metadata".format(member_id)
                        )
                    name = pkg.get("name")
                    if not isinstance(name, str) or not PACKAGE_NAME_RE.match(name):
                        raise InventoryError(
                            "invalid workspace member package name: {!r}".format(name)
                        )
                    publish = pkg.get("publish")
                    publishable = publish is None or len(publish) > 0
                    manifest_rel = os.path.relpath(
                        pkg.get("manifest_path"), checkout
                    ).replace(os.sep, "/")
                    record = {
                        "name": name,
                        "repo": repo["name"],
                        "manifest": manifest_rel,
                        "workspace_manifest": root["manifest"],
                        "version": pkg.get("version"),
                        "publishable": publishable,
                        "sha": repo_sha,
                    }
                    member_records.append(record)
                    packages_detail.append(
                        {
                            "name": name,
                            "repo": repo["name"],
                            "manifest": manifest_rel,
                            "version": pkg.get("version"),
                            "publishable": publishable,
                            "sha": repo_sha,
                            "historical": False,
                        }
                    )
                    ambiguous.setdefault(name, set()).add(
                        (repo["name"], root["manifest"])
                    )
                root_record["status"] = "scanned"
                root_record["members"] = sorted(member_records, key=lambda item: item["name"])
            except InventoryError as exc:
                unresolved_out.append(
                    {
                        "repo": repo["name"],
                        "manifest": root["manifest"],
                        "reason": str(exc),
                    }
                )
            roots_out.append(root_record)

    for item in manifest["unresolved"]:
        if _in_scope(item, scope):
            unresolved_out.append(
                {
                    "repo": item["repo"],
                    "manifest": item.get("manifest"),
                    "reason": item["reason"],
                }
            )

    names = {item["name"] for item in packages_detail}
    ambiguous_out = []
    for name in sorted(ambiguous):
        owners = sorted(ambiguous[name])
        if len(owners) > 1:
            ambiguous_out.append(
                {"name": name, "owners": [{"repo": r, "manifest": m} for r, m in owners]}
            )
    preserved_previous = []
    previous_names = []
    if unresolved_out and previous_owned is None:
        raise InventoryError(
            "partial inventory has unresolved roots; pass --previous-owned with its "
            "matching coverage report to preserve previously owned names"
        )
    if previous_owned is not None:
        try:
            with open(previous_owned, "r", encoding="utf-8") as handle:
                previous = json.load(handle)
        except (OSError, ValueError) as exc:
            raise InventoryError(
                "cannot read previous owned list {}: {}".format(previous_owned, exc)
            )
        if (
            not isinstance(previous, dict)
            or previous.get("schema") != SCHEMA
            or isinstance(previous.get("schema"), bool)
            or not isinstance(previous.get("packages"), list)
            or not previous["packages"]
        ):
            raise InventoryError("previous owned list is not a valid schema-1 inventory")
        seen_previous = set()
        for item in previous["packages"]:
            if (
                not isinstance(item, str)
                or not PACKAGE_NAME_RE.match(item)
                or item in seen_previous
            ):
                raise InventoryError(
                    "previous owned list contains an invalid or duplicate package name: {!r}".format(item)
                )
            seen_previous.add(item)
        previous_names = list(previous["packages"])
    to_preserve = [
        name for name in sorted(set(previous_names)) if name not in names
    ] if unresolved_out else []
    if to_preserve:
        coverage_path = previous_coverage
        if coverage_path is None and previous_owned:
            sibling = os.path.join(os.path.dirname(os.path.abspath(previous_owned)), "coverage.json")
            if os.path.isfile(sibling):
                coverage_path = sibling
        if coverage_path is None:
            raise InventoryError(
                "cannot verify the scope of the previous owned list; pass --previous-coverage"
            )
        try:
            with open(coverage_path, "r", encoding="utf-8") as handle:
                prior_coverage = json.load(handle)
        except (OSError, ValueError) as exc:
            raise InventoryError(
                "cannot read previous coverage {}: {}".format(coverage_path, exc)
            )
        if not isinstance(prior_coverage, dict) or prior_coverage.get("visibility") != scope:
            raise InventoryError(
                "previous coverage {} does not confirm visibility {!r}".format(
                    coverage_path, scope
                )
            )
        previous_owned_sorted = {"schema": SCHEMA, "packages": sorted(set(previous_names))}
        previous_digest = "sha256:" + hashlib.sha256(
            _canonical_json_bytes(previous_owned_sorted)
        ).hexdigest()
        if prior_coverage.get("content_digest") != previous_digest:
            raise InventoryError(
                "previous coverage {} does not match the previous owned list digest".format(
                    coverage_path
                )
            )
    for previous_name in to_preserve:
        # An unresolved root must never silently drop a previously owned name.
        preserved_previous.append(previous_name)
        names.add(previous_name)
        packages_detail.append(
            {
                "name": previous_name,
                "repo": None,
                "manifest": None,
                "version": None,
                "publishable": None,
                "sha": None,
                "historical": False,
                "preserved_previous": True,
            }
        )
    if not names:
        raise InventoryError(
            "no package names found for scope {!r}; refusing to write an empty inventory".format(
                scope
            )
        )

    packages_detail.sort(
        key=lambda item: (
            item["name"],
            item.get("repo") or "",
            item.get("manifest") or "",
            item.get("historical", False),
        )
    )
    owned = {"schema": SCHEMA, "packages": sorted(names)}
    digest = hashlib.sha256(_canonical_json_bytes(owned)).hexdigest()

    roots_total = sum(
        1
        for repo in manifest["repositories"]
        if _in_scope(repo, scope)
        for root in repo["roots"]
        if _in_scope(root, scope)
    )
    roots_scanned = sum(1 for root in roots_out if root["status"] == "scanned")
    repositories_total = len(repo_map)
    repositories_scanned = len(
        {
            root["repo"]
            for root in roots_out
            if root["status"] == "scanned"
        }
    )
    repositories_with_roots = len(
        {
            repo["name"]
            for repo in manifest["repositories"]
            if _in_scope(repo, scope)
            and any(_in_scope(root, scope) for root in repo["roots"])
        }
    )
    unresolved_repos = {item["repo"] for item in unresolved_out}
    complete = (
        not unresolved_out
        and roots_scanned == roots_total
        and repositories_scanned == repositories_with_roots
    )
    summary = {
        "repositories_denominator": repositories_total,
        "repositories_with_roots": repositories_with_roots,
        "repositories_scanned": repositories_scanned,
        "repositories_unresolved": len(
            {
                repo["name"]
                for repo in manifest["repositories"]
                if _in_scope(repo, scope)
                and repo["name"] in unresolved_repos
            }
        ),
        "roots_total": roots_total,
        "roots_scanned": roots_scanned,
        "roots_unresolved": len(unresolved_out),
        "packages_total": len(names),
        "packages_scanned_members": sum(
            1 for item in packages_detail if not item.get("historical") and not item.get("preserved_previous")
        ),
        "packages_publishable": sum(
            1 for item in packages_detail if item.get("publishable") is True
        ),
        "packages_unpublished": sum(
            1 for item in packages_detail if item.get("publishable") is False
        ),
        "historical_names": sum(
            1 for item in packages_detail if item.get("historical")
        ),
        "preserved_previous_names": len(preserved_previous),
        "exclusions": len(exclusions_out),
        "ambiguous_ownership": len(ambiguous_out),
    }
    coverage = {
        "schema": SCHEMA,
        "phase": "generate",
        "organization": organization,
        "visibility": scope,
        "complete": complete,
        "coverage_percent": 100 if complete else None,
        "status": "complete" if complete else "partial",
        "summary": summary,
        "content_digest": "sha256:" + digest,
        "roots": sorted(roots_out, key=lambda item: (item["repo"], item["manifest"])),
        "packages": packages_detail,
        "exclusions": sorted(
            exclusions_out, key=lambda item: (item["repo"], item["path"])
        ),
        "unresolved": sorted(
            unresolved_out,
            key=lambda item: (item["repo"], item.get("manifest") or "", item["reason"]),
        ),
        "ambiguous_ownership": ambiguous_out,
        "preserved_previous_names": sorted(preserved_previous),
        "historical_names": sorted(
            item["name"] for item in packages_detail if item.get("historical")
        ),
        "sources": [
            {"repo": name, "sha": sources[name]} for name in sorted(sources)
        ],
    }
    return owned, coverage


def render_coverage_markdown(coverage):
    summary = coverage["summary"]
    lines = [
        "# Stack inventory coverage",
        "",
        "- Visibility: `{}`".format(coverage["visibility"]),
        "- Organization: `{}`".format(coverage["organization"]),
        "- Status: `{}`".format(coverage["status"]),
        "- Coverage: {}".format(
            "100% (complete)"
            if coverage["coverage_percent"] == 100
            else "partial (not 100%; unconfirmed roots cannot report complete)"
        ),
        "- Content digest: `{}`".format(coverage["content_digest"]),
        "- Repositories (denominator): {}".format(summary["repositories_denominator"]),
        "- Repositories with roots: {}".format(summary["repositories_with_roots"]),
        "- Repositories scanned: {}".format(summary["repositories_scanned"]),
        "- Repositories unresolved: {}".format(summary["repositories_unresolved"]),
        "- Workspace roots: {} scanned / {} total".format(
            summary["roots_scanned"], summary["roots_total"]
        ),
        "- Packages: {} total, {} publishable, {} unpublished".format(
            summary["packages_total"],
            summary["packages_publishable"],
            summary["packages_unpublished"],
        ),
        "- Exclusions: {}".format(summary["exclusions"]),
        "- Historical names: {}".format(summary["historical_names"]),
        "- Preserved previous names: {}".format(summary["preserved_previous_names"]),
        "- Ambiguous ownership: {}".format(summary["ambiguous_ownership"]),
        "",
    ]
    if coverage["unresolved"]:
        lines.extend(["## Unresolved roots", ""])
        for item in coverage["unresolved"]:
            lines.append(
                "- `{}` `{}`: {}".format(
                    item["repo"], item.get("manifest") or "(repository)", item["reason"]
                )
            )
        lines.append("")
    if coverage["exclusions"]:
        lines.extend(["## Reviewed exclusions", ""])
        for item in coverage["exclusions"]:
            lines.append("- `{}` `{}`: {}".format(item["repo"], item["path"], item["reason"]))
        lines.append("")
    if coverage["ambiguous_ownership"]:
        lines.extend(["## Ambiguous ownership", ""])
        for item in coverage["ambiguous_ownership"]:
            owners = ", ".join(
                "`{}/{}`".format(owner["repo"], owner["manifest"]) for owner in item["owners"]
            )
            lines.append("- `{}`: {}".format(item["name"], owners))
        lines.append("")
    lines.extend(["## Source revisions", ""])
    if coverage["sources"]:
        for source in coverage["sources"]:
            lines.append("- `{}` at `{}`".format(source["repo"], source["sha"]))
    else:
        lines.append("- (none)")
    lines.append("")
    lines.extend(["## Scanned workspace roots", ""])
    for root in coverage["roots"]:
        members = ", ".join(m["name"] for m in root["members"]) or "(none)"
        lines.append(
            "- `{}` `{}` [{}]: sha `{}`; members: {}".format(
                root["repo"],
                root["manifest"],
                root["status"],
                root["sha"] or "unresolved",
                members,
            )
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_json(path, value):
    if path is None:
        return
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _write_text(path, text):
    if path is None:
        return
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def build_parser():
    parser = argparse.ArgumentParser(description="Inventory tensor4all Rust workspaces")
    sub = parser.add_subparsers(dest="command", required=True)

    discover_parser = sub.add_parser("discover", help="read-only organization discovery")
    discover_parser.add_argument("--manifest", required=True)
    discover_parser.add_argument("--org", default=None)
    discover_parser.add_argument("--api-fixture", default=None)
    discover_parser.add_argument("--scope", choices=("public", "private"), default=None)
    discover_parser.add_argument("--per-page", type=int, default=100)
    discover_parser.add_argument("--report-out", default=None)
    discover_parser.add_argument("--markdown-out", default=None)

    generate_parser = sub.add_parser("generate", help="offline inventory from checkouts")
    generate_parser.add_argument("--manifest", required=True)
    generate_parser.add_argument("--checkouts", required=True)
    generate_parser.add_argument("--scope", choices=("public", "private"), default=None)
    generate_parser.add_argument("--owned-out", default=None)
    generate_parser.add_argument("--coverage-json", default=None)
    generate_parser.add_argument("--coverage-md", default=None)
    generate_parser.add_argument("--previous-owned", default=None)
    generate_parser.add_argument("--previous-coverage", default=None)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        scope = args.scope or manifest["visibility"]
        if args.command == "discover":
            if args.org is not None and args.org != manifest["organization"]:
                raise InventoryError(
                    "--org {} does not match manifest organization {}".format(
                        args.org, manifest["organization"]
                    )
                )
            if args.api_fixture is not None:
                with open(args.api_fixture, "r", encoding="utf-8") as handle:
                    client = FixtureClient(json.load(handle))
            else:
                client = GhApiClient()
            report = discover(manifest, client, scope, per_page=args.per_page)
            if args.report_out:
                _write_json(args.report_out, report)
            else:
                sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
            if args.markdown_out:
                _write_text(args.markdown_out, _discovery_markdown(report))
            return 0 if report["complete"] else 1
        checkouts = os.path.abspath(args.checkouts)
        if not os.path.isdir(checkouts):
            raise InventoryError("checkouts directory not found: {}".format(checkouts))
        owned, coverage = generate(
            manifest,
            checkouts,
            scope,
            previous_owned=args.previous_owned,
            previous_coverage=args.previous_coverage,
        )
        if args.owned_out:
            _write_json(args.owned_out, owned)
        if args.coverage_json:
            _write_json(args.coverage_json, coverage)
        if args.coverage_md:
            _write_text(args.coverage_md, render_coverage_markdown(coverage))
        if not args.owned_out and not args.coverage_json and not args.coverage_md:
            sys.stdout.write(json.dumps(coverage, indent=2, sort_keys=True) + "\n")
        return 0 if coverage["complete"] else 1
    except (InventoryError, Inaccessible, OSError, ValueError) as exc:
        sys.stderr.write("error: {}\n".format(exc))
        return 2


def _discovery_markdown(report):
    summary = report["summary"]
    lines = [
        "# Organization discovery report",
        "",
        "- Organization: `{}`".format(report["organization"]),
        "- Visibility: `{}`".format(report["visibility"]),
        "- Complete: `{}`".format(str(report["complete"]).lower()),
        "- Coverage: {}".format(
            "100%"
            if report["coverage_percent"] == 100
            else "partial (unknown or unregistered items exist)"
        ),
        "- Repository denominator: {}".format(summary["repositories_total"]),
        "- Active / archived / no-Cargo / inaccessible: {} / {} / {} / {}".format(
            summary["repositories_active"],
            summary["repositories_archived"],
            summary["repositories_no_cargo"],
            summary["repositories_inaccessible"],
        ),
        "- Tracked Cargo.toml paths: {}".format(summary["cargo_manifest_paths"]),
        "- API pages read: {}".format(summary["pages"]),
        "- Unregistered repositories: {}".format(
            ", ".join("`{}`".format(n) for n in report["unregistered_repositories"]) or "(none)"
        ),
        "- Unmapped manifests: {}".format(
            ", ".join(
                "`{}:{}`".format(m["repo"], m["path"])
                for m in report["unmapped_manifests"]
            )
            or "(none)"
        ),
        "- Missing reviewed entries: {}".format(
            ", ".join(
                (
                    "`{}:{}` ({})".format(m["repo"], m["path"], m["kind"])
                    if m.get("path") is not None
                    else "`{}` ({})".format(m["repo"], m["kind"])
                )
                for m in report["missing_reviewed"]
            )
            or "(none)"
        ),
        "- Unknown / inaccessible: {}".format(
            ", ".join("`{}`".format(u["repo"]) for u in report["unknown"]) or "(none)"
        ),
        "",
        "## Repositories",
        "",
    ]
    for repo in report["repositories"]:
        lines.append(
            "- `{}` [{}] sha `{}` manifests: {}".format(
                repo["name"],
                repo["status"],
                repo["sha"] or "unknown",
                ", ".join("`{}`".format(path) for path in repo["cargo_manifests"]) or "(none)",
            )
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
