#!/usr/bin/env python3
"""Prepare immutable downstream snapshots for the stack migration audit (#198).

Fetches the pinned downstream repositories at concrete commits, freezes their
working trees as immutable per-run checkouts (the audit still copies them to
disposable directories), builds a crates.io registry snapshot preserving full
normal dependency metadata (including external dependencies, ``optional``, and
``target`` cfg filters), resolves ``latest`` published-probe versions to
concrete versions, and prepares an offline Cargo cache covering:

1. Each consumer's existing locked graph (``cargo fetch --locked``);
2. Each configured ``published_probe`` and its full transitive dependency graph;
3. Replacement target versions (latest stable versions of ``registry_packages``
   and any targets declared in ``--requirements``) so coordinated updates can be
   validated offline against actual published crates.

If an offline audit later requires a crate version that was not prefetched into
``cargo-home``, the audit fails closed with ``unknown`` / ``missing_cache``.

The audit itself stays read-only and offline; only this preparation step uses
the network and Cargo's fetch operation.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

SCHEMA = 1
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")
SEMVER_RE = re.compile(
    r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
INDEX_BASE = "https://index.crates.io"


class PrepareError(Exception):
    pass


def run(args, cwd=None, env=None, timeout=900, check=True):
    try:
        proc = subprocess.run(
            [str(a) for a in args],
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise PrepareError("command timed out: {}".format(" ".join(str(a) for a in args)))
    if check and proc.returncode != 0:
        raise PrepareError(
            "command failed ({}): {}\n{}".format(
                proc.returncode, " ".join(str(a) for a in args), proc.stderr.strip()[:2000]
            )
        )
    return proc


def git(args, cwd=None, timeout=900):
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    return run(["git"] + list(args), cwd=cwd, env=env, timeout=timeout)


def prepare_checkout(spec, output_dir, local_source=None):
    cid = spec["id"]
    repository = spec.get("repository")
    commit = spec.get("commit")
    ref = spec.get("ref", "HEAD")
    source = local_source or spec.get("path")
    dest = output_dir / "consumers" / cid
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source:
        source_path = pathlib.Path(source).expanduser().resolve()
        if not source_path.exists():
            raise PrepareError("local downstream checkout not found: {}".format(source_path))
        git(["clone", "--quiet", "--no-checkout", str(source_path), str(dest)])
        target = commit or "origin/{}".format(ref)
        git(["checkout", "--quiet", "--detach", target], cwd=dest)
    else:
        if not repository:
            raise PrepareError("downstream {} requires repository or path".format(cid))
        dest.mkdir(parents=True)
        git(["init", "--quiet"], cwd=dest)
        git(["remote", "add", "origin", repository], cwd=dest)
        target = commit or ref
        fetch = run(
            [
                "git", "-C", str(dest), "fetch", "--quiet", "--depth", "1", "origin", target,
            ],
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            timeout=900,
            check=False,
        )
        if fetch.returncode != 0:
            if commit and commit != ref:
                git(["fetch", "--quiet", "--depth", "1", "origin", ref], cwd=dest)
                git(["checkout", "--quiet", "--detach", commit], cwd=dest)
            else:
                raise PrepareError(
                    "git fetch failed for {}: {}".format(cid, fetch.stderr.strip()[:1000])
                )
        else:
            git(["checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=dest)
    actual_sha = git(["rev-parse", "HEAD"], cwd=dest).stdout.strip()
    if commit and actual_sha != commit:
        raise PrepareError(
            "downstream {} resolved to {}, expected pinned {}".format(cid, actual_sha, commit)
        )
    status = git(
        ["status", "--porcelain", "--untracked-files=normal"], cwd=dest
    ).stdout.strip()
    if status:
        raise PrepareError("downstream {} checkout is dirty: {}".format(cid, status[:500]))
    return dest, actual_sha


def index_url(name):
    if len(name) == 1:
        return "{}/1/{}".format(INDEX_BASE, name)
    if len(name) == 2:
        return "{}/2/{}".format(INDEX_BASE, name)
    if len(name) == 3:
        return "{}/3/{}/{}".format(INDEX_BASE, name[0], name)
    return "{}/{}/{}/{}".format(INDEX_BASE, name[:2], name[2:4], name)


def fetch_index_entries(name):
    url = index_url(name)
    request = urllib.request.Request(url, headers={"User-Agent": "tensor4all-meta-audit"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise PrepareError("index fetch failed for {}: {}".format(name, exc))
    except urllib.error.URLError as exc:
        raise PrepareError("index fetch failed for {}: {}".format(name, exc))
    entries = []
    for line in body.splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def parse_semver(version):
    match = SEMVER_RE.match(version or "")
    if not match:
        raise PrepareError("invalid semantic version: {!r}".format(version))
    prerelease = match.group(4)
    pre_parts = ()
    if prerelease:
        pre_parts = tuple(
            (0, int(part)) if part.isdigit() else (1, part)
            for part in prerelease.split(".")
        )
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)), pre_parts)


def is_prerelease(version):
    try:
        return bool(parse_semver(version)[3])
    except PrepareError:
        return True


def latest_stable_version(registry, package):
    crate = (registry.get("crates") or {}).get(package)
    if not crate:
        return None
    candidates = []
    for entry in crate.get("versions", []):
        ver = entry.get("version")
        if not isinstance(ver, str) or not ver:
            continue
        if entry.get("yanked"):
            continue
        if is_prerelease(ver):
            continue
        try:
            key = parse_semver(ver)
        except PrepareError:
            continue
        candidates.append((key, ver))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def build_registry(packages):
    ordered = []
    seen = set()
    for name in packages:
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise PrepareError("invalid registry package name: {!r}".format(name))
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    raw = {}
    for name in ordered:
        raw[name] = fetch_index_entries(name)
    crates = {}
    for name in ordered:
        versions = []
        for entry in raw.get(name, []):
            version = entry.get("vers")
            if not isinstance(version, str) or not version:
                continue
            requirements = []
            for dep in entry.get("deps", []):
                if not isinstance(dep, dict):
                    continue
                if dep.get("kind", "normal") != "normal":
                    continue
                package = dep.get("package") or dep.get("name")
                if not isinstance(package, str) or not package:
                    continue
                alias = dep.get("name") or package
                requirements.append(
                    {
                        "alias": alias,
                        "package": package,
                        "req": dep.get("req", "*"),
                        "features": list(dep.get("features", [])),
                        "default_features": bool(dep.get("default_features", True)),
                        "optional": bool(dep.get("optional", False)),
                        "target": dep.get("target"),
                        "kind": dep.get("kind", "normal"),
                    }
                )
            features = dict(entry.get("features") or {})
            features.update(entry.get("features2") or {})
            versions.append(
                {
                    "version": version,
                    "yanked": bool(entry.get("yanked", False)),
                    "requirements": requirements,
                    "features": features,
                    "source": CRATES_IO_SOURCE,
                }
            )
        if versions:
            crates[name] = {"versions": versions}
    if not crates:
        raise PrepareError("no crates found for registry snapshot")
    return {
        "schema": SCHEMA,
        "source": "crates.io sparse index snapshot",
        "renames": {},
        "crates": crates,
    }


def resolve_published_probe_specs(consumers, registry):
    """Resolve 'latest' (or omitted) published/published_probe versions concretely."""
    for entry in consumers:
        published = entry.get("published")
        probe = entry.get("published_probe")
        if not published and not probe:
            continue
        pub_pkg = None
        pub_ver = None
        if isinstance(published, dict):
            pub_pkg = published.get("package") or published.get("name")
            pub_ver = published.get("version")
        elif isinstance(published, str):
            pub_pkg = published
        if isinstance(probe, dict):
            pub_pkg = pub_pkg or probe.get("package")
            if pub_ver in (None, "", "latest"):
                pub_ver = probe.get("version")
        if not pub_pkg:
            raise PrepareError(
                "downstream {} published/published_probe requires package".format(entry["id"])
            )
        if pub_ver in (None, "", "latest"):
            resolved = latest_stable_version(registry, pub_pkg)
            if not resolved:
                raise PrepareError(
                    "cannot resolve latest published version for {} (downstream {})".format(
                        pub_pkg, entry["id"]
                    )
                )
            pub_ver = resolved
        if isinstance(published, dict):
            published = copy.deepcopy(published)
            published["package"] = pub_pkg
            published["version"] = pub_ver
            entry["published"] = published
        elif published is not None:
            entry["published"] = {"package": pub_pkg, "version": pub_ver}
        if isinstance(probe, dict):
            probe = copy.deepcopy(probe)
            probe["package"] = pub_pkg
            probe["version"] = pub_ver
            entry["published_probe"] = probe


def collect_replacement_targets(registry, requirements_path=None):
    """Collect (package, version) pairs to prefetch for offline candidate validation."""
    targets = set()
    for pkg in sorted((registry.get("crates") or {}).keys()):
        latest = latest_stable_version(registry, pkg)
        if latest:
            targets.add((pkg, latest))
    if requirements_path is not None and pathlib.Path(requirements_path).exists():
        req_doc = json.loads(pathlib.Path(requirements_path).read_text(encoding="utf-8"))
        for row in req_doc.get("requirements", []) if isinstance(req_doc, dict) else []:
            if not isinstance(row, dict):
                continue
            pkg = row.get("package")
            min_ver = row.get("minimum_fixed_version")
            if isinstance(pkg, str) and isinstance(min_ver, str):
                targets.add((pkg, min_ver))
            mig = row.get("migration_target")
            if isinstance(mig, str) and isinstance(pkg, str):
                targets.add((pkg, mig))
            elif isinstance(mig, dict):
                for mpkg, mver in mig.items():
                    if isinstance(mpkg, str) and isinstance(mver, str):
                        targets.add((mpkg, mver))
    return sorted(targets)


def _write_fetch_manifest(scratch_dir, name, deps):
    scratch_dir.mkdir(parents=True, exist_ok=True)
    (scratch_dir / "src").mkdir(exist_ok=True)
    (scratch_dir / "src" / "lib.rs").write_text("pub fn prefetch() {}\n", encoding="utf-8")
    lines = [
        "[package]",
        "name = {}".format(json.dumps(name)),
        "version = \"0.1.0\"",
        "edition = \"2021\"",
        "",
        "[workspace]",
        "",
        "[dependencies]",
    ]
    for dep in deps:
        alias = dep.get("alias") or dep["package"]
        entry = [
            "package = {}".format(json.dumps(dep["package"])),
            "version = {}".format(json.dumps(dep["req"])),
        ]
        if dep.get("features"):
            entry.append(
                "features = [{}]".format(
                    ", ".join(json.dumps(f) for f in sorted(set(dep["features"])))
                )
            )
        if not dep.get("default_features", True):
            entry.append("default-features = false")
        lines.append("{} = {{ {} }}".format(json.dumps(alias), ", ".join(entry)))
    lines.append("")
    manifest = scratch_dir / "Cargo.toml"
    manifest.write_text("\n".join(lines), encoding="utf-8")
    return manifest


def prepare_offline_cache(consumers, cargo_home, registry=None, replacement_targets=None):
    cargo = shutil.which("cargo")
    if cargo is None:
        raise PrepareError("cargo executable not found on PATH")
    env = os.environ.copy()
    env["CARGO_HOME"] = str(cargo_home)
    env["CARGO_TERM_COLOR"] = "never"
    env.pop("CARGO_NET_OFFLINE", None)

    prefetched_probes = []
    prefetched_targets = []
    prefetch_warnings = []

    with tempfile.TemporaryDirectory(prefix="stack-audit-prefetch-") as tmp_name:
        tmp_dir = pathlib.Path(tmp_name)
        env["CARGO_TARGET_DIR"] = str(tmp_dir / "cargo-target")
        for entry in consumers:
            checkout = entry["checkout_path"]
            manifest = checkout / entry["manifest"]
            run(
                [
                    cargo, "fetch", "--locked", "--manifest-path", str(manifest),
                ],
                cwd=manifest.parent,
                env=env,
                timeout=1800,
            )
            status = git(
                ["status", "--porcelain", "--untracked-files=normal"], cwd=checkout
            ).stdout.strip()
            if status:
                raise PrepareError(
                    "cargo fetch modified downstream {}: {}".format(entry["id"], status[:500])
                )
        # Fetch actual published crates (and all transitive dependencies) for
        # every configured published_probe so offline probes resolve real crates.
        for idx, entry in enumerate(consumers):
            probe = entry.get("published_probe")
            published = entry.get("published")
            if not probe and not published:
                continue
            pub_pkg = None
            pub_ver = None
            if isinstance(probe, dict):
                pub_pkg = probe.get("package")
                pub_ver = probe.get("version")
            if isinstance(published, dict):
                pub_pkg = pub_pkg or published.get("package") or published.get("name")
                pub_ver = pub_ver or published.get("version")
            if not pub_pkg or not pub_ver:
                continue
            deps = [
                {
                    "alias": pub_pkg,
                    "package": pub_pkg,
                    "req": "={}".format(pub_ver),
                    "features": list((probe or {}).get("features", [])),
                    "default_features": bool((probe or {}).get("default_features", True)),
                }
            ]
            for extra in (probe or {}).get("extra_dependencies", []):
                deps.append(
                    {
                        "alias": extra.get("alias", extra["package"]),
                        "package": extra["package"],
                        "req": extra.get("req", extra.get("version", "*")),
                        "features": list(extra.get("features", [])),
                        "default_features": bool(extra.get("default_features", True)),
                    }
                )
            probe_dir = tmp_dir / "probe-{}-{}".format(idx, entry["id"])
            probe_manifest = _write_fetch_manifest(probe_dir, "audit-probe-prefetch", deps)
            run(
                [cargo, "fetch", "--manifest-path", str(probe_manifest)],
                cwd=probe_dir,
                env=env,
                timeout=1800,
            )
            prefetched_probes.append(
                {
                    "consumer": entry["id"],
                    "package": pub_pkg,
                    "version": pub_ver,
                }
            )

        # Prefetch replacement crate versions (latest stable versions of
        # registry_packages plus explicit requirement targets) so offline
        # candidate validation can resolve newer targets without network access.
        targets = list(replacement_targets or [])
        for idx, (pkg, ver) in enumerate(targets):
            tdir = tmp_dir / "target-{}-{}".format(idx, pkg)
            tmanifest = _write_fetch_manifest(
                tdir,
                "audit-target-prefetch",
                [{"alias": pkg, "package": pkg, "req": "={}".format(ver)}],
            )
            proc = run(
                [cargo, "fetch", "--manifest-path", str(tmanifest)],
                cwd=tdir,
                env=env,
                timeout=1800,
                check=False,
            )
            if proc.returncode == 0:
                prefetched_targets.append({"package": pkg, "version": ver})
            else:
                prefetch_warnings.append(
                    {
                        "package": pkg,
                        "version": ver,
                        "error": proc.stderr.strip()[:500],
                    }
                )

    return {
        "prefetched_published_probes": prefetched_probes,
        "prefetched_targets": prefetched_targets,
        "prefetch_warnings": prefetch_warnings,
    }


def prepare(
    pins_path,
    output_dir,
    local_sources=None,
    skip_cache=False,
    requirements_path=None,
):
    pins = json.loads(pathlib.Path(pins_path).read_text(encoding="utf-8"))
    if not isinstance(pins, dict) or pins.get("schema") != SCHEMA:
        raise PrepareError("pins file must be an object with schema 1")
    output_dir = pathlib.Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    downstreams = pins.get("downstreams")
    if not isinstance(downstreams, list) or not downstreams:
        raise PrepareError("pins file requires a nonempty downstreams list")
    consumers = []
    for spec in downstreams:
        if not isinstance(spec, dict) or not spec.get("id"):
            raise PrepareError("downstream entries require an id")
        cid = spec["id"]
        checkout, actual_sha = prepare_checkout(
            spec, output_dir, (local_sources or {}).get(cid)
        )
        configurations = spec.get("configurations")
        if not isinstance(configurations, list) or not configurations:
            raise PrepareError("downstream {} requires configurations".format(cid))
        consumers.append(
            {
                "id": cid,
                "repository": spec.get("repository") or spec.get("path"),
                "root": spec.get("root", "."),
                "sha": actual_sha,
                "checkout": "consumers/{}".format(cid),
                "manifest": spec.get("manifest", "Cargo.toml"),
                "configurations": configurations,
                "checkout_path": checkout,
            }
        )
        for optional in ("published", "published_probe", "lock", "skip_reason"):
            if optional in spec:
                consumers[-1][optional] = copy.deepcopy(spec[optional])
    registry_packages = list(pins.get("registry_packages") or [])
    if not registry_packages:
        raise PrepareError("pins file requires registry_packages")
    for entry in consumers:
        published = entry.get("published")
        probe = entry.get("published_probe")
        if isinstance(published, dict) and published.get("package"):
            registry_packages.append(published["package"])
        elif isinstance(published, str):
            registry_packages.append(published)
        if isinstance(probe, dict):
            if probe.get("package"):
                registry_packages.append(probe["package"])
            for extra in probe.get("extra_dependencies", []):
                if isinstance(extra, dict) and extra.get("package"):
                    registry_packages.append(extra["package"])
    inventory_source = pins.get("inventory")
    if not inventory_source:
        raise PrepareError("pins file requires inventory")
    inventory_path = pathlib.Path(inventory_source)
    if not inventory_path.is_absolute():
        inventory_path = (pathlib.Path(pins_path).resolve().parent / inventory_path).resolve()
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    registry = build_registry(registry_packages)
    resolve_published_probe_specs(consumers, registry)
    (output_dir / "registry.json").write_text(
        json.dumps(registry, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "inventory.json").write_text(
        json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    cargo_home = output_dir / "cargo-home"
    if cargo_home.exists():
        shutil.rmtree(cargo_home)
    cargo_home.mkdir(parents=True)
    replacement_targets = collect_replacement_targets(registry, requirements_path)
    prefetch_info = {
        "prefetched_published_probes": [],
        "prefetched_targets": [],
        "prefetch_warnings": [],
    }
    if not skip_cache:
        prefetch_info = prepare_offline_cache(
            consumers,
            cargo_home,
            registry=registry,
            replacement_targets=replacement_targets,
        )
    config_consumers = []
    for entry in consumers:
        item = {k: v for k, v in entry.items() if k != "checkout_path"}
        config_consumers.append(item)
    config = {
        "schema": SCHEMA,
        "registry": "registry.json",
        "inventory": "inventory.json",
        "cargo_home": "cargo-home",
        "consumers": config_consumers,
    }
    for key in ("run_time", "run_url", "requirements", "exceptions"):
        if key in pins:
            config[key] = pins[key]
    (output_dir / "config.json").write_text(
        json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    snapshot = {
        "schema": SCHEMA,
        "downstreams": [
            {
                "id": entry["id"],
                "repository": entry["repository"],
                "sha": entry["sha"],
                "manifest": entry["manifest"],
                "configurations": entry["configurations"],
                "published": entry.get("published"),
                "published_probe": entry.get("published_probe"),
            }
            for entry in consumers
        ],
        "prefetched_published_probes": prefetch_info["prefetched_published_probes"],
        "prefetched_targets": prefetch_info["prefetched_targets"],
        "prefetch_warnings": prefetch_info["prefetch_warnings"],
        "offline_cache_policy": (
            "Offline cache holds consumer locked graphs, configured published probes, "
            "and prefetched replacement targets. Any uncached crate version fails closed "
            "as unknown/missing_cache during offline audit."
        ),
    }
    (output_dir / "snapshot.json").write_text(
        json.dumps(snapshot, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare immutable downstream snapshots for stack audit."
    )
    parser.add_argument("--pins", required=True, help="pinned downstream inputs JSON")
    parser.add_argument("--output-dir", required=True, help="snapshot output directory")
    parser.add_argument(
        "--requirements",
        default=None,
        help="optional reviewed stack/requirements.json whose targets are also prefetched",
    )
    parser.add_argument(
        "--local-repo",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="use a local clone for a downstream id (recorded commit still verified)",
    )
    parser.add_argument(
        "--skip-cargo-fetch",
        action="store_true",
        help="do not prepare the offline Cargo cache",
    )
    args = parser.parse_args(argv)
    local_sources = {}
    for item in args.local_repo:
        if "=" not in item:
            parser.error("--local-repo expects ID=PATH")
        cid, path = item.split("=", 1)
        local_sources[cid] = path
    try:
        prepare(
            pathlib.Path(args.pins).resolve(),
            pathlib.Path(args.output_dir).resolve(),
            local_sources=local_sources,
            skip_cache=args.skip_cargo_fetch,
            requirements_path=(
                pathlib.Path(args.requirements).resolve() if args.requirements else None
            ),
        )
    except PrepareError as exc:
        sys.stderr.write("error: {}\n".format(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
