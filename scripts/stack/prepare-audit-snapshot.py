#!/usr/bin/env python3
"""Prepare immutable downstream snapshots for the stack migration audit (#198).

Fetches the pinned downstream repositories at concrete commits, freezes their
working trees as immutable per-run checkouts (the audit still copies them to
disposable directories), builds a crates.io registry snapshot for the managed
packages and prepares an offline Cargo cache with ``cargo fetch --locked``.

The audit itself stays read-only and offline; only this preparation step uses
the network and Cargo's fetch operation.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

SCHEMA = 1
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")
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


def build_registry(packages):
    package_set = set(packages)
    raw = {}
    for name in packages:
        if not NAME_RE.match(name):
            raise PrepareError("invalid registry package name: {!r}".format(name))
        raw[name] = fetch_index_entries(name)
    crates = {}
    for name in packages:
        versions = []
        for entry in raw.get(name, []):
            version = entry.get("vers")
            if not isinstance(version, str) or not version:
                continue
            requirements = {}
            for dep in entry.get("deps", []):
                if not isinstance(dep, dict):
                    continue
                if dep.get("kind", "normal") != "normal":
                    continue
                package = dep.get("package") or dep.get("name")
                if package not in package_set:
                    continue
                alias = dep.get("name") or package
                requirements[alias] = {
                    "package": package,
                    "req": dep.get("req", "*"),
                    "features": list(dep.get("features", [])),
                    "default_features": bool(dep.get("default_features", True)),
                }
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


def prepare_offline_cache(consumers, cargo_home):
    cargo = shutil.which("cargo")
    if cargo is None:
        raise PrepareError("cargo executable not found on PATH")
    env = os.environ.copy()
    env["CARGO_HOME"] = str(cargo_home)
    env["CARGO_TERM_COLOR"] = "never"
    env.pop("CARGO_NET_OFFLINE", None)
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


def prepare(pins_path, output_dir, local_sources=None, skip_cache=False):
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
                consumers[-1][optional] = spec[optional]
    registry_packages = pins.get("registry_packages")
    if not isinstance(registry_packages, list) or not registry_packages:
        raise PrepareError("pins file requires registry_packages")
    inventory_source = pins.get("inventory")
    if not inventory_source:
        raise PrepareError("pins file requires inventory")
    inventory_path = pathlib.Path(inventory_source)
    if not inventory_path.is_absolute():
        inventory_path = (pathlib.Path(pins_path).resolve().parent / inventory_path).resolve()
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    (output_dir / "registry.json").write_text(
        json.dumps(build_registry(registry_packages), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "inventory.json").write_text(
        json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    cargo_home = output_dir / "cargo-home"
    if cargo_home.exists():
        shutil.rmtree(cargo_home)
    cargo_home.mkdir(parents=True)
    if not skip_cache:
        prepare_offline_cache(consumers, cargo_home)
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
            }
            for entry in consumers
        ],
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
        )
    except PrepareError as exc:
        sys.stderr.write("error: {}\n".format(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
