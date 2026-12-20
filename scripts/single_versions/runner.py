"""Consumer rollout runner for the offline Cargo single-version checker.

Runs the #195 checker offline per supported configuration while enforcing the
#197 rollout contract:
- logs consumer SHA, checker/inventory SHA, Cargo version, canonical inventory
  SHA-256 digest, workspace manifest, target, features and lock digest/status;
- prefetches dependencies separately using the repository's established sources
  when requested, then runs the checker strictly offline (`--locked --offline`);
- keeps tracked `Cargo.lock` files byte-identical (verified by SHA-256 before
  and after);
- handles intentionally untracked (`ephemeral`) locks in a disposable copy of
  the repository and records the generated lock's digest and ephemeral status;
- evaluates reviewed schema-1 waivers with workspace-relative path source
  normalization, UTC expiry checks, exact ID-set matching, visible matched
  waiver reporting and stale-waiver flagging;
- never waives an extra ID, an expired waiver or an exit-2 resolution error.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

from single_versions.checker import (
    SCHEMA,
    CheckError,
    evaluate,
    load_inventory,
    parse_features,
    validate_target,
)
from single_versions.waivers import (
    evaluate_waivers,
    load_waivers,
    normalize_relative_root,
    parse_utc_timestamp,
)

RUNNER_SCHEMA = 1
FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
LOCK_POLICIES = ("tracked", "ephemeral")
MODES = ("reporting", "enforcing")


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_inventory_digest(packages: Sequence[str]) -> str:
    """Compute the canonical inventory digest matching stack/coverage.json."""
    payload = {"schema": SCHEMA, "packages": sorted(set(packages))}
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _run_tool(
    cmd: Sequence[str],
    cwd: str,
    offline: bool = False,
    timeout: int = 600,
) -> Tuple[int, str, str]:
    env = os.environ.copy()
    env["CARGO_TERM_COLOR"] = "never"
    if offline:
        env["CARGO_NET_OFFLINE"] = "true"
    else:
        env.pop("CARGO_NET_OFFLINE", None)
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise CheckError("command timed out: {}".format(" ".join(cmd)))
    except OSError as exc:
        raise CheckError("failed to run {}: {}".format(cmd[0], exc))
    return proc.returncode, proc.stdout, proc.stderr


def _trim_diag(text: str, limit: int = 800) -> str:
    collapsed = " ".join(text.strip().split())
    if len(collapsed) > limit:
        return collapsed[:limit] + "..."
    return collapsed


def detect_cargo_version(cwd: str) -> str:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise CheckError("cargo executable not found on PATH")
    code, out, err = _run_tool([cargo, "--version"], cwd=cwd, offline=True, timeout=30)
    if code != 0:
        raise CheckError("cargo --version failed (exit {}): {}".format(code, _trim_diag(err)))
    version = out.strip()
    if not version:
        raise CheckError("cargo --version produced empty output")
    return version


def detect_host_target(cwd: str) -> str:
    rustc = shutil.which("rustc")
    if rustc is None:
        raise CheckError("rustc executable not found on PATH (needed to resolve host target)")
    code, out, err = _run_tool([rustc, "-vV"], cwd=cwd, offline=True, timeout=30)
    if code != 0:
        raise CheckError("rustc -vV failed (exit {}): {}".format(code, _trim_diag(err)))
    for line in out.splitlines():
        if line.startswith("host:"):
            host = line.split(":", 1)[1].strip()
            return validate_target(host)
    raise CheckError("could not determine host target triple from rustc -vV")


def detect_git_sha(directory: str) -> Optional[str]:
    git = shutil.which("git")
    if git is None or not os.path.isdir(directory):
        return None
    try:
        proc = subprocess.run(
            [git, "-C", directory, "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if FULL_SHA_RE.match(sha) else None


def normalize_configurations(
    raw_configs: Sequence[dict], cwd: str
) -> List[dict]:
    """Validate and normalize a list of isolated check configurations."""
    if not raw_configs:
        raise CheckError("at least one configuration must be provided")
    normalized: List[dict] = []
    seen_ids = set()
    host_target: Optional[str] = None
    for idx, item in enumerate(raw_configs):
        if not isinstance(item, dict):
            raise CheckError("configuration {} must be a JSON object".format(idx))
        allowed = {"id", "target", "default_features", "features"}
        unknown = sorted(set(item.keys()) - allowed)
        if unknown:
            raise CheckError(
                "configuration {} has unknown keys: {}".format(idx, ", ".join(unknown))
            )
        config_id = item.get("id")
        if not isinstance(config_id, str) or not config_id.strip():
            raise CheckError("configuration {} must have a nonempty string 'id'".format(idx))
        config_id = config_id.strip()
        if config_id in seen_ids:
            raise CheckError("duplicate configuration id: {!r}".format(config_id))
        seen_ids.add(config_id)

        raw_target = item.get("target")
        if raw_target is None or raw_target == "" or raw_target == "host":
            if host_target is None:
                host_target = detect_host_target(cwd)
            target = host_target
        elif isinstance(raw_target, str):
            target = validate_target(raw_target.strip())
        else:
            raise CheckError("configuration {} target must be a string".format(idx))

        default_features = item.get("default_features", True)
        if not isinstance(default_features, bool):
            raise CheckError(
                "configuration {} default_features must be a boolean".format(idx)
            )

        raw_features = item.get("features", [])
        if isinstance(raw_features, str):
            features = parse_features(raw_features)
        elif isinstance(raw_features, list):
            if not all(isinstance(f, str) for f in raw_features):
                raise CheckError(
                    "configuration {} features must be strings".format(idx)
                )
            features = parse_features(",".join(raw_features))
        else:
            raise CheckError(
                "configuration {} features must be a list of strings or comma-separated string".format(
                    idx
                )
            )

        normalized.append(
            {
                "id": config_id,
                "target": target,
                "default_features": default_features,
                "features": features,
            }
        )
    return normalized


def _copy_repo_for_ephemeral(repo_root: str, dest: str) -> None:
    repo_root_norm = os.path.abspath(repo_root)

    def _ignore(directory: str, names: Sequence[str]) -> set:
        dir_norm = os.path.abspath(directory)
        ignored = set()
        if ".git" in names:
            ignored.add(".git")
        if dir_norm == repo_root_norm and ".single-version-checker" in names:
            ignored.add(".single-version-checker")
        if "target" in names and (
            dir_norm == repo_root_norm
            or os.path.isfile(os.path.join(dir_norm, "Cargo.toml"))
        ):
            ignored.add("target")
        return ignored

    shutil.copytree(repo_root, dest, ignore=_ignore, symlinks=True)


def _run_cargo_prefetch(manifest_abs: str, cwd: str, locked: bool) -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise CheckError("cargo executable not found on PATH")
    args = [cargo, "fetch"]
    if locked:
        args.append("--locked")
    args.extend(["--manifest-path", manifest_abs])
    code, _, err = _run_tool(args, cwd=cwd, offline=False)
    if code != 0:
        raise CheckError(
            "cargo fetch failed (exit {}): {}".format(code, _trim_diag(err))
        )


def _generate_ephemeral_lock(
    manifest_abs: str, cwd: str, prefetch: bool
) -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise CheckError("cargo executable not found on PATH")
    args = [cargo, "generate-lockfile", "--manifest-path", manifest_abs]
    if not prefetch:
        args.append("--offline")
    code, _, err = _run_tool(args, cwd=cwd, offline=not prefetch)
    if code != 0:
        raise CheckError(
            "cargo generate-lockfile failed (exit {}): {}".format(code, _trim_diag(err))
        )
    if prefetch:
        _run_cargo_prefetch(manifest_abs, cwd=cwd, locked=True)


def run_check(
    repo_root: str,
    repo: str,
    manifest_rel: str,
    inventory_path: str,
    configurations: Sequence[dict],
    lock_policy: str = "tracked",
    mode: str = "enforcing",
    waivers_path: Optional[str] = None,
    consumer_sha: Optional[str] = None,
    checker_sha: Optional[str] = None,
    require_pinned_checker_sha: bool = False,
    prefetch: bool = False,
    now_utc: Optional[datetime] = None,
) -> dict:
    """Run offline single-version checks across all requested configurations."""
    if lock_policy not in LOCK_POLICIES:
        raise CheckError(
            "lock_policy must be one of {}: {!r}".format(LOCK_POLICIES, lock_policy)
        )
    if mode not in MODES:
        raise CheckError("mode must be one of {}: {!r}".format(MODES, mode))

    repo_root_abs = os.path.abspath(repo_root)
    if not os.path.isdir(repo_root_abs):
        raise CheckError("repository root not found: {}".format(repo_root_abs))

    rel_manifest = normalize_relative_root(manifest_rel)
    manifest_abs = os.path.abspath(os.path.join(repo_root_abs, rel_manifest))
    if not os.path.isfile(manifest_abs):
        raise CheckError("manifest path not found: {}".format(manifest_abs))

    rel_dir = os.path.dirname(rel_manifest)
    rel_lock = os.path.join(rel_dir, "Cargo.lock").replace("\\", "/") if rel_dir else "Cargo.lock"

    meta_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    resolved_consumer_sha = (
        consumer_sha.strip() if isinstance(consumer_sha, str) and consumer_sha.strip()
        else detect_git_sha(repo_root_abs) or "unknown"
    )
    resolved_checker_sha = (
        checker_sha.strip() if isinstance(checker_sha, str) and checker_sha.strip()
        else detect_git_sha(meta_root) or "unknown"
    )
    if require_pinned_checker_sha and not FULL_SHA_RE.match(resolved_checker_sha):
        raise CheckError(
            "checker/inventory revision must be pinned to a full 40-character commit SHA, got {!r}".format(
                resolved_checker_sha
            )
        )

    packages = load_inventory(inventory_path)
    inventory_digest = compute_inventory_digest(packages)
    cargo_version = detect_cargo_version(repo_root_abs)
    normalized_configs = normalize_configurations(configurations, cwd=repo_root_abs)

    waivers: List[dict] = []
    if waivers_path:
        waivers = load_waivers(waivers_path)

    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    else:
        if now_utc.tzinfo is None:
            raise CheckError("now_utc must be timezone-aware UTC")
        now_utc = now_utc.astimezone(timezone.utc)

    temp_dir_obj: Optional[tempfile.TemporaryDirectory] = None
    lock_info: Dict[str, object]
    try:
        if lock_policy == "tracked":
            lock_abs = os.path.join(os.path.dirname(manifest_abs), "Cargo.lock")
            if not os.path.isfile(lock_abs):
                raise CheckError(
                    "tracked Cargo.lock not found at {}".format(lock_abs)
                )
            lock_digest_before = sha256_file(lock_abs)
            if prefetch:
                _run_cargo_prefetch(
                    manifest_abs, cwd=os.path.dirname(manifest_abs), locked=True
                )
                if not os.path.isfile(lock_abs) or sha256_file(lock_abs) != lock_digest_before:
                    raise CheckError(
                        "tracked Cargo.lock was modified during dependency prefetch"
                    )
            work_repo_root = repo_root_abs
            work_manifest_abs = manifest_abs
            lock_info = {
                "policy": "tracked",
                "ephemeral": False,
                "path": rel_lock,
                "digest": lock_digest_before,
                "byte_identical": True,
            }
        else:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix="t4a-single-versions-")
            work_repo_root = os.path.join(temp_dir_obj.name, "workspace")
            _copy_repo_for_ephemeral(repo_root_abs, work_repo_root)
            work_manifest_abs = os.path.abspath(
                os.path.join(work_repo_root, rel_manifest)
            )
            work_lock_abs = os.path.join(os.path.dirname(work_manifest_abs), "Cargo.lock")
            if os.path.exists(work_lock_abs):
                os.remove(work_lock_abs)
            _generate_ephemeral_lock(
                work_manifest_abs,
                cwd=os.path.dirname(work_manifest_abs),
                prefetch=prefetch,
            )
            if not os.path.isfile(work_lock_abs):
                raise CheckError(
                    "cargo generate-lockfile did not produce Cargo.lock in disposable copy"
                )
            ephemeral_digest = sha256_file(work_lock_abs)
            lock_info = {
                "policy": "ephemeral",
                "ephemeral": True,
                "path": rel_lock,
                "digest": ephemeral_digest,
                "byte_identical": None,
            }

        config_results: List[dict] = []
        for cfg in normalized_configs:
            try:
                raw_result = evaluate(
                    manifest_path=work_manifest_abs,
                    inventory_packages=packages,
                    target=cfg["target"],
                    features=cfg["features"],
                    default_features=cfg["default_features"],
                )
            except CheckError as exc:
                config_results.append(
                    {
                        "id": cfg["id"],
                        "target": cfg["target"],
                        "default_features": cfg["default_features"],
                        "features": cfg["features"],
                        "status": "error",
                        "enforcing_exit_code": 2,
                        "checked": [],
                        "duplicates": [],
                        "waived_duplicates": [],
                        "unwaived_duplicates": [],
                        "matched_waivers": [],
                        "mismatched_waivers": [],
                        "expired_waivers": [],
                        "stale_waivers": [],
                        "errors": [str(exc)],
                    }
                )
                continue

            waiver_eval = evaluate_waivers(
                repo=repo,
                root=rel_manifest,
                configuration=cfg["id"],
                duplicates=raw_result["duplicates"],
                waivers=waivers,
                now_utc=now_utc,
                repo_root=work_repo_root,
            )

            if waiver_eval["unwaived_duplicates"]:
                cfg_status = "duplicate"
                cfg_exit = 1
            elif waiver_eval["expired_waivers"]:
                cfg_status = "expired-waiver"
                cfg_exit = 1
            elif waiver_eval["matched_waivers"]:
                cfg_status = "waived"
                cfg_exit = 0
            else:
                cfg_status = "clean"
                cfg_exit = 0

            config_results.append(
                {
                    "id": cfg["id"],
                    "target": cfg["target"],
                    "default_features": cfg["default_features"],
                    "features": cfg["features"],
                    "status": cfg_status,
                    "enforcing_exit_code": cfg_exit,
                    "checked": raw_result["checked"],
                    "duplicates": waiver_eval["duplicates"],
                    "waived_duplicates": waiver_eval["waived_duplicates"],
                    "unwaived_duplicates": waiver_eval["unwaived_duplicates"],
                    "matched_waivers": waiver_eval["matched_waivers"],
                    "mismatched_waivers": waiver_eval["mismatched_waivers"],
                    "expired_waivers": waiver_eval["expired_waivers"],
                    "stale_waivers": waiver_eval["stale_waivers"],
                    "errors": [],
                }
            )

        if lock_policy == "tracked":
            lock_abs = os.path.join(os.path.dirname(manifest_abs), "Cargo.lock")
            if not os.path.isfile(lock_abs) or sha256_file(lock_abs) != lock_info["digest"]:
                raise CheckError(
                    "tracked Cargo.lock was modified while running offline check"
                )
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()

    if any(item["enforcing_exit_code"] == 2 for item in config_results):
        overall_exit = 2
        overall_status = "error"
    elif any(item["unwaived_duplicates"] for item in config_results):
        overall_exit = 1
        overall_status = "duplicate"
    elif any(item["expired_waivers"] for item in config_results):
        overall_exit = 1
        overall_status = "expired-waiver"
    elif any(item["matched_waivers"] for item in config_results):
        overall_exit = 0
        overall_status = "waived"
    else:
        overall_exit = 0
        overall_status = "clean"

    return {
        "schema": RUNNER_SCHEMA,
        "mode": mode,
        "status": overall_status,
        "enforcing_exit_code": overall_exit,
        "clean": overall_exit == 0,
        "repo": repo,
        "manifest_path": rel_manifest,
        "consumer_sha": resolved_consumer_sha,
        "checker_sha": resolved_checker_sha,
        "cargo_version": cargo_version,
        "inventory_path": os.path.abspath(inventory_path),
        "inventory_digest": inventory_digest,
        "waivers_path": os.path.abspath(waivers_path) if waivers_path else None,
        "evaluated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lock": lock_info,
        "configurations": config_results,
        "errors": [],
    }


def runner_error_result(
    repo: str,
    manifest_rel: str,
    mode: str,
    lock_policy: str,
    consumer_sha: Optional[str],
    checker_sha: Optional[str],
    inventory_path: Optional[str],
    message: str,
    now_utc: Optional[datetime] = None,
) -> dict:
    ts = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return {
        "schema": RUNNER_SCHEMA,
        "mode": mode,
        "status": "error",
        "enforcing_exit_code": 2,
        "clean": False,
        "repo": repo,
        "manifest_path": manifest_rel,
        "consumer_sha": consumer_sha or "unknown",
        "checker_sha": checker_sha or "unknown",
        "cargo_version": None,
        "inventory_path": os.path.abspath(inventory_path) if inventory_path else None,
        "inventory_digest": None,
        "waivers_path": None,
        "evaluated_at_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lock": {
            "policy": lock_policy,
            "ephemeral": lock_policy == "ephemeral",
            "path": None,
            "digest": None,
            "byte_identical": None,
        },
        "configurations": [],
        "errors": [message],
    }


def render_markdown(report: dict) -> str:
    lock = report.get("lock") or {}
    lines = [
        "# Single-version check report",
        "",
        "- Status: `{}` (mode: `{}`, enforcing exit: `{}`)".format(
            report["status"], report["mode"], report["enforcing_exit_code"]
        ),
        "- Repository: `{}`".format(report["repo"]),
        "- Workspace manifest: `{}`".format(report["manifest_path"]),
        "- Consumer SHA: `{}`".format(report["consumer_sha"]),
        "- Checker/inventory SHA: `{}`".format(report["checker_sha"]),
        "- Cargo version: `{}`".format(report.get("cargo_version") or "unknown"),
        "- Inventory digest: `{}`".format(report.get("inventory_digest") or "unknown"),
        "- Lock policy: `{}` (ephemeral: `{}`, digest: `{}`)".format(
            lock.get("policy"),
            "true" if lock.get("ephemeral") else "false",
            lock.get("digest") or "none",
        ),
        "- Evaluated at (UTC): `{}`".format(report.get("evaluated_at_utc")),
        "",
    ]

    if report.get("errors"):
        lines.append("## Top-level errors")
        lines.append("")
        for err in report["errors"]:
            lines.append("- {}".format(err))
        lines.append("")

    if report.get("configurations"):
        lines.append("## Configurations")
        lines.append("")
        lines.append(
            "| Config | Target | Default features | Features | Status | Enforcing exit | Unwaived splits | Matched waivers | Expired | Stale |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for cfg in report["configurations"]:
            feats = ",".join(cfg["features"]) if cfg["features"] else "(none)"
            lines.append(
                "| `{}` | `{}` | `{}` | `{}` | `{}` | `{}` | {} | {} | {} | {} |".format(
                    cfg["id"],
                    cfg["target"],
                    "true" if cfg["default_features"] else "false",
                    feats,
                    cfg["status"],
                    cfg["enforcing_exit_code"],
                    len(cfg["unwaived_duplicates"]),
                    len(cfg["matched_waivers"]),
                    len(cfg["expired_waivers"]),
                    len(cfg["stale_waivers"]),
                )
            )
        lines.append("")

        for cfg in report["configurations"]:
            has_details = (
                cfg["unwaived_duplicates"]
                or cfg["matched_waivers"]
                or cfg["mismatched_waivers"]
                or cfg["expired_waivers"]
                or cfg["stale_waivers"]
                or cfg["errors"]
            )
            if not has_details:
                continue
            lines.append("### Configuration `{}` (`{}`)".format(cfg["id"], cfg["target"]))
            lines.append("")
            for err in cfg["errors"]:
                lines.append("- Error (exit 2, inconclusive): {}".format(err))
            for dup in cfg["unwaived_duplicates"]:
                lines.append("- Unwaived duplicate: `{}`".format(dup["name"]))
                for inst in dup["instances"]:
                    reqs = ", ".join(inst["requirements"]) if inst["requirements"] else "(root)"
                    lines.append(
                        "  - `{}@{}` (`{}`) via `{}` [req: `{}`]".format(
                            dup["name"],
                            inst["version"],
                            inst["normalized_source"],
                            " -> ".join(inst["path"]),
                            reqs,
                        )
                    )
            for item in cfg["matched_waivers"]:
                waiver = item["waiver"]
                lines.append(
                    "- Matched waiver (temporary grandfather): `{}` (owner `{}`, expires `{}`, tracking {})".format(
                        waiver["name"],
                        waiver["owner"],
                        waiver["expires_at"],
                        waiver["tracking_url"],
                    )
                )
            for item in cfg["mismatched_waivers"]:
                waiver = item["waiver"]
                lines.append(
                    "- Mismatched/broadened waiver rejected: `{}` (extra={}, missing={})".format(
                        waiver["name"],
                        item["extra_instances"],
                        item["missing_instances"],
                    )
                )
            for item in cfg["expired_waivers"]:
                waiver = item["waiver"]
                lines.append(
                    "- Expired waiver rejected: `{}` (expired `{}`, still_present=`{}`)".format(
                        waiver["name"],
                        waiver["expires_at"],
                        "true" if item["still_present"] else "false",
                    )
                )
            for item in cfg["stale_waivers"]:
                waiver = item["waiver"]
                lines.append(
                    "- Stale waiver flagged for deletion: `{}` (delete condition: {})".format(
                        waiver["name"], waiver["deletion_condition"]
                    )
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_text(report: dict) -> str:
    lock = report.get("lock") or {}
    lines = [
        "status: {}".format(report["status"]),
        "mode: {}".format(report["mode"]),
        "enforcing_exit_code: {}".format(report["enforcing_exit_code"]),
        "repo: {}".format(report["repo"]),
        "workspace: {}".format(report["manifest_path"]),
        "consumer_sha: {}".format(report["consumer_sha"]),
        "checker_sha: {}".format(report["checker_sha"]),
        "cargo_version: {}".format(report.get("cargo_version") or "unknown"),
        "inventory_digest: {}".format(report.get("inventory_digest") or "unknown"),
        "lock_policy: {}".format(lock.get("policy")),
        "lock_ephemeral: {}".format("true" if lock.get("ephemeral") else "false"),
        "lock_digest: {}".format(lock.get("digest") or "none"),
    ]
    for err in report.get("errors", []):
        lines.append("error: {}".format(err))
    for cfg in report.get("configurations", []):
        feats = ",".join(cfg["features"]) if cfg["features"] else "(none)"
        lines.append(
            "config: {} target={} default_features={} features={} status={} enforcing_exit={}".format(
                cfg["id"],
                cfg["target"],
                "true" if cfg["default_features"] else "false",
                feats,
                cfg["status"],
                cfg["enforcing_exit_code"],
            )
        )
        for err in cfg["errors"]:
            lines.append("  error: {}".format(err))
        for dup in cfg["unwaived_duplicates"]:
            lines.append("  unwaived_duplicate: {}".format(dup["name"]))
            for inst in dup["instances"]:
                reqs = ", ".join(inst["requirements"]) if inst["requirements"] else "(root)"
                lines.append(
                    "    instance: {} {} ({}) path={} req={}".format(
                        dup["name"],
                        inst["version"],
                        inst["normalized_source"],
                        " -> ".join(inst["path"]),
                        reqs,
                    )
                )
        for item in cfg["matched_waivers"]:
            waiver = item["waiver"]
            lines.append(
                "  matched_waiver: {} owner={} expires={} tracking={}".format(
                    waiver["name"],
                    waiver["owner"],
                    waiver["expires_at"],
                    waiver["tracking_url"],
                )
            )
        for item in cfg["mismatched_waivers"]:
            waiver = item["waiver"]
            lines.append(
                "  mismatched_waiver: {} extra={} missing={}".format(
                    waiver["name"],
                    item["extra_instances"],
                    item["missing_instances"],
                )
            )
        for item in cfg["expired_waivers"]:
            waiver = item["waiver"]
            lines.append(
                "  expired_waiver: {} expires={} still_present={}".format(
                    waiver["name"],
                    waiver["expires_at"],
                    "true" if item["still_present"] else "false",
                )
            )
        for item in cfg["stale_waivers"]:
            waiver = item["waiver"]
            lines.append(
                "  stale_waiver (delete): {} condition={}".format(
                    waiver["name"], waiver["deletion_condition"]
                )
            )
    return "\n".join(lines) + "\n"
