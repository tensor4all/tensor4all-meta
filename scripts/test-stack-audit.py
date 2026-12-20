#!/usr/bin/env python3
"""Offline tests for the read-only stack migration audit (#198).

Run with ``python3 scripts/test-stack-audit.py``.  Uses only the Python
standard library, checked-in fake-registry/fake-work-tree fixtures and local
Cargo invocations with an empty temporary CARGO_HOME.  No network or GitHub
access is used.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
FIXTURES = SCRIPTS / "fixtures" / "stack" / "audit"
SCRIPT = SCRIPTS / "stack" / "audit.py"
PREPARE_SCRIPT = SCRIPTS / "stack" / "prepare-audit-snapshot.py"
CHECKER = SCRIPTS / "check-single-versions.py"
INVENTORY = FIXTURES / "inventory.json"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

spec = importlib.util.spec_from_file_location("stack_audit_module", SCRIPT)
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)

prep_spec = importlib.util.spec_from_file_location("stack_prepare_module", PREPARE_SCRIPT)
prepare_module = importlib.util.module_from_spec(prep_spec)
prep_spec.loader.exec_module(prepare_module)


def add_deterministic_local_crate(
    reg_dir: pathlib.Path,
    name: str,
    version: str,
    deps=None,
    features=None,
    yanked: bool = False,
) -> str:
    """Write a deterministic .crate archive and Cargo local-registry index entry."""
    prefix = "{}-{}".format(name, version)
    lines = [
        "[package]",
        "name = {}".format(json.dumps(name)),
        "version = {}".format(json.dumps(version)),
        'edition = "2021"',
        "",
    ]
    if features:
        lines.append("[features]")
        for feat in sorted(features):
            vals = features[feat]
            if not isinstance(vals, list):
                vals = [str(vals)]
            lines.append("{} = {}".format(json.dumps(feat), json.dumps(vals)))
        lines.append("")
    normal_deps = [d for d in (deps or []) if not d.get("target")]
    target_groups = {}
    for d in deps or []:
        if d.get("target"):
            target_groups.setdefault(d["target"], []).append(d)
    if normal_deps:
        lines.append("[dependencies]")
        for d in sorted(normal_deps, key=lambda x: (x["alias"], x["package"])):
            parts = [
                "package = {}".format(json.dumps(d["package"])),
                "version = {}".format(json.dumps(d["req"])),
            ]
            if d.get("features"):
                parts.append("features = {}".format(json.dumps(sorted(set(d["features"])))))
            if not d.get("default_features", True):
                parts.append("default-features = false")
            if d.get("optional"):
                parts.append("optional = true")
            lines.append("{} = {{ {} }}".format(json.dumps(d["alias"]), ", ".join(parts)))
        lines.append("")
    for target_cfg in sorted(target_groups):
        lines.append("[target.{}.dependencies]".format(json.dumps(target_cfg)))
        for d in sorted(target_groups[target_cfg], key=lambda x: (x["alias"], x["package"])):
            parts = [
                "package = {}".format(json.dumps(d["package"])),
                "version = {}".format(json.dumps(d["req"])),
            ]
            if d.get("features"):
                parts.append("features = {}".format(json.dumps(sorted(set(d["features"])))))
            if not d.get("default_features", True):
                parts.append("default-features = false")
            if d.get("optional"):
                parts.append("optional = true")
            lines.append("{} = {{ {} }}".format(json.dumps(d["alias"]), ", ".join(parts)))
        lines.append("")
    cargo_toml = ("\n".join(lines) + "\n").encode("utf-8")
    lib_rs = b"pub fn f() {}\n"
    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for rel, data in [
            ("{}/Cargo.toml".format(prefix), cargo_toml),
            ("{}/src/lib.rs".format(prefix), lib_rs),
        ]:
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, mtime=0) as gz:
        gz.write(raw_tar.getvalue())
    crate_bytes = gz_buf.getvalue()
    cksum = hashlib.sha256(crate_bytes).hexdigest()
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / "{}.crate".format(prefix)).write_bytes(crate_bytes)
    if len(name) == 1:
        idx_path = reg_dir / "index" / "1" / name
    elif len(name) == 2:
        idx_path = reg_dir / "index" / "2" / name
    elif len(name) == 3:
        idx_path = reg_dir / "index" / "3" / name[0] / name
    else:
        idx_path = reg_dir / "index" / name[:2] / name[2:4] / name
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    idx_deps = []
    for d in sorted(deps or [], key=lambda x: (x["alias"], x["package"], x.get("target") or "")):
        idx_deps.append(
            {
                "name": d["alias"],
                "package": d["package"] if d["package"] != d["alias"] else None,
                "req": d["req"],
                "features": sorted(set(d.get("features", []))),
                "optional": bool(d.get("optional", False)),
                "default_features": bool(d.get("default_features", True)),
                "target": d.get("target"),
                "kind": d.get("kind", "normal"),
            }
        )
    entry = {
        "name": name,
        "vers": version,
        "deps": idx_deps,
        "cksum": cksum,
        "features": features or {},
        "yanked": bool(yanked),
    }
    with open(idx_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return cksum


def build_local_registry_cargo_home(
    registry_path: pathlib.Path, work_dir: pathlib.Path
) -> pathlib.Path:
    """Materialize a real offline Cargo local-registry + CARGO_HOME from registry.json."""
    reg_doc = audit_module.load_registry(registry_path)
    reg_dir = work_dir / "local-reg"
    cargo_home = work_dir / "cargo-home"
    if reg_dir.exists():
        shutil.rmtree(reg_dir)
    if cargo_home.exists():
        shutil.rmtree(cargo_home)
    reg_dir.mkdir(parents=True)
    cargo_home.mkdir(parents=True)
    for name in sorted(reg_doc["crates"]):
        crate = reg_doc["crates"][name]
        for ver in sorted(crate["versions"], key=lambda v: audit_module.parse_semver(v["version"])):
            add_deterministic_local_crate(
                reg_dir,
                name,
                ver["version"],
                deps=ver["dependencies"],
                features=ver.get("features", {}),
                yanked=ver.get("yanked", False),
            )
    (cargo_home / "config.toml").write_text(
        '[source.crates-io]\nreplace-with = "local-reg"\n\n'
        '[source.local-reg]\nlocal-registry = {}\n'.format(json.dumps(str(reg_dir))),
        encoding="utf-8",
    )
    return cargo_home


def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def fixture_config(name):
    return read_json(FIXTURES / name)


def digest_consumer_tree(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(path))
        if "/target/" in "/" + rel + "/":
            continue
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


class AuditCase(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.tmp = pathlib.Path(self.tempdir.name)
        self._checkouts = {}
        self._cargo_homes = {}
        self._config_counter = 0

    def _git(self, cwd, *args, env=None):
        proc = subprocess.run(
            ["git", "-C", str(cwd)] + list(args),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=True,
        )
        return proc.stdout.strip()

    def prepare_checkout(self, source):
        """Return an immutable git checkout copy and its HEAD commit."""
        source = pathlib.Path(source).resolve()
        if (source / ".git").exists():
            return source, self._git(source, "rev-parse", "HEAD")
        if source in self._checkouts:
            dest = self._checkouts[source][0]
            sha = self._git(dest, "rev-parse", "HEAD")
            self._checkouts[source] = (dest, sha)
            return dest, sha
        dest = self.tmp / "git-checkouts" / source.name
        if not dest.exists():
            shutil.copytree(
                source, dest, symlinks=True,
                ignore=shutil.ignore_patterns(".git", "target"),
            )
            env = os.environ.copy()
            env.update(
                {
                    "GIT_AUTHOR_NAME": "fixture",
                    "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                    "GIT_COMMITTER_NAME": "fixture",
                    "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
                    "GIT_AUTHOR_DATE": "2026-12-20T00:00:00Z",
                    "GIT_COMMITTER_DATE": "2026-12-20T00:00:00Z",
                }
            )
            self._git(dest, "init", "-q", env=env)
            self._git(dest, "add", "-A", env=env)
            self._git(dest, "commit", "-q", "-m", "fixture snapshot", env=env)
        sha = self._git(dest, "rev-parse", "HEAD")
        self._checkouts[source] = (dest, sha)
        return dest, sha

    def prepared_sha(self, fixture_name):
        return self.prepare_checkout(FIXTURES / fixture_name)[1]

    def prepare_config(self, config):
        raw = read_json(config)
        base = pathlib.Path(config).resolve().parent
        for field in (
            "registry", "inventory", "checker", "requirements", "exceptions",
            "prior_results", "cargo_home",
        ):
            value = raw.get(field)
            if isinstance(value, str) and not pathlib.Path(value).is_absolute():
                raw[field] = str((base / value).resolve())
        for consumer in raw.get("consumers", []):
            checkout = consumer.get("checkout")
            if not checkout:
                continue
            path = pathlib.Path(checkout)
            if not path.is_absolute():
                path = (base / checkout).resolve()
            dest, sha = self.prepare_checkout(path)
            if not (path / ".git").exists():
                consumer["checkout"] = str(dest)
                consumer["sha"] = sha
            else:
                consumer["checkout"] = str(path)
        if not raw.get("cargo_home") and raw.get("registry"):
            reg_key = str(pathlib.Path(raw["registry"]).resolve())
            if reg_key not in self._cargo_homes:
                reg_work = self.tmp / "reg-home-{}".format(len(self._cargo_homes) + 1)
                self._cargo_homes[reg_key] = build_local_registry_cargo_home(
                    pathlib.Path(reg_key), reg_work
                )
            raw["cargo_home"] = str(self._cargo_homes[reg_key])
        self._config_counter += 1
        out = self.tmp / "prepared-config-{}.json".format(self._config_counter)
        out.write_text(json.dumps(raw, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return out

    def run_cli(self, config, extra=(), expect=None, format="json"):
        env = os.environ.copy()
        prepared = self.prepare_config(config)
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--config",
            str(prepared),
            "--format",
            format,
        ] + list(extra)
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=180,
        )
        if expect is not None:
            self.assertEqual(
                proc.returncode,
                expect,
                "stdout:\n{}\nstderr:\n{}".format(proc.stdout, proc.stderr),
            )
        if format == "json":
            return proc, json.loads(proc.stdout)
        return proc, proc.stdout

    def decisions(self, report, reason=None, status=None):
        result = []
        for dec in report["decisions"]:
            if reason is not None and dec["reason_code"] != reason:
                continue
            if status is not None and dec["status"] != status:
                continue
            result.append(dec)
        return result

    def write_config(self, name, value):
        path = self.tmp / name
        path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return path

    def abspath_fixture_config(self, fixture_name):
        raw = fixture_config(fixture_name)
        raw["registry"] = str((FIXTURES / raw["registry"]).resolve())
        raw["inventory"] = str((FIXTURES / raw["inventory"]).resolve())
        if raw.get("requirements"):
            raw["requirements"] = str((FIXTURES / raw["requirements"]).resolve())
        if raw.get("exceptions"):
            raw["exceptions"] = str((FIXTURES / raw["exceptions"]).resolve())
        for consumer in raw["consumers"]:
            consumer["checkout"] = str((FIXTURES / consumer["checkout"]).resolve())
        return raw


class Replay195Tests(AuditCase):
    def test_clean_06_baseline_is_quiet(self):
        proc, report = self.run_cli(FIXTURES / "config-195-clean.json", expect=0)
        self.assertEqual(report["schema"], 1)
        self.assertEqual(report["kind"], "stack-audit")
        self.assertTrue(report["complete"])
        self.assertEqual(report["visibility"], "public")
        self.assertEqual(report["run"]["trigger"], "manual")
        self.assertTrue(self.decisions(report, reason="clean_locked_graph", status="clean"))
        actionable = [
            d for d in report["decisions"]
            if d["status"] in ("actionable", "unknown")
        ]
        self.assertEqual(actionable, [])
        # Registry-only newer versions are reported, never made actionable.
        self.assertTrue(
            all(d["status"] == "report-only" for d in report["decisions"]
                if d["reason_code"] != "clean_locked_graph")
        )

    def test_hypothetical_074_only_change_splits_and_stays_quiet(self):
        _, report = self.run_cli(FIXTURES / "config-195-clean.json", expect=0)
        hypothetical = self.decisions(
            report,
            reason="single_package_hypothetical_split",
            status="report-only",
        )
        threadteam = [d for d in hypothetical if d["managed_name"] == "threadteam"]
        self.assertEqual(len(threadteam), 1)
        split_names = threadteam[0]["evidence"]["split_names"]
        self.assertIn("threadteam", split_names)
        self.assertIn("0.6.1", threadteam[0]["evidence"]["selected"]["threadteam"])
        self.assertIn("0.7.4", threadteam[0]["evidence"]["selected"]["threadteam"])
        self.assertEqual(threadteam[0]["next_action"], "informational only; no mandatory rule applies")

    def test_overdue_required_migration_proposes_coordinated_update(self):
        _, report = self.run_cli(FIXTURES / "config-195-overdue.json", expect=0)
        found = self.decisions(report, reason="mandatory_minimum_missed", status="actionable")
        self.assertEqual(len(found), 1)
        dec = found[0]
        self.assertEqual(dec["managed_name"], "threadteam")
        self.assertEqual(dec["policy_id"], "REQ-198-001")
        self.assertEqual(
            dec["proposed_version_set"],
            {
                "colmat": ["0.37.0"],
                "cpueinsum": ["0.21.0"],
                "strided": ["0.19.0"],
                "tcontract-exec": ["0.18.0"],
                "threadteam": ["0.7.4"],
                "tlinalg": ["0.17.0"],
            },
        )
        # Yanked colmat 0.37.2 and prerelease threadteam 0.8.0-rc.1 are skipped.
        self.assertNotIn("0.8.0-rc.1", dec["proposed_version_set"]["threadteam"])
        self.assertNotIn("0.37.2", dec["proposed_version_set"]["colmat"])
        self.assertEqual(dec["verification_level"], "resolver+checker")
        self.assertEqual(dec["evidence"]["checker"]["status"], "clean")
        self.assertEqual(len(dec["evidence"]["edits"]), 6)
        self.assertEqual(dec["evidence"]["edits"]["threadteam"], "=0.7.4")
        self.assertIn("Cargo.lock", dec["evidence"]["lock_diff"])
        self.assertLessEqual(dec["evidence"]["search"]["attempts"], 20)
        self.assertFalse(dec["evidence"]["search"]["exhausted"])
        targeted = dec["evidence"]["targeted_lock_update"]
        self.assertEqual(targeted["method"], "cargo-update-offline")
        self.assertEqual(targeted["command"], "cargo update --offline -p threadteam")
        self.assertTrue(targeted["disposable_copy"])
        self.assertTrue(targeted["resolved"])
        self.assertTrue(targeted["validated"])
        self.assertEqual(targeted["checker_status"], "clean")
        self.assertFalse(targeted["satisfies_target"])

    def test_current_split_alerts_immediately(self):
        _, report = self.run_cli(FIXTURES / "config-split.json", expect=0)
        found = self.decisions(report, reason="confirmed_split", status="actionable")
        self.assertEqual(len(found), 1)
        dec = found[0]
        self.assertEqual(dec["managed_name"], "threadteam")
        self.assertEqual(len(dec["canonical_ids"]), 2)
        self.assertTrue(any("threadteam@0.6.1" in i for i in dec["canonical_ids"]))
        self.assertTrue(any("threadteam@0.7.4" in i for i in dec["canonical_ids"]))
        self.assertEqual(len(dec["constraint_paths"]), 2)
        self.assertTrue(
            any(len(path) == 3 and "colmat-0.36.0" in path[1] for path in dec["constraint_paths"])
        )
        self.assertFalse(dec["evidence"]["source_only"])
        self.assertEqual(dec["baseline"]["kind"], "git")
        self.assertEqual(dec["baseline"]["value"], self.prepared_sha("consumer-split"))

    def test_missing_parent_names_blocking_requirement(self):
        _, report = self.run_cli(FIXTURES / "config-195-missing-parent.json", expect=0)
        found = self.decisions(report, reason="missing_parent", status="actionable")
        self.assertEqual(len(found), 1)
        dec = found[0]
        self.assertEqual(dec["managed_name"], "threadteam")
        self.assertEqual(dec["evidence"]["blocking_edge"], "colmat@0.36.0 -> threadteam")
        self.assertEqual(dec["evidence"]["published_version"], "colmat@0.36.0")
        self.assertIn("publish colmat", dec["evidence"]["next_prerequisite"])
        self.assertIn("threadteam", dec["evidence"]["next_prerequisite"])
        self.assertTrue(dec["constraint_paths"])
        self.assertIn("threadteam@0.6.1", dec["constraint_paths"][0])


class PolicyAndReportingTests(AuditCase):
    def test_compatible_newer_version_is_report_only(self):
        _, report = self.run_cli(FIXTURES / "config-compatible.json", expect=0)
        found = self.decisions(report, reason="compatible_newer_version", status="report-only")
        self.assertEqual(len(found), 1)
        dec = found[0]
        self.assertEqual(dec["managed_name"], "tlinalg")
        self.assertEqual(dec["evidence"]["current_version"], "0.17.0")
        self.assertEqual(dec["evidence"]["newer_version"], "0.17.1")
        self.assertEqual(dec["proposed_version_set"]["tlinalg"], ["0.17.1"])
        self.assertEqual(dec["next_action"], "informational only; no mandatory rule applies")
        self.assertFalse(self.decisions(report, status="actionable"))

    def test_mandatory_numerical_fix_is_actionable_with_proposed_set(self):
        _, report = self.run_cli(FIXTURES / "config-mandatory.json", expect=0)
        found = self.decisions(report, reason="mandatory_minimum_missed", status="actionable")
        self.assertEqual(len(found), 1)
        dec = found[0]
        self.assertEqual(dec["managed_name"], "tlinalg")
        self.assertEqual(dec["policy_id"], "REQ-198-002")
        self.assertEqual(dec["proposed_version_set"]["tlinalg"], ["0.17.1"])
        self.assertEqual(dec["verification_level"], "resolver+checker")
        self.assertIn("Cargo.lock", dec["evidence"]["lock_diff"])

    def test_migration_without_due_date_is_report_only(self):
        _, report = self.run_cli(FIXTURES / "config-no-due.json", expect=0)
        found = self.decisions(report, reason="migration_without_due_date", status="report-only")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["managed_name"], "threadteam")
        self.assertEqual(found[0]["policy_id"], "REQ-198-004")
        self.assertFalse(self.decisions(report, status="actionable"))

    def test_expired_waiver_is_actionable_and_visible(self):
        _, report = self.run_cli(FIXTURES / "config-expired-waiver.json", expect=0)
        found = self.decisions(report, reason="expired_exception", status="actionable")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["waiver"], "EXC-198-002")
        self.assertEqual(found[0]["evidence"]["exception_state"], "expired")
        self.assertEqual(report["exceptions"][0]["id"], "EXC-198-002")

    def test_valid_waiver_remains_visible_and_non_actionable(self):
        _, report = self.run_cli(FIXTURES / "config-valid-waiver.json", expect=0)
        found = self.decisions(report, reason="waived_split", status="report-only")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["waiver"], "EXC-198-001")
        self.assertEqual(found[0]["verification_level"], "checker")
        self.assertIn("2099-01-01", found[0]["next_action"])
        self.assertEqual(report["exceptions"][0]["id"], "EXC-198-001")
        self.assertFalse(self.decisions(report, status="actionable"))

    def test_stale_published_downstream_despite_clean_main(self):
        _, report = self.run_cli(FIXTURES / "config-stale.json", expect=0)
        self.assertTrue(self.decisions(report, reason="clean_locked_graph", status="clean"))
        found = self.decisions(report, reason="stale_published_downstream", status="actionable")
        self.assertEqual(len(found), 1)
        dec = found[0]
        self.assertEqual(dec["managed_name"], "threadteam")
        self.assertEqual(dec["baseline"], {"kind": "published", "value": "library@0.2.0"})
        self.assertTrue(any(p["kind"] == "published_probe" for p in report["published_probes"]))
        self.assertTrue(
            any(item["kind"] == "published_probe" and item["state"] == "duplicate"
                for item in report["coverage"]["tested"])
        )

    def test_published_probe_waivers_follow_scoped_identity_rules(self):
        _, base = self.run_cli(FIXTURES / "config-stale.json", expect=0)
        stale = self.decisions(
            base, reason="stale_published_downstream", status="actionable"
        )[0]
        ids = stale["canonical_ids"]
        self.assertEqual(len(ids), 2)

        def run_with_exception(exc):
            raw = self.abspath_fixture_config("config-stale.json")
            exc_path = self.tmp / "{}.json".format(exc["id"])
            exc_path.write_text(
                json.dumps({"schema": 1, "exceptions": [exc]}), encoding="utf-8"
            )
            raw["exceptions"] = str(exc_path)
            config_path = self.write_config("stale-{}.json".format(exc["id"]), raw)
            return self.run_cli(config_path, expect=0)[1]

        def exception(eid, expiry, exc_ids):
            return {
                "id": eid,
                "consumer": "stale",
                "root": ".",
                "configuration": "default",
                "managed_name": "threadteam",
                "ids": exc_ids,
                "owner": "tensor4all",
                "reason": "temporary migration",
                "tracking": "https://example.invalid/198",
                "expiry": expiry,
                "removal_condition": "remove after coordinated update",
            }

        valid = run_with_exception(exception("EXC-PUB-VALID", "2099-01-01T00:00:00Z", ids))
        waived = self.decisions(valid, reason="waived_split", status="report-only")
        self.assertEqual(len(waived), 1)
        self.assertEqual(waived[0]["waiver"], "EXC-PUB-VALID")
        self.assertEqual(waived[0]["evidence"]["published_probe"], "library@0.2.0")
        self.assertFalse(self.decisions(valid, status="actionable"))

        expired = run_with_exception(exception("EXC-PUB-EXPIRED", "2020-01-01T00:00:00Z", ids))
        expired_dec = self.decisions(expired, reason="expired_exception", status="actionable")
        self.assertEqual(len(expired_dec), 1)
        self.assertEqual(expired_dec[0]["waiver"], "EXC-PUB-EXPIRED")
        self.assertEqual(expired_dec[0]["evidence"]["exception_state"], "expired")
        self.assertFalse(self.decisions(expired, reason="waived_split"))

        mismatched = run_with_exception(
            exception("EXC-PUB-MISMATCH", "2099-01-01T00:00:00Z", ["other-a", "other-b"])
        )
        still = self.decisions(
            mismatched, reason="stale_published_downstream", status="actionable"
        )
        self.assertEqual(len(still), 1)
        self.assertEqual(still[0]["waiver"], "EXC-PUB-MISMATCH")
        self.assertEqual(still[0]["evidence"]["exception_state"], "broadened")
        self.assertFalse(self.decisions(mismatched, reason="waived_split"))

    def test_source_only_split_uses_prior_197_result_and_checks_reuse_key(self):
        raw = self.abspath_fixture_config("config-split.json")
        consumer = raw["consumers"][0]
        prepared_checkout, prepared_sha = self.prepare_checkout(consumer["checkout"])
        consumer["checkout"] = str(prepared_checkout)
        consumer["sha"] = prepared_sha
        inventory_digest = hashlib.sha256(INVENTORY.read_bytes()).hexdigest()
        lock_digest = hashlib.sha256(
            (FIXTURES / consumer["checkout"] / "Cargo.lock").read_bytes()
        ).hexdigest()
        checker_digest = audit_module.compute_checker_digest(CHECKER)
        cfg = consumer["configurations"][0]
        key = {
            "consumer": "split",
            "consumer_sha": consumer["sha"],
            "root": ".",
            "configuration": {
                "target": cfg["target"],
                "features": sorted(cfg.get("features", [])),
                "default_features": bool(cfg.get("default_features", True)),
            },
            "inventory_digest": inventory_digest,
            "lock_digest": lock_digest,
            "checker_digest": checker_digest,
        }
        result = read_json(FIXTURES / "prior-source-only-result.json")
        prior_path = self.tmp / "prior.json"
        prior_path.write_text(
            json.dumps({"schema": 1, "results": [{"key": key, "result": result}]}),
            encoding="utf-8",
        )
        raw["prior_results"] = str(prior_path)
        config_path = self.write_config("config-source-only.json", raw)
        _, report = self.run_cli(config_path, expect=0)
        found = self.decisions(report, reason="confirmed_source_split", status="actionable")
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["evidence"]["source_only"])
        self.assertTrue(
            any(
                item["kind"] == "locked" and item.get("reused")
                for item in report["coverage"]["tested"]
            )
        )

        # If any required key changes (here the lock digest), the fresh #197
        # result must not be reused; the real scan runs instead.
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        prior["results"][0]["key"]["lock_digest"] = "0" * 64
        prior_path.write_text(json.dumps(prior), encoding="utf-8")
        _, rerun = self.run_cli(config_path, expect=0)
        found2 = self.decisions(rerun, reason="confirmed_split", status="actionable")
        self.assertEqual(len(found2), 1)
        self.assertFalse(found2[0]["evidence"]["source_only"])
        self.assertFalse(
            any(
                item["kind"] == "locked" and item.get("reused")
                for item in rerun["coverage"]["tested"]
            )
        )

    def test_rename_resolution_fafer_to_colmat(self):
        registry = audit_module.load_registry(FIXTURES / "registry.json")
        graph = audit_module.resolve_registry(
            registry,
            [{"alias": "library_renamed", "package": "library-renamed",
              "req": "=0.1.0", "features": [], "default_features": True,
              "source": audit_module.CRATES_IO_SOURCE}],
        )
        self.assertEqual(graph["selected"]["colmat"], ["0.37.0"])
        self.assertEqual(graph["selected"]["threadteam"], ["0.7.4"])
        # Prerelease and yanked candidates are skipped by default.
        self.assertNotIn("0.8.0-rc.1", graph["selected"].get("threadteam", []))


class UnknownAndIncompleteTests(AuditCase):
    def test_repeated_resolution_failure_is_actionable_after_two_reproductions(self):
        _, report = self.run_cli(FIXTURES / "config-resolution-failure.json", expect=0)
        found = self.decisions(report, reason="resolution_failure_confirmed", status="actionable")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["evidence"]["reproductions"], 2)
        self.assertTrue(found[0]["evidence"]["reproduced"])
        self.assertTrue(found[0]["evidence"]["inputs_unchanged"])

    def test_missing_cache_is_unknown_not_a_failure(self):
        proc, report = self.run_cli(FIXTURES / "config-missing-cache.json", expect=1)
        self.assertFalse(report["complete"])
        found = self.decisions(report, reason="missing_cache", status="unknown")
        self.assertEqual(len(found), 1)
        self.assertFalse(self.decisions(report, status="actionable"))
        self.assertTrue(report["coverage"]["untested"])
        self.assertEqual(report["coverage"]["untested"][0]["reason"], "missing_cache")

    def test_partial_scan_is_unknown_and_lists_missing_scope(self):
        proc, report = self.run_cli(FIXTURES / "config-partial.json", expect=1)
        self.assertFalse(report["complete"])
        self.assertEqual(
            report["scopes"]["missing"][0]["reason"], "fixture unsupported platform"
        )
        found = self.decisions(report, reason="partial_scan", status="unknown")
        self.assertEqual(len(found), 1)
        self.assertFalse(found[0]["evidence"]["scan_complete"])

    def test_mismatched_checkout_commit_is_incomplete(self):
        raw = self.abspath_fixture_config("config-split.json")
        checkout, _sha = self.prepare_checkout(raw["consumers"][0]["checkout"])
        raw["consumers"][0]["checkout"] = str(checkout)
        raw["consumers"][0]["sha"] = "0" * 40
        config_path = self.write_config("config-mismatch.json", raw)
        proc, report = self.run_cli(config_path, expect=1)
        self.assertFalse(report["complete"])
        self.assertEqual(report["scopes"]["missing"][0]["reason"], "partial_scan")
        found = self.decisions(report, reason="partial_scan", status="unknown")
        self.assertEqual(len(found), 1)
        self.assertTrue(
            any("does not match configured consumer sha" in e
                for e in found[0]["evidence"]["errors"])
        )
        self.assertFalse(self.decisions(report, reason="confirmed_split", status="actionable"))

    def test_dirty_checkout_is_incomplete_before_reuse_or_failure(self):
        raw = self.abspath_fixture_config("config-split.json")
        checkout, sha = self.prepare_checkout(raw["consumers"][0]["checkout"])
        raw["consumers"][0]["checkout"] = str(checkout)
        raw["consumers"][0]["sha"] = sha
        cfg = raw["consumers"][0]["configurations"][0]
        key = {
            "consumer": "split",
            "consumer_sha": sha,
            "root": ".",
            "configuration": {
                "target": cfg["target"],
                "features": sorted(cfg.get("features", [])),
                "default_features": bool(cfg.get("default_features", True)),
            },
            "inventory_digest": hashlib.sha256(INVENTORY.read_bytes()).hexdigest(),
            "lock_digest": hashlib.sha256((checkout / "Cargo.lock").read_bytes()).hexdigest(),
            "checker_digest": audit_module.compute_checker_digest(CHECKER),
        }
        result = read_json(FIXTURES / "prior-source-only-result.json")
        prior_path = self.tmp / "prior-dirty.json"
        prior_path.write_text(
            json.dumps({"schema": 1, "results": [{"key": key, "result": result}]}),
            encoding="utf-8",
        )
        raw["prior_results"] = str(prior_path)
        manifest = checkout / "Cargo.toml"
        manifest.write_text(
            manifest.read_text(encoding="utf-8") + "\n# uncommitted edit\n",
            encoding="utf-8",
        )
        config_path = self.write_config("config-dirty.json", raw)
        proc, report = self.run_cli(config_path, expect=1)
        self.assertFalse(report["complete"])
        found = self.decisions(report, reason="partial_scan", status="unknown")
        self.assertEqual(len(found), 1)
        self.assertTrue(
            any("dirty" in e for e in found[0]["evidence"]["errors"])
        )
        self.assertFalse(any(item.get("reused") for item in report["coverage"]["tested"]))
        self.assertFalse(self.decisions(report, reason="confirmed_split", status="actionable"))

    def test_dirty_and_mismatched_checkout_rejects_resolution_failure_confirmation(self):
        # Mismatched SHA must never confirm resolution_failure_confirmed.
        raw_mm = self.abspath_fixture_config("config-resolution-failure.json")
        checkout_mm, _sha_mm = self.prepare_checkout(raw_mm["consumers"][0]["checkout"])
        raw_mm["consumers"][0]["checkout"] = str(checkout_mm)
        raw_mm["consumers"][0]["sha"] = "f" * 40
        cfg_mm = self.write_config("config-resfail-mismatch.json", raw_mm)
        _, rep_mm = self.run_cli(cfg_mm, expect=1)
        self.assertFalse(rep_mm["complete"])
        self.assertFalse(
            self.decisions(rep_mm, reason="resolution_failure_confirmed", status="actionable")
        )
        self.assertTrue(self.decisions(rep_mm, reason="partial_scan", status="unknown"))

        # Dirty working tree must never confirm resolution_failure_confirmed.
        raw_dirty = self.abspath_fixture_config("config-resolution-failure.json")
        checkout_dirty, sha_dirty = self.prepare_checkout(raw_dirty["consumers"][0]["checkout"])
        raw_dirty["consumers"][0]["checkout"] = str(checkout_dirty)
        raw_dirty["consumers"][0]["sha"] = sha_dirty
        (checkout_dirty / "untracked.txt").write_text("dirty\n", encoding="utf-8")
        cfg_dirty = self.write_config("config-resfail-dirty.json", raw_dirty)
        _, rep_dirty = self.run_cli(cfg_dirty, expect=1)
        self.assertFalse(rep_dirty["complete"])
        self.assertFalse(
            self.decisions(rep_dirty, reason="resolution_failure_confirmed", status="actionable")
        )
        self.assertTrue(self.decisions(rep_dirty, reason="partial_scan", status="unknown"))

    def test_daily_mode_rejects_dirty_checkout_instead_of_skipping(self):
        raw = self.abspath_fixture_config("config-195-clean.json")
        checkout, sha = self.prepare_checkout(raw["consumers"][0]["checkout"])
        raw["consumers"][0]["checkout"] = str(checkout)
        raw["consumers"][0]["sha"] = sha
        cfg = self.write_config("daily-dirty-config.json", raw)
        state_path = self.tmp / "daily-dirty-state.json"
        self.run_cli(cfg, extra=["--mode", "manual", "--state-out", str(state_path)], expect=0)
        # Dirty the checkout without touching Cargo.toml/Cargo.lock.
        (checkout / "untracked.txt").write_text("dirty\n", encoding="utf-8")
        _, rep = self.run_cli(
            cfg, extra=["--mode", "daily", "--previous-state", str(state_path)], expect=1
        )
        self.assertFalse(rep["complete"])
        self.assertEqual(rep["scopes"]["unchanged"], [])
        self.assertTrue(self.decisions(rep, reason="partial_scan", status="unknown"))

    def test_bounded_search_reports_incomplete_not_impossible(self):
        _, report = self.run_cli(FIXTURES / "config-bounded.json", expect=1)
        found = self.decisions(report, reason="bounded_search_exhausted", status="unknown")
        self.assertEqual(len(found), 1)
        search = found[0]["evidence"]["search"]
        self.assertEqual(search["attempts"], 20)
        self.assertEqual(search["cap"], 20)
        self.assertTrue(search["exhausted"])
        self.assertIn("inspect remaining", found[0]["next_action"])
        self.assertNotIn("impossible", found[0]["next_action"].lower())
        self.assertIn(
            "bounded_search_exhausted",
            [item["reason"] for item in report["scopes"]["missing"]],
        )


class DeterminismAndReuseTests(AuditCase):
    def test_repeated_frozen_runs_identical_and_inputs_unchanged(self):
        baseline_dir = FIXTURES / "consumer-baseline"
        split_dir = FIXTURES / "consumer-split"
        before = (
            digest_consumer_tree(baseline_dir),
            digest_consumer_tree(split_dir),
        )
        _, first = self.run_cli(FIXTURES / "config-195-overdue.json", expect=0)
        _, second = self.run_cli(FIXTURES / "config-195-overdue.json", expect=0)
        self.assertEqual(first["decisions"], second["decisions"])
        self.assertEqual(first["frozen"], second["frozen"])
        self.assertEqual(first["coverage"], second["coverage"])
        after = (
            digest_consumer_tree(baseline_dir),
            digest_consumer_tree(split_dir),
        )
        self.assertEqual(before, after)

    def test_daily_scans_changed_inputs_and_weekly_reconciles_all(self):
        raw = self.abspath_fixture_config("config-195-clean.json")
        second = self.abspath_fixture_config("config-compatible.json")["consumers"][0]
        second["id"] = "compatible"
        second["configurations"][0]["id"] = "default"
        raw["consumers"].append(second)
        config_path = self.write_config("daily-config.json", raw)
        state_path = self.tmp / "state.json"
        _, manual = self.run_cli(
            config_path, extra=["--mode", "manual", "--state-out", str(state_path)], expect=0
        )
        self.assertEqual(
            len(manual["scopes"]["checked"]), 2, "manual scans every consumer"
        )
        _, daily_same = self.run_cli(
            config_path,
            extra=["--mode", "daily", "--previous-state", str(state_path)],
            expect=0,
        )
        self.assertEqual(daily_same["scopes"]["checked"], [])
        self.assertEqual(len(daily_same["scopes"]["unchanged"]), 2)
        # Change one consumer checkout commit; only that one is rescanned.
        baseline_checkout, old_sha = self.prepare_checkout(
            (FIXTURES / "consumer-baseline").resolve()
        )
        manifest = baseline_checkout / "Cargo.toml"
        manifest.write_text(
            manifest.read_text(encoding="utf-8") + "\n# changed input\n",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env.update(
            {
                "GIT_AUTHOR_NAME": "fixture",
                "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                "GIT_COMMITTER_NAME": "fixture",
                "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
                "GIT_AUTHOR_DATE": "2026-12-21T00:00:00Z",
                "GIT_COMMITTER_DATE": "2026-12-21T00:00:00Z",
            }
        )
        self._git(baseline_checkout, "add", "Cargo.toml", env=env)
        self._git(baseline_checkout, "commit", "-q", "-m", "changed input", env=env)
        new_sha = self._git(baseline_checkout, "rev-parse", "HEAD")
        self.assertNotEqual(new_sha, old_sha)
        raw["consumers"][0]["sha"] = new_sha
        changed_path = self.write_config("daily-config-changed.json", raw)
        _, daily_changed = self.run_cli(
            changed_path,
            extra=["--mode", "daily", "--previous-state", str(state_path)],
            expect=0,
        )
        self.assertEqual(
            [(s["consumer"], s["configuration"]) for s in daily_changed["scopes"]["checked"]],
            [("baseline", "default")],
        )
        self.assertEqual(
            [(s["consumer"], s["configuration"]) for s in daily_changed["scopes"]["unchanged"]],
            [("compatible", "default")],
        )
        _, weekly = self.run_cli(
            changed_path,
            extra=["--mode", "weekly", "--previous-state", str(state_path)],
            expect=0,
        )
        self.assertEqual(len(weekly["scopes"]["checked"]), 2)
        self.assertEqual(weekly["scopes"]["unchanged"], [])

    def test_markdown_summary_separates_coverage_and_shows_frozen_inputs(self):
        _, text = self.run_cli(FIXTURES / "config-195-overdue.json", expect=0, format="markdown")
        self.assertIn("# Stack dependency migration audit", text)
        self.assertIn("## Frozen inputs", text)
        self.assertIn("registry digest:", text)
        self.assertIn("checker digest:", text)
        self.assertIn("## Coverage (tested vs untested)", text)
        self.assertIn("tested: baseline / default / locked = clean", text)
        self.assertIn("mandatory_minimum_missed", text)
        self.assertIn("proposed version set:", text)
        self.assertIn("verification level: resolver+checker", text)
        self.assertIn("Cargo version:", text)

    def test_optional_requirements_and_invalid_policy_rejected(self):
        # No requirements file is valid (optional reviewed policy).
        raw = self.abspath_fixture_config("config-195-clean.json")
        self.assertNotIn("requirements", raw)
        config_path = self.write_config("no-policy.json", raw)
        _, report = self.run_cli(config_path, expect=0)
        self.assertEqual(report["requirements"], [])
        self.assertEqual(report["exceptions"], [])
        # Malformed reviewed policy fails closed with exit 2.
        bad = self.tmp / "bad-requirements.json"
        bad.write_text('{"schema":1,"requirements":[{"id":"bad"}]}\n', encoding="utf-8")
        proc, data = self.run_cli(
            config_path, extra=["--requirements", str(bad)], expect=None
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(data["status"], "error")

    def test_git_pins_stay_visible_in_locked_scan_evidence(self):
        lock = self.tmp / "Cargo.lock"
        lock.write_text(
            'version = 4\n\n[[package]]\nname = "hostbuf"\nversion = "1.0.0"\n'
            'source = "git+https://example.invalid/hostbuf#abcdef1234567890"\n',
            encoding="utf-8",
        )
        pins = audit_module.git_pins_from_lock(lock)
        self.assertEqual(pins[0]["name"], "hostbuf")
        self.assertTrue(pins[0]["source"].startswith("git+"))


class ReviewRegressionTests(AuditCase):
    def test_exception_alias_and_valid_preferred_over_expired(self):
        now = audit_module.parse_utc("2026-12-20T00:00:00Z", "now")
        ids = ["id-old", "id-new"]
        exc_path = self.tmp / "exceptions.json"
        exc_path.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "exceptions": [
                        {
                            "id": "EXC-A-EXPIRED",
                            "consumer": "c",
                            "root": ".",
                            "configuration": "default",
                            "managed_name": "threadteam",
                            "versions_and_sources": ids,
                            "owner": "o",
                            "reason": "r",
                            "tracking": "https://example.invalid/1",
                            "expiry": "2020-01-01T00:00:00Z",
                            "removal_condition": "soon",
                        },
                        {
                            "id": "EXC-B-VALID",
                            "consumer": "c",
                            "root": ".",
                            "configuration": "default",
                            "managed_name": "threadteam",
                            "ids": ids,
                            "owner": "o",
                            "reason": "r",
                            "tracking": "https://example.invalid/2",
                            "expiry": "2099-01-01T00:00:00Z",
                            "removal_condition": "soon",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        _, exceptions = audit_module.load_policy(None, exc_path)
        self.assertTrue(all("ids" in row and "versions_and_sources" not in row
                            for row in exceptions))
        state, matched = audit_module.match_exception(
            exceptions,
            {"id": "c", "root": "."},
            {"id": "default"},
            "threadteam",
            ids,
            now,
        )
        self.assertEqual(state, "exact")
        self.assertEqual(matched["id"], "EXC-B-VALID")

    def test_public_scope_filters_private_policy_and_exceptions(self):
        raw = self.abspath_fixture_config("config-split.json")
        private_consumer = dict(raw["consumers"][0])
        private_consumer["id"] = "private-split"
        private_consumer["scope"] = "private"
        raw["consumers"].append(private_consumer)
        req_path = self.tmp / "requirements.json"
        req_path.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "requirements": [
                        {
                            "id": "REQ-PRIVATE",
                            "package": "threadteam",
                            "consumers": ["private-split"],
                            "configurations": ["default"],
                            "kind": "migration",
                            "migration_target": {"threadteam": "0.7.4"},
                            "reference": "https://example.invalid",
                            "owner": "private-owner",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        exc_path = self.tmp / "exceptions.json"
        exc_path.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "exceptions": [
                        {
                            "id": "EXC-PRIVATE",
                            "consumer": "private-split",
                            "root": ".",
                            "configuration": "default",
                            "managed_name": "threadteam",
                            "ids": ["one", "two"],
                            "owner": "private-owner",
                            "reason": "r",
                            "tracking": "https://example.invalid",
                            "expiry": "2099-01-01T00:00:00Z",
                            "removal_condition": "r",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        raw["requirements"] = str(req_path)
        raw["exceptions"] = str(exc_path)
        config_path = self.write_config("scope-config.json", raw)
        _, public = self.run_cli(config_path, extra=["--scope", "public"], expect=0)
        self.assertNotIn("private-split", json.dumps(public))
        self.assertEqual(public["requirements"], [])
        self.assertEqual(public["exceptions"], [])
        _, private = self.run_cli(config_path, extra=["--scope", "private"], expect=0)
        self.assertEqual(private["visibility"], "private")
        self.assertIn("private-split", json.dumps(private))
        self.assertEqual(private["requirements"][0]["id"], "REQ-PRIVATE")
        self.assertEqual(private["exceptions"][0]["id"], "EXC-PRIVATE")

    def test_workspace_manifest_roots_include_workspace_dependencies(self):
        ws = self.tmp / "workspace"
        (ws / "crates" / "member" / "src").mkdir(parents=True)
        (ws / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["crates/*"]\n\n'
            '[workspace.dependencies]\nthreadteam = "=0.6.1"\n',
            encoding="utf-8",
        )
        (ws / "crates" / "member" / "Cargo.toml").write_text(
            '[package]\nname = "member"\nversion = "0.1.0"\nedition = "2021"\n\n'
            '[dependencies]\nthreadteam = { workspace = true, features = ["f"] }\n',
            encoding="utf-8",
        )
        root_package, roots = audit_module.read_workspace_roots(ws / "Cargo.toml")
        self.assertIsNone(root_package)
        self.assertEqual(len(roots), 1)
        self.assertEqual(roots[0]["package"], "threadteam")
        self.assertEqual(roots[0]["req"], "=0.6.1")
        self.assertEqual(roots[0]["features"], ["f"])

    def test_validated_targeted_lock_update_precedes_manifest_edits(self):
        registry = audit_module.load_registry(FIXTURES / "registry.json")
        _package, roots = audit_module.read_workspace_roots(
            FIXTURES / "consumer-baseline" / "Cargo.toml"
        )
        lock = audit_module.read_lock_versions(
            FIXTURES / "consumer-baseline" / "Cargo.lock"
        )
        selected = {
            "colmat": ["0.37.0"],
            "cpueinsum": ["0.21.0"],
            "hostbuf": ["1.0.0"],
            "strided": ["0.19.0"],
            "tcontract-exec": ["0.18.0"],
            "threadteam": ["0.7.4"],
            "tlinalg": ["0.17.0"],
        }

        def fake_targeted(*args, **kwargs):
            return {
                "method": "cargo-update-offline",
                "command": "cargo update --offline",
                "disposable_copy": True,
                "resolved": True,
                "validated": True,
                "checker_status": "clean",
                "checker": {"status": "clean"},
                "satisfies_target": True,
                "clean": True,
                "selected": selected,
                "lock_diff": "diff",
            }

        original = audit_module._run_targeted_lock_update
        audit_module._run_targeted_lock_update = fake_targeted
        try:
            work = self.tmp / "search-work"
            work.mkdir()
            result = audit_module.search_fix(
                registry,
                roots,
                "threadteam",
                {"min": "0.7.4", "line": None},
                lock,
                ["colmat", "cpueinsum", "hostbuf", "strided", "tcontract-exec",
                 "threadteam", "tlinalg"],
                False,
                20,
                work=work,
                baseline_lock_text=(FIXTURES / "consumer-baseline" / "Cargo.lock").read_text(
                    encoding="utf-8"
                ),
                baseline_checkout=FIXTURES / "consumer-baseline",
            )
        finally:
            audit_module._run_targeted_lock_update = original
        self.assertEqual(result["outcome"], "proposed")
        self.assertEqual(result["edits"], {})
        self.assertEqual(result["verification_level"], "resolver+checker")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(
            result["targeted_lock_update"]["method"], "cargo-update-offline"
        )

    def _add_local_registry_crate(self, reg_dir: pathlib.Path, name: str, version: str):
        prefix = "{}-{}".format(name, version)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            cargo_toml = (
                '[package]\nname = "{}"\nversion = "{}"\nedition = "2021"\n'.format(
                    name, version
                ).encode("utf-8")
            )
            info = tarfile.TarInfo(name="{}/Cargo.toml".format(prefix))
            info.size = len(cargo_toml)
            tar.addfile(info, io.BytesIO(cargo_toml))
            lib_rs = b"pub fn f() {}\n"
            info2 = tarfile.TarInfo(name="{}/src/lib.rs".format(prefix))
            info2.size = len(lib_rs)
            tar.addfile(info2, io.BytesIO(lib_rs))
        crate_bytes = buf.getvalue()
        cksum = hashlib.sha256(crate_bytes).hexdigest()
        (reg_dir / "{}.crate".format(prefix)).write_bytes(crate_bytes)
        if len(name) == 1:
            idx_path = reg_dir / "index" / "1" / name
        elif len(name) == 2:
            idx_path = reg_dir / "index" / "2" / name
        elif len(name) == 3:
            idx_path = reg_dir / "index" / "3" / name[0] / name
        else:
            idx_path = reg_dir / "index" / name[:2] / name[2:4] / name
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "name": name,
            "vers": version,
            "deps": [],
            "cksum": cksum,
            "features": {},
            "yanked": False,
        }
        with open(idx_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def test_real_offline_targeted_cargo_update_preserves_unrelated_lock_entries(self):
        reg_dir = self.tmp / "local-registry"
        reg_dir.mkdir()
        # Both tlinalg and hostbuf have newer compatible patch releases in the
        # offline local registry.  A targeted update for tlinalg must advance
        # tlinalg from 0.17.0 -> 0.17.1 while keeping hostbuf locked at 1.0.0.
        self._add_local_registry_crate(reg_dir, "tlinalg", "0.17.0")
        self._add_local_registry_crate(reg_dir, "hostbuf", "1.0.0")

        consumer_dir = self.tmp / "targeted-consumer"
        (consumer_dir / "src").mkdir(parents=True)
        (consumer_dir / ".cargo").mkdir(parents=True)
        (consumer_dir / "src" / "lib.rs").write_text("pub fn app() {}\n", encoding="utf-8")
        (consumer_dir / "Cargo.toml").write_text(
            '[package]\nname = "targeted-consumer"\nversion = "0.1.0"\nedition = "2021"\n\n'
            '[workspace]\n\n'
            '[dependencies]\ntlinalg = "0.17"\nhostbuf = "1.0"\n',
            encoding="utf-8",
        )
        (consumer_dir / ".cargo" / "config.toml").write_text(
            '[source.crates-io]\nreplace-with = "local-reg"\n\n'
            '[source.local-reg]\nlocal-registry = {}\n'.format(json.dumps(str(reg_dir))),
            encoding="utf-8",
        )
        cargo_home = self.tmp / "empty-cargo-home"
        cargo_home.mkdir()
        env = audit_module.cargo_env(cargo_home)
        subprocess.run(
            ["cargo", "generate-lockfile", "--offline"],
            cwd=str(consumer_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        # Now publish 0.17.1 and 1.0.1 into the offline local registry.
        self._add_local_registry_crate(reg_dir, "tlinalg", "0.17.1")
        self._add_local_registry_crate(reg_dir, "hostbuf", "1.0.1")

        original_lock_text = (consumer_dir / "Cargo.lock").read_text(encoding="utf-8")
        lock_versions = audit_module.read_lock_versions(consumer_dir / "Cargo.lock")
        self.assertEqual([e["version"] for e in lock_versions["tlinalg"]], ["0.17.0"])
        self.assertEqual([e["version"] for e in lock_versions["hostbuf"]], ["1.0.0"])

        _pkg, roots = audit_module.read_workspace_roots(consumer_dir / "Cargo.toml")
        registry = audit_module.load_registry(FIXTURES / "registry.json")
        calls = []
        original_resolve = audit_module.resolve_registry

        def counting_resolve(*args, **kwargs):
            calls.append(1)
            return original_resolve(*args, **kwargs)

        audit_module.resolve_registry = counting_resolve
        try:
            work = self.tmp / "targeted-work"
            work.mkdir()
            result = audit_module.search_fix(
                registry,
                roots,
                "tlinalg",
                {"min": "0.17.1", "line": "0.17"},
                lock_versions,
                ["tlinalg", "hostbuf"],
                False,
                20,
                checker=CHECKER,
                inventory=INVENTORY,
                target_triple="aarch64-apple-darwin",
                features=(),
                default_features=True,
                work=work,
                baseline_lock_text=original_lock_text,
                baseline_checkout=consumer_dir,
                baseline_manifest="Cargo.toml",
                baseline_lock="Cargo.lock",
                cargo_home=cargo_home,
            )
        finally:
            audit_module.resolve_registry = original_resolve

        self.assertEqual(result["outcome"], "proposed")
        self.assertEqual(result["edits"], {})
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(calls, [])
        self.assertEqual(result["verification_level"], "resolver+checker")
        self.assertEqual(result["proposed_version_set"]["tlinalg"], ["0.17.1"])
        self.assertEqual(result["proposed_version_set"]["hostbuf"], ["1.0.0"])
        self.assertEqual(
            result["targeted_lock_update"]["command"],
            "cargo update --offline -p tlinalg",
        )
        self.assertTrue(result["targeted_lock_update"]["satisfies_target"])
        self.assertTrue(result["targeted_lock_update"]["clean"])
        self.assertEqual(result["targeted_lock_update"]["checker_status"], "clean")
        self.assertIn("Cargo.lock", result["lock_diff"])
        # Original consumer Cargo.lock must never be edited.
        self.assertEqual(
            (consumer_dir / "Cargo.lock").read_text(encoding="utf-8"),
            original_lock_text,
        )

    def test_candidate_search_charges_every_resolver_call(self):
        registry = audit_module.load_registry(FIXTURES / "registry-bounded.json")
        _package, roots = audit_module.read_workspace_roots(
            FIXTURES / "consumer-bounded" / "Cargo.toml"
        )
        lock = audit_module.read_lock_versions(
            FIXTURES / "consumer-bounded" / "Cargo.lock"
        )
        calls = []
        original = audit_module.resolve_registry

        def counting_resolve(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        audit_module.resolve_registry = counting_resolve
        try:
            result = audit_module.search_fix(
                registry,
                roots,
                "threadteam",
                {"min": "0.7.4", "line": None},
                lock,
                ["colmat", "cpueinsum", "strided", "tcontract-exec", "threadteam",
                 "tlinalg", "hostbuf"],
                False,
                20,
            )
        finally:
            audit_module.resolve_registry = original
        self.assertEqual(result["outcome"], "bounded_exhausted")
        self.assertTrue(result["exhausted"])
        self.assertEqual(result["attempts"], 20)
        self.assertEqual(len(calls), result["attempts"])

        # Huge Cartesian product (8 crates x 20 versions = 20^8 = 25.6B combos)
        # must enumerate lazily and stop cleanly at the 20-call budget.
        huge_crates = {
            "targetpkg": {
                "versions": [
                    {"version": "0.1.0", "yanked": False, "dependencies": [],
                     "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                    {"version": "0.2.0", "yanked": False, "dependencies": [],
                     "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                ]
            },
            "conflict": {
                "versions": [
                    {"version": "1.0.0", "yanked": False, "dependencies": [],
                     "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                    {"version": "2.0.0", "yanked": False, "dependencies": [],
                     "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                ]
            },
        }
        huge_roots = [
            {"alias": "conflict", "package": "conflict", "req": "=1.0.0",
             "features": [], "default_features": True,
             "source": audit_module.CRATES_IO_SOURCE}
        ]
        huge_lock = {
            "targetpkg": [{"version": "0.1.0", "source": None}],
            "conflict": [{"version": "1.0.0", "source": None}],
        }
        for i in range(8):
            cname = "parent{}".format(i)
            vers = [
                {
                    "version": "1.0.0",
                    "yanked": False,
                    "dependencies": [
                        {"alias": "targetpkg", "package": "targetpkg", "req": "=0.1.0",
                         "features": [], "default_features": True,
                         "source": audit_module.CRATES_IO_SOURCE}
                    ],
                    "features": {},
                    "source": audit_module.CRATES_IO_SOURCE,
                }
            ]
            for minor in range(1, 20):
                vers.append(
                    {
                        "version": "1.{}.0".format(minor),
                        "yanked": False,
                        "dependencies": [
                            {"alias": "targetpkg", "package": "targetpkg", "req": "=0.2.0",
                             "features": [], "default_features": True,
                             "source": audit_module.CRATES_IO_SOURCE},
                            {"alias": "conflict", "package": "conflict", "req": "=2.0.0",
                             "features": [], "default_features": True,
                             "source": audit_module.CRATES_IO_SOURCE},
                        ],
                        "features": {},
                        "source": audit_module.CRATES_IO_SOURCE,
                    }
                )
            huge_crates[cname] = {"versions": vers}
            huge_roots.append(
                {"alias": cname, "package": cname, "req": "=1.0.0",
                 "features": [], "default_features": True,
                 "source": audit_module.CRATES_IO_SOURCE}
            )
            huge_lock[cname] = [{"version": "1.0.0", "source": None}]
        huge_reg = {
            "schema": 1,
            "source": "synthetic-huge",
            "renames": {},
            "crates": huge_crates,
        }
        huge_calls = []

        def counting_huge(*args, **kwargs):
            huge_calls.append(1)
            return original(*args, **kwargs)

        audit_module.resolve_registry = counting_huge
        try:
            huge_result = audit_module.search_fix(
                huge_reg,
                huge_roots,
                "targetpkg",
                {"min": "0.2.0", "line": None},
                huge_lock,
                list(huge_crates.keys()),
                False,
                20,
            )
        finally:
            audit_module.resolve_registry = original
        self.assertEqual(huge_result["outcome"], "bounded_exhausted")
        self.assertTrue(huge_result["exhausted"])
        self.assertEqual(huge_result["attempts"], 20)
        self.assertEqual(len(huge_calls), 20)

    def test_candidate_validation_is_charged_to_resolution_budget(self):
        registry = audit_module.load_registry(FIXTURES / "registry.json")
        checkout, _sha = self.prepare_checkout(FIXTURES / "consumer-compatible")
        cargo_home = build_local_registry_cargo_home(
            FIXTURES / "registry.json", self.tmp / "budget-reg"
        )
        _package, roots = audit_module.read_workspace_roots(checkout / "Cargo.toml")
        lock = audit_module.read_lock_versions(checkout / "Cargo.lock")
        baseline_lock_text = (checkout / "Cargo.lock").read_text(encoding="utf-8")
        resolve_calls = []
        targeted_calls = []
        validate_calls = []
        original_resolve = audit_module.resolve_registry
        original_targeted = audit_module._run_targeted_lock_update
        original_validate = audit_module.validate_candidate_offline

        def counting_resolve(*args, **kwargs):
            resolve_calls.append(1)
            return original_resolve(*args, **kwargs)

        def counting_targeted(*args, **kwargs):
            targeted_calls.append(1)
            return original_targeted(*args, **kwargs)

        def counting_validate(*args, **kwargs):
            validate_calls.append(1)
            return original_validate(*args, **kwargs)

        audit_module.resolve_registry = counting_resolve
        audit_module._run_targeted_lock_update = counting_targeted
        audit_module.validate_candidate_offline = counting_validate
        try:
            work = self.tmp / "budget-val-ok"
            work.mkdir()
            # 1 targeted lock update + 1 initial + 1 solo precheck + 1 combo = 4 attempts.
            # With cap=4, candidate validation must NOT run as a 5th attempt.
            exhausted = audit_module.search_fix(
                registry,
                roots,
                "tlinalg",
                {"min": "0.17.1", "line": "0.17"},
                lock,
                ["colmat", "threadteam", "tlinalg"],
                False,
                4,
                checker=CHECKER,
                inventory=INVENTORY,
                target_triple="aarch64-apple-darwin",
                work=work,
                baseline_lock_text=baseline_lock_text,
                baseline_checkout=checkout,
                cargo_home=cargo_home,
            )
            self.assertEqual(exhausted["outcome"], "bounded_exhausted")
            self.assertTrue(exhausted["exhausted"])
            self.assertEqual(exhausted["attempts"], 4)
            self.assertEqual(
                len(resolve_calls) + len(targeted_calls) + len(validate_calls), 4
            )
            self.assertEqual(len(targeted_calls), 1)
            self.assertEqual(len(validate_calls), 0)

            resolve_calls.clear()
            targeted_calls.clear()
            validate_calls.clear()
            # With cap=5, candidate validation runs as the 5th attempt and is counted.
            ok = audit_module.search_fix(
                registry,
                roots,
                "tlinalg",
                {"min": "0.17.1", "line": "0.17"},
                lock,
                ["colmat", "threadteam", "tlinalg"],
                False,
                5,
                checker=CHECKER,
                inventory=INVENTORY,
                target_triple="aarch64-apple-darwin",
                work=work,
                baseline_lock_text=baseline_lock_text,
                baseline_checkout=checkout,
                cargo_home=cargo_home,
            )
            self.assertEqual(ok["outcome"], "proposed")
            self.assertEqual(ok["attempts"], 5)
            self.assertEqual(len(targeted_calls), 1)
            self.assertEqual(len(validate_calls), 1)
            self.assertEqual(
                len(resolve_calls) + len(targeted_calls) + len(validate_calls),
                ok["attempts"],
            )
        finally:
            audit_module.resolve_registry = original_resolve
            audit_module._run_targeted_lock_update = original_targeted
            audit_module.validate_candidate_offline = original_validate

    def test_downstreams_config_enables_published_probe_and_resolves_latest(self):
        pins = read_json(ROOT / "stack" / "audit" / "downstreams.json")
        probed = [
            d for d in pins["downstreams"]
            if d.get("published_probe") or d.get("published")
        ]
        self.assertTrue(
            probed,
            "scheduled downstreams.json must enable at least one published probe",
        )
        probe_pkg = probed[0]["published_probe"]["package"]
        self.assertIn(probe_pkg, pins["registry_packages"])

        # resolve_published_probe_specs resolves 'latest' to the highest stable
        # non-yanked version.
        fake_registry = {
            "crates": {
                probe_pkg: {
                    "versions": [
                        {"version": "0.14.0", "yanked": False},
                        {"version": "0.15.1", "yanked": False},
                        {"version": "0.15.2", "yanked": True},
                        {"version": "0.16.0-rc.1", "yanked": False},
                    ]
                }
            }
        }
        consumers = [
            {
                "id": "tenferro-rs",
                "published": {"package": probe_pkg, "version": "latest"},
                "published_probe": {"package": probe_pkg, "version": "latest"},
            }
        ]
        prepare_module.resolve_published_probe_specs(consumers, fake_registry)
        self.assertEqual(consumers[0]["published"]["version"], "0.15.1")
        self.assertEqual(consumers[0]["published_probe"]["version"], "0.15.1")

    def test_prepare_snapshot_preserves_external_optional_and_target_deps(self):
        fake_index = {
            "colmat": [
                {
                    "name": "colmat",
                    "vers": "0.37.0",
                    "yanked": False,
                    "deps": [
                        {
                            "name": "external-helper",
                            "req": "^1.0",
                            "features": ["std"],
                            "optional": False,
                            "default_features": True,
                            "target": 'cfg(target_arch = "x86_64")',
                            "kind": "normal",
                        },
                        {
                            "name": "threadteam",
                            "req": "^0.7.4",
                            "features": [],
                            "optional": True,
                            "default_features": False,
                            "target": None,
                            "kind": "normal",
                        },
                    ],
                    "features": {"threadteam": ["dep:threadteam"]},
                }
            ]
        }
        orig_fetch = prepare_module.fetch_index_entries
        prepare_module.fetch_index_entries = lambda name: fake_index.get(name, [])
        try:
            reg = prepare_module.build_registry(["colmat"])
        finally:
            prepare_module.fetch_index_entries = orig_fetch
        reqs = reg["crates"]["colmat"]["versions"][0]["requirements"]
        by_pkg = {r["package"]: r for r in reqs}
        self.assertIn("external-helper", by_pkg)
        self.assertEqual(by_pkg["external-helper"]["target"], 'cfg(target_arch = "x86_64")')
        self.assertFalse(by_pkg["external-helper"]["optional"])
        self.assertIn("threadteam", by_pkg)
        self.assertTrue(by_pkg["threadteam"]["optional"])
        self.assertFalse(by_pkg["threadteam"]["default_features"])

    def test_published_probe_uses_actual_crates_with_external_optional_and_target_semantics(self):
        # No generated path-stub helper should exist in audit.py.
        self.assertFalse(hasattr(audit_module, "materialize_scratch"))

        reg_dir = self.tmp / "real-probe-reg"
        add_deterministic_local_crate(reg_dir, "threadteam", "0.6.1")
        add_deterministic_local_crate(reg_dir, "threadteam", "0.7.4")
        add_deterministic_local_crate(
            reg_dir,
            "colmat",
            "0.36.0",
            deps=[{"alias": "threadteam", "package": "threadteam", "req": "=0.6.1"}],
        )
        # Non-managed transitive crate (outside inventory.json and registry.json)
        # that pulls in threadteam =0.6.1.
        add_deterministic_local_crate(
            reg_dir,
            "unmanaged-bridge",
            "1.0.0",
            deps=[{"alias": "threadteam", "package": "threadteam", "req": "=0.6.1"}],
        )
        # Published crate with:
        # - direct threadteam =0.7.4
        # - target-specific x86_64 dependency on unmanaged-bridge -> threadteam =0.6.1
        # - optional feature-gated dependency on colmat =0.36.0 -> threadteam =0.6.1
        add_deterministic_local_crate(
            reg_dir,
            "pub-lib",
            "0.5.0",
            deps=[
                {"alias": "threadteam", "package": "threadteam", "req": "=0.7.4"},
                {
                    "alias": "unmanaged-bridge",
                    "package": "unmanaged-bridge",
                    "req": "=1.0.0",
                    "target": 'cfg(target_arch = "x86_64")',
                },
                {
                    "alias": "colmat",
                    "package": "colmat",
                    "req": "=0.36.0",
                    "optional": True,
                },
            ],
            features={"legacy": ["dep:colmat"]},
        )
        cargo_home = self.tmp / "real-probe-cargo-home"
        cargo_home.mkdir()
        (cargo_home / "config.toml").write_text(
            '[source.crates-io]\nreplace-with = "local-reg"\n\n'
            '[source.local-reg]\nlocal-registry = {}\n'.format(json.dumps(str(reg_dir))),
            encoding="utf-8",
        )
        # Registry snapshot intentionally omits unmanaged-bridge to prove the
        # probe resolves actual published crates via Cargo rather than stubs.
        reg_json = self.tmp / "real-probe-registry.json"
        reg_json.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "source": "real-local-registry",
                    "renames": {},
                    "crates": {
                        "threadteam": {
                            "versions": [
                                {"version": "0.6.1", "requirements": {}},
                                {"version": "0.7.4", "requirements": {}},
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        checkout, sha = self.prepare_checkout(FIXTURES / "consumer-stale-published")

        def run_probe_for(target, probe_features=()):
            cfg = {
                "schema": 1,
                "registry": str(reg_json),
                "inventory": str(INVENTORY),
                "cargo_home": str(cargo_home),
                "run_time": "2026-12-20T00:00:00Z",
                "consumers": [
                    {
                        "id": "pub-consumer",
                        "repository": "tensor4all/pub-consumer",
                        "root": ".",
                        "sha": sha,
                        "checkout": str(checkout),
                        "manifest": "Cargo.toml",
                        "configurations": [
                            {
                                "id": "cfg",
                                "target": target,
                                "features": [],
                                "default_features": True,
                            }
                        ],
                        "published": {"package": "pub-lib", "version": "0.5.0"},
                        "published_probe": {
                            "package": "pub-lib",
                            "version": "0.5.0",
                            "features": list(probe_features),
                            "default_features": True,
                        },
                    }
                ],
            }
            cfg_path = self.write_config(
                "probe-{}-{}.json".format(target, "_".join(probe_features) or "none"),
                cfg,
            )
            return self.run_cli(cfg_path, expect=0)[1]

        # On x86_64, the non-managed target dep unmanaged-bridge activates and
        # splits threadteam -> actionable stale_published_downstream!
        rep_x86 = run_probe_for("x86_64-unknown-linux-gnu")
        stale_x86 = self.decisions(
            rep_x86, reason="stale_published_downstream", status="actionable"
        )
        self.assertEqual(len(stale_x86), 1)
        self.assertEqual(stale_x86[0]["managed_name"], "threadteam")
        self.assertTrue(
            any("unmanaged-bridge" in " ".join(p) for p in stale_x86[0]["constraint_paths"])
        )

        # On aarch64 without 'legacy', neither the x86_64 dep nor the optional
        # dep is active -> clean!
        rep_arm = run_probe_for("aarch64-apple-darwin")
        self.assertFalse(
            self.decisions(rep_arm, reason="stale_published_downstream")
        )
        self.assertTrue(
            any(
                item["kind"] == "published_probe" and item["state"] == "clean"
                for item in rep_arm["coverage"]["tested"]
            )
        )

        # On aarch64 WITH feature 'legacy', optional colmat=0.36.0 activates ->
        # actionable split!
        rep_opt = run_probe_for("aarch64-apple-darwin", probe_features=["legacy"])
        stale_opt = self.decisions(
            rep_opt, reason="stale_published_downstream", status="actionable"
        )
        self.assertEqual(len(stale_opt), 1)
        self.assertEqual(stale_opt[0]["managed_name"], "threadteam")

    def test_coordinated_fix_fails_closed_when_replacement_crate_missing_from_cache(self):
        # Build a local registry containing ONLY the currently locked versions
        # (tlinalg 0.17.0), omitting the replacement target (tlinalg 0.17.1) even
        # though registry.json lists 0.17.1.
        partial_reg_dir = self.tmp / "partial-cache-reg"
        add_deterministic_local_crate(partial_reg_dir, "threadteam", "0.7.4")
        add_deterministic_local_crate(
            partial_reg_dir,
            "colmat",
            "0.37.0",
            deps=[{"alias": "threadteam", "package": "threadteam", "req": "=0.7.4"}],
        )
        add_deterministic_local_crate(
            partial_reg_dir,
            "tlinalg",
            "0.17.0",
            deps=[{"alias": "threadteam", "package": "threadteam", "req": "=0.7.4"}],
        )
        partial_cargo_home = self.tmp / "partial-cache-home"
        partial_cargo_home.mkdir()
        (partial_cargo_home / "config.toml").write_text(
            '[source.crates-io]\nreplace-with = "local-reg"\n\n'
            '[source.local-reg]\nlocal-registry = {}\n'.format(
                json.dumps(str(partial_reg_dir))
            ),
            encoding="utf-8",
        )
        raw = self.abspath_fixture_config("config-mandatory.json")
        raw["cargo_home"] = str(partial_cargo_home)
        cfg_path = self.write_config("mandatory-missing-replacement.json", raw)
        _, report = self.run_cli(cfg_path, expect=1)
        self.assertFalse(report["complete"])
        self.assertFalse(
            self.decisions(report, reason="mandatory_minimum_missed", status="actionable")
        )
        missing = self.decisions(report, reason="missing_cache", status="unknown")
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["managed_name"], "tlinalg")
        self.assertIn(
            "missing_cache",
            [item["reason"] for item in report["scopes"]["missing"]],
        )

    def test_prepare_offline_cache_fetches_published_probe_and_replacement_targets(self):
        # Use a local registry as the crates.io source inside cargo_home and
        # verify prepare_offline_cache fetches locked consumer deps, published
        # probe crates, and newer replacement targets.
        reg_dir = self.tmp / "prep-local-reg"
        add_deterministic_local_crate(reg_dir, "threadteam", "0.7.4")
        add_deterministic_local_crate(
            reg_dir,
            "colmat",
            "0.37.0",
            deps=[{"alias": "threadteam", "package": "threadteam", "req": "=0.7.4"}],
        )
        add_deterministic_local_crate(
            reg_dir,
            "tlinalg",
            "0.17.0",
            deps=[{"alias": "threadteam", "package": "threadteam", "req": "=0.7.4"}],
        )
        add_deterministic_local_crate(
            reg_dir,
            "tlinalg",
            "0.17.1",
            deps=[{"alias": "threadteam", "package": "threadteam", "req": "=0.7.4"}],
        )
        add_deterministic_local_crate(
            reg_dir,
            "pub-crate",
            "0.2.0",
            deps=[{"alias": "colmat", "package": "colmat", "req": "=0.37.0"}],
        )
        cargo_home = self.tmp / "prep-cargo-home"
        cargo_home.mkdir()
        (cargo_home / "config.toml").write_text(
            '[source.crates-io]\nreplace-with = "local-reg"\n\n'
            '[source.local-reg]\nlocal-registry = {}\n'.format(json.dumps(str(reg_dir))),
            encoding="utf-8",
        )
        checkout, sha = self.prepare_checkout(FIXTURES / "consumer-compatible")
        consumers = [
            {
                "id": "compat",
                "checkout_path": checkout,
                "manifest": "Cargo.toml",
                "published": {"package": "pub-crate", "version": "0.2.0"},
                "published_probe": {"package": "pub-crate", "version": "0.2.0"},
            }
        ]
        info = prepare_module.prepare_offline_cache(
            consumers,
            cargo_home,
            replacement_targets=[("tlinalg", "0.17.1")],
        )
        self.assertEqual(
            info["prefetched_published_probes"],
            [{"consumer": "compat", "package": "pub-crate", "version": "0.2.0"}],
        )
        self.assertEqual(
            info["prefetched_targets"],
            [{"package": "tlinalg", "version": "0.17.1"}],
        )
        self.assertEqual(info["prefetch_warnings"], [])

    def test_ignored_cargo_config_is_rejected_and_excluded_from_scan_copy(self):
        raw = self.abspath_fixture_config("config-195-clean.json")
        checkout, sha = self.prepare_checkout(raw["consumers"][0]["checkout"])
        # Commit a .gitignore that ignores .cargo/ so git status without --ignored
        # would report the working tree clean.
        (checkout / ".gitignore").write_text(".cargo/\n", encoding="utf-8")
        env = os.environ.copy()
        env.update(
            {
                "GIT_AUTHOR_NAME": "fixture",
                "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                "GIT_COMMITTER_NAME": "fixture",
                "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
                "GIT_AUTHOR_DATE": "2026-12-20T01:00:00Z",
                "GIT_COMMITTER_DATE": "2026-12-20T01:00:00Z",
            }
        )
        self._git(checkout, "add", ".gitignore", env=env)
        self._git(checkout, "commit", "-q", "-m", "ignore cargo config", env=env)
        sha = self._git(checkout, "rev-parse", "HEAD")

        # Drop an ignored .cargo/config.toml under the exact same verified SHA.
        (checkout / ".cargo").mkdir(exist_ok=True)
        (checkout / ".cargo" / "config.toml").write_text(
            '[source.crates-io]\nreplace-with = "nonexistent"\n',
            encoding="utf-8",
        )
        # Copy helper must also never copy ignored Cargo inputs.
        scan_copy = self.tmp / "scan-copy"
        audit_module._copy_checkout_for_scan(checkout, scan_copy)
        self.assertFalse((scan_copy / ".cargo" / "config.toml").exists())

        raw["consumers"][0]["checkout"] = str(checkout)
        raw["consumers"][0]["sha"] = sha
        cfg = self.write_config("ignored-cargo-config.json", raw)
        _, report = self.run_cli(cfg, expect=1)
        self.assertFalse(report["complete"])
        found = self.decisions(report, reason="partial_scan", status="unknown")
        self.assertEqual(len(found), 1)
        self.assertTrue(
            any("ignored Cargo inputs" in err for err in found[0]["evidence"]["errors"])
        )

    def test_daily_mode_does_not_reuse_incomplete_scan_as_complete(self):
        # Missing-cache scan is incomplete; emitting state must NOT let the next
        # identical daily run skip the scope and report complete: true.
        state_path = self.tmp / "incomplete-state.json"
        _, first = self.run_cli(
            FIXTURES / "config-missing-cache.json",
            extra=["--mode", "daily", "--state-out", str(state_path)],
            expect=1,
        )
        self.assertFalse(first["complete"])
        self.assertFalse(first["state"]["complete"])
        _, second = self.run_cli(
            FIXTURES / "config-missing-cache.json",
            extra=[
                "--mode", "daily",
                "--previous-state", str(state_path),
                "--state-out", str(state_path),
            ],
            expect=1,
        )
        self.assertFalse(second["complete"])
        self.assertEqual(second["scopes"]["unchanged"], [])
        self.assertTrue(self.decisions(second, reason="missing_cache", status="unknown"))

        # Same check for a partial/skipped configuration.
        partial_state = self.tmp / "partial-state.json"
        _, p1 = self.run_cli(
            FIXTURES / "config-partial.json",
            extra=["--mode", "daily", "--state-out", str(partial_state)],
            expect=1,
        )
        self.assertFalse(p1["complete"])
        _, p2 = self.run_cli(
            FIXTURES / "config-partial.json",
            extra=["--mode", "daily", "--previous-state", str(partial_state)],
            expect=1,
        )
        self.assertFalse(p2["complete"])
        self.assertEqual(p2["scopes"]["unchanged"], [])
        self.assertTrue(self.decisions(p2, reason="partial_scan", status="unknown"))

    def test_search_orders_numeric_versions_and_prefers_minimal(self):
        registry = {
            "schema": 1,
            "source": "synthetic",
            "renames": {},
            "crates": {
                "threadteam": {
                    "versions": [
                        {"version": "0.1.0", "yanked": False, "dependencies": [],
                         "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                        {"version": "0.10.0", "yanked": False, "dependencies": [],
                         "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                    ]
                },
                "colmat": {
                    "versions": [
                        {"version": "0.1.0", "yanked": False,
                         "dependencies": [{"alias": "threadteam", "package": "threadteam",
                                           "req": "=0.1.0", "features": [],
                                           "default_features": True,
                                           "source": audit_module.CRATES_IO_SOURCE}],
                         "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                        {"version": "0.9.0", "yanked": False,
                         "dependencies": [{"alias": "threadteam", "package": "threadteam",
                                           "req": "=0.10.0", "features": [],
                                           "default_features": True,
                                           "source": audit_module.CRATES_IO_SOURCE}],
                         "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                        {"version": "0.10.0", "yanked": False,
                         "dependencies": [{"alias": "threadteam", "package": "threadteam",
                                           "req": "=0.10.0", "features": [],
                                           "default_features": True,
                                           "source": audit_module.CRATES_IO_SOURCE}],
                         "features": {}, "source": audit_module.CRATES_IO_SOURCE},
                    ]
                },
            },
        }
        roots = [{"alias": "colmat", "package": "colmat", "req": "=0.1.0",
                  "features": [], "default_features": True,
                  "source": audit_module.CRATES_IO_SOURCE}]
        result = audit_module.search_fix(
            registry,
            roots,
            "threadteam",
            {"min": "0.10.0", "line": None},
            {"colmat": [{"version": "0.1.0", "source": None}],
             "threadteam": [{"version": "0.1.0", "source": None}]},
            ["threadteam", "colmat"],
            False,
            20,
        )
        self.assertEqual(result["outcome"], "proposed")
        self.assertEqual(result["proposed_version_set"]["colmat"], ["0.9.0"])
        self.assertEqual(result["proposed_version_set"]["threadteam"], ["0.10.0"])

    def test_checked_in_baseline_is_real_pinned_and_workflow_is_read_only(self):
        baseline_dir = ROOT / "stack" / "audit" / "baseline-2026-12-20"
        baseline = read_json(baseline_dir / "audit.json")
        snapshot = read_json(baseline_dir / "snapshot.json")
        pins = read_json(baseline_dir / "pins.json")
        registry = read_json(baseline_dir / "registry.json")
        self.assertTrue(baseline["complete"])
        self.assertEqual(baseline["coverage"]["untested"], [])
        self.assertEqual(
            [(item["consumer"], item["configuration"], item["state"])
             for item in baseline["coverage"]["tested"]],
            [("tenferro-examples", "darwin-aarch64", "clean")],
        )
        self.assertNotIn("fixture", json.dumps(baseline["frozen"]))
        consumer = baseline["frozen"]["consumers"][0]
        self.assertEqual(consumer["id"], "tenferro-examples")
        self.assertEqual(snapshot["downstreams"][0]["sha"], consumer["sha"])
        self.assertEqual(
            pins["downstreams"][0]["commit"], consumer["sha"]
        )
        self.assertNotIn("stub", json.dumps(registry).lower())
        self.assertIn("crates.io sparse index", registry["source"])
        self.assertIn("colmat", registry["crates"])
        self.assertNotIn("library-renamed", registry["crates"])
        workflow = (ROOT / ".github" / "workflows" / "stack-audit.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertNotIn("issues: write", workflow)
        self.assertNotIn("contents: write", workflow)
        self.assertIn('AUDIT_RUST_TOOLCHAIN: "1.100.1"', workflow)
        self.assertEqual(
            workflow.count('rustup toolchain install "${AUDIT_RUST_TOOLCHAIN}"'),
            2,
            "both workflow jobs must pin the exact Rust/Cargo toolchain",
        )
        self.assertEqual(
            workflow.count('rustup default "${AUDIT_RUST_TOOLCHAIN}"'),
            2,
            "both workflow jobs must activate the pinned Rust/Cargo toolchain",
        )
        self.assertIn("--requirements stack/requirements.json", workflow)
        cargo_proc = subprocess.run(
            ["cargo", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=True,
        )
        self.assertEqual(
            baseline["frozen"]["cargo_version"],
            cargo_proc.stdout.strip(),
            "committed baseline cargo_version must match the pinned Cargo toolchain",
        )
        self.assertIn("prepare-audit-snapshot.py", workflow)
        self.assertIn("snapshot/config.json", workflow)
        self.assertNotIn("config-195-clean.json", workflow)
        self.assertIn("if: always()", workflow)
        self.assertIn("upload-artifact", workflow)
        self.assertIn("previous-state", workflow)
        for line in workflow.splitlines():
            if "uses:" in line:
                ref = line.split("uses:", 1)[1].strip().split()[0]
                self.assertRegex(
                    ref, r"^actions/[a-z-]+@[0-9a-f]{40}$",
                    "action tag must be pinned to a full commit SHA: {}".format(line),
                )
        self.assertTrue(
            (ROOT / "scripts" / "stack" / "prepare-audit-snapshot.py").is_file()
        )

if __name__ == "__main__":
    unittest.main()
