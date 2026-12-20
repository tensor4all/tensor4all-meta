#!/usr/bin/env python3
"""Offline tests for the read-only stack migration audit (#198).

Run with ``python3 scripts/test-stack-audit.py``.  Uses only the Python
standard library, checked-in fake-registry/fake-work-tree fixtures and local
Cargo invocations with an empty temporary CARGO_HOME.  No network or GitHub
access is used.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
FIXTURES = SCRIPTS / "fixtures" / "stack" / "audit"
SCRIPT = SCRIPTS / "stack" / "audit.py"
CHECKER = SCRIPTS / "check-single-versions.py"
INVENTORY = FIXTURES / "inventory.json"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

spec = importlib.util.spec_from_file_location("stack_audit_module", SCRIPT)
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)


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

    def run_cli(self, config, extra=(), expect=None, format="json"):
        env = os.environ.copy()
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--config",
            str(config),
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
        self.assertEqual(dec["baseline"]["value"], "b" * 40)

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

    def test_source_only_split_uses_prior_197_result_and_checks_reuse_key(self):
        raw = self.abspath_fixture_config("config-split.json")
        consumer = raw["consumers"][0]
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
        # Change one consumer's recorded SHA; only that one is rescanned.
        raw["consumers"][0]["sha"] = "c" * 40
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

    def test_checked_in_baseline_reproduces_and_workflow_is_read_only(self):
        proc, generated = self.run_cli(FIXTURES / "config-baseline.json", expect=1)
        baseline = read_json(ROOT / "stack" / "audit" / "baseline-2026-12-20" / "audit.json")
        # The frozen run records the Cargo version it actually used; that string
        # varies with the host toolchain, so compare everything else exactly and
        # keep the recorded Cargo version visible in both reports.
        generated_cargo = generated["frozen"].pop("cargo_version")
        baseline_cargo = baseline["frozen"].pop("cargo_version")
        self.assertTrue(generated_cargo.startswith("cargo "))
        self.assertTrue(baseline_cargo.startswith("cargo "))
        self.assertEqual(generated, baseline)
        workflow = (ROOT / ".github" / "workflows" / "stack-audit.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertNotIn("issues: write", workflow)
        self.assertNotIn("contents: write", workflow)
        self.assertIn("upload-artifact", workflow)
        self.assertIn("previous-state", workflow)


if __name__ == "__main__":
    unittest.main()
