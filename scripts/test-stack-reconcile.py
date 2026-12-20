#!/usr/bin/env python3
"""Offline unit tests for stack dependency issue reconciliation (#199).

Run with either:
  python3 -m unittest scripts/test-stack-reconcile.py
  python3 scripts/test-stack-reconcile.py

Uses only the Python 3.9+ standard library and an in-memory mocked GitHub
client.  No network, no GitHub API calls, and no real issues are touched.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
RECONCILE_SCRIPT = ROOT / "scripts" / "stack" / "reconcile.py"
DEFAULT_CONFIG_PATH = ROOT / "stack" / "notifications.json"
BASELINE_REPORT_PATH = ROOT / "stack" / "audit" / "baseline-2026-12-20" / "audit.json"

spec = importlib.util.spec_from_file_location("stack_reconcile_module", RECONCILE_SCRIPT)
reconcile_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reconcile_mod)


class MockGitHubClient(reconcile_mod.GitHubClient):
    """Thread-safe in-memory fake GitHub client supporting fault injection."""

    def __init__(self, automation_author: str = "github-actions[bot]"):
        self.lock = threading.RLock()
        self.automation_author = automation_author
        self.repos: Dict[str, dict] = {
            "tensor4all/tensor4all-meta": {
                "full_name": "tensor4all/tensor4all-meta",
                "private": False,
                "default_branch": "main",
            },
            "tensor4all/tenferro-rs": {
                "full_name": "tensor4all/tenferro-rs",
                "private": False,
                "default_branch": "main",
            },
            "tensor4all/tensor4all-rs": {
                "full_name": "tensor4all/tensor4all-rs",
                "private": False,
                "default_branch": "main",
            },
            "tensor4all/tenferro-examples": {
                "full_name": "tensor4all/tenferro-examples",
                "private": False,
                "default_branch": "main",
            },
        }
        self.default_shas: Dict[str, str] = {
            "tensor4all/tenferro-rs": "1111111111111111111111111111111111111111",
            "tensor4all/tensor4all-rs": "2222222222222222222222222222222222222222",
            "tensor4all/tenferro-examples": "3333333333333333333333333333333333333333",
        }
        self.issues: Dict[str, List[dict]] = {}
        self.pulls: Dict[str, List[dict]] = {}
        self.comments: Dict[str, List[dict]] = {}
        self.next_number: Dict[str, int] = {}
        self.write_permission: Dict[str, Tuple[bool, str]] = {}
        self.write_log: List[dict] = []
        self.create_delay_s: float = 0.0
        # Optional fault injection on create_issue:
        #   "timeout_after_write" -> stores issue then raises GitHubTimeoutError once
        #   "timeout_before_write" -> raises GitHubTimeoutError once without creating
        #   "permission_denied" -> raises GitHubPermissionError on write
        self.create_fault: Optional[str] = None
        self.update_fault: Optional[str] = None
        self.create_attempts: int = 0

    def add_issue(
        self,
        repo: str,
        *,
        number: Optional[int] = None,
        title: str = "",
        body: str = "",
        state: str = "open",
        author: str = "shinaoka",
        closed_by: Optional[str] = None,
        closed_at: Optional[str] = None,
        labels: Optional[List[str]] = None,
        assignees: Optional[List[str]] = None,
    ) -> dict:
        with self.lock:
            if number is None:
                number = self.next_number.get(repo, 1)
                self.next_number[repo] = number + 1
            else:
                self.next_number[repo] = max(self.next_number.get(repo, 1), number + 1)
            item = {
                "number": number,
                "title": title,
                "body": body,
                "state": state,
                "author": author,
                "closed_by": closed_by,
                "closed_at": closed_at,
                "labels": list(labels or []),
                "assignees": list(assignees or []),
                "html_url": "https://github.com/{}/issues/{}".format(repo, number),
                "is_pull_request": False,
            }
            self.issues.setdefault(repo, []).append(item)
            return copy.deepcopy(item)

    def add_pr(
        self,
        repo: str,
        *,
        number: int,
        title: str,
        body: str = "",
        state: str = "open",
        author: str = "shinaoka",
        head_ref: str = "deps/update",
    ) -> dict:
        with self.lock:
            item = {
                "number": number,
                "title": title,
                "body": body,
                "state": state,
                "author": author,
                "head_ref": head_ref,
                "html_url": "https://github.com/{}/pull/{}".format(repo, number),
                "is_pull_request": True,
            }
            self.pulls.setdefault(repo, []).append(item)
            return copy.deepcopy(item)

    def add_comment(self, repo: str, number: int, author: str, body: str) -> None:
        with self.lock:
            key = "{}#{}".format(repo, number)
            self.comments.setdefault(key, []).append({"author": author, "body": body})

    def get_repository(self, repo: str) -> dict:
        with self.lock:
            if repo not in self.repos:
                raise reconcile_mod.GitHubError("repo not found: {}".format(repo), status_code=404)
            return copy.deepcopy(self.repos[repo])

    def check_write_permission(self, repo: str) -> Tuple[bool, str]:
        with self.lock:
            return self.write_permission.get(repo, (True, "ok"))

    def get_default_branch_sha(self, repo: str, branch: Optional[str] = None) -> Optional[str]:
        with self.lock:
            return self.default_shas.get(repo)

    def list_issues(self, repo: str, state: str = "all") -> List[dict]:
        with self.lock:
            items = [copy.deepcopy(i) for i in self.issues.get(repo, [])]
            if state == "all":
                return items
            return [i for i in items if i["state"] == state]

    def list_pull_requests(self, repo: str, state: str = "open") -> List[dict]:
        with self.lock:
            items = [copy.deepcopy(p) for p in self.pulls.get(repo, [])]
            if state == "all":
                return items
            return [p for p in items if p["state"] == state]

    def get_issue(self, repo: str, number: int) -> Optional[dict]:
        with self.lock:
            for item in self.issues.get(repo, []):
                if item["number"] == int(number):
                    return copy.deepcopy(item)
            for item in self.pulls.get(repo, []):
                if item["number"] == int(number):
                    return copy.deepcopy(item)
            return None

    def list_issue_comments(self, repo: str, number: int) -> List[dict]:
        with self.lock:
            return copy.deepcopy(self.comments.get("{}#{}".format(repo, number), []))

    def create_issue(self, repo: str, title: str, body: str) -> dict:
        if self.create_delay_s > 0:
            time.sleep(self.create_delay_s)
        with self.lock:
            self.create_attempts += 1
            fault = self.create_fault
            if fault == "permission_denied":
                raise reconcile_mod.GitHubPermissionError(
                    "HTTP 403: Resource not accessible by integration (issues:write missing)"
                )
            if fault == "timeout_before_write":
                self.create_fault = None
                raise reconcile_mod.GitHubTimeoutError("timed out before server accepted create")
            created = self.add_issue(
                repo,
                title=title,
                body=body,
                state="open",
                author=self.automation_author,
            )
            self.write_log.append({"op": "create", "repo": repo, "number": created["number"], "title": title})
            if fault == "timeout_after_write":
                self.create_fault = None
                raise reconcile_mod.GitHubTimeoutError("client read timed out after issue created on server")
            return created

    def update_issue(
        self,
        repo: str,
        number: int,
        *,
        title: Optional[str] = None,
        body: Optional[str] = None,
        state: Optional[str] = None,
        state_reason: Optional[str] = None,
    ) -> dict:
        with self.lock:
            if self.update_fault == "permission_denied":
                raise reconcile_mod.GitHubPermissionError("HTTP 403: issues:write refused on PATCH")
            for item in self.issues.get(repo, []):
                if item["number"] == int(number):
                    if title is not None:
                        item["title"] = title
                    if body is not None:
                        item["body"] = body
                    if state is not None:
                        item["state"] = state
                        if state == "closed":
                            item["closed_by"] = self.automation_author
                            item["closed_at"] = "2026-12-23T00:00:00Z"
                        elif state == "open":
                            item["closed_by"] = None
                            item["closed_at"] = None
                    self.write_log.append(
                        {"op": "update", "repo": repo, "number": number, "state": state}
                    )
                    return copy.deepcopy(item)
            raise reconcile_mod.GitHubError("issue not found: {}#{}".format(repo, number), status_code=404)


def make_enrolled_config(enabled: bool = True, enrolled: bool = True) -> dict:
    cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["enabled"] = enabled
    cfg["scopes"]["public"]["enrolled"] = enrolled
    return cfg


def make_report(
    *,
    run_time: str = "2026-12-20T03:17:00Z",
    trigger: str = "daily",
    run_url: Optional[str] = "https://github.com/tensor4all/tensor4all-meta/actions/runs/1001",
    visibility: str = "public",
    complete: bool = True,
    consumers: Optional[List[dict]] = None,
    decisions: Optional[List[dict]] = None,
    checked: Optional[List[dict]] = None,
    missing: Optional[List[dict]] = None,
    unchanged: Optional[List[dict]] = None,
    tested: Optional[List[dict]] = None,
    untested: Optional[List[dict]] = None,
) -> dict:
    if consumers is None:
        consumers = [
            {
                "id": "tenferro-rs",
                "repository": "https://github.com/tensor4all/tenferro-rs.git",
                "sha": "1111111111111111111111111111111111111111",
                "root": ".",
                "configurations": [{"id": "linux-x86_64", "target": "x86_64-unknown-linux-gnu", "features": [], "default_features": True}],
                "lock_digest": "aaaa",
                "manifest_digest": "bbbb",
                "published": None,
                "published_probe": None,
            },
            {
                "id": "tensor4all-rs",
                "repository": "https://github.com/tensor4all/tensor4all-rs.git",
                "sha": "2222222222222222222222222222222222222222",
                "root": ".",
                "configurations": [{"id": "linux-x86_64", "target": "x86_64-unknown-linux-gnu", "features": [], "default_features": True}],
                "lock_digest": "cccc",
                "manifest_digest": "dddd",
                "published": None,
                "published_probe": None,
            },
            {
                "id": "tenferro-examples",
                "repository": "https://github.com/tensor4all/tenferro-examples.git",
                "sha": "3333333333333333333333333333333333333333",
                "root": ".",
                "configurations": [{"id": "linux-x86_64", "target": "x86_64-unknown-linux-gnu", "features": [], "default_features": True}],
                "lock_digest": "eeee",
                "manifest_digest": "ffff",
                "published": None,
                "published_probe": None,
            },
        ]
    return {
        "schema": 1,
        "kind": "stack-audit",
        "visibility": visibility,
        "run": {"time": run_time, "trigger": trigger, "url": run_url},
        "complete": complete,
        "frozen": {
            "cargo_version": "cargo 1.100.1 (test)",
            "registry_digest": "reg-digest-1",
            "policy_digest": "pol-digest-1",
            "inventory_digest": "inv-digest-1",
            "checker_digest": "chk-digest-1",
            "consumers": consumers,
        },
        "scopes": {
            "checked": checked if checked is not None else [
                {"consumer": c["id"], "configuration": c["configurations"][0]["id"]} for c in consumers
            ],
            "missing": missing or [],
            "unchanged": unchanged or [],
        },
        "coverage": {
            "tested": tested if tested is not None else [
                {"consumer": c["id"], "configuration": c["configurations"][0]["id"], "kind": "locked", "state": "clean"}
                for c in consumers
            ],
            "untested": untested or [],
        },
        "git_pins": [],
        "exceptions": [],
        "requirements": [],
        "decisions": decisions or [],
        "published_probes": [],
        "state": {"schema": 1},
    }


def make_split_decision(
    consumer: str,
    sha: str,
    *,
    configuration: str = "linux-x86_64",
    managed_name: str = "threadteam",
    reason_code: str = "confirmed_split",
    baseline_kind: str = "git",
    baseline_value: Optional[str] = None,
    canonical_ids: Optional[List[str]] = None,
    constraint_paths: Optional[List[List[str]]] = None,
    evidence: Optional[dict] = None,
    policy_id: Optional[str] = None,
    waiver: Optional[str] = None,
    proposed_version_set: Optional[dict] = None,
    verification_level: str = "checker",
    next_action: str = "resolve managed package identity split",
) -> dict:
    return {
        "run_url": "https://github.com/tensor4all/tensor4all-meta/actions/runs/1001",
        "run_time": "2026-12-20T03:17:00Z",
        "consumer": consumer,
        "consumer_sha": sha,
        "root": ".",
        "configuration": configuration,
        "target": "x86_64-unknown-linux-gnu",
        "baseline": {"kind": baseline_kind, "value": baseline_value or sha},
        "status": "actionable",
        "reason_code": reason_code,
        "managed_name": managed_name,
        "canonical_ids": canonical_ids or [
            "registry+https://github.com/rust-lang/crates.io-index#threadteam@0.6.1",
            "registry+https://github.com/rust-lang/crates.io-index#threadteam@0.7.4",
        ],
        "constraint_paths": constraint_paths or [
            ["{}@0.1.0".format(consumer), "colmat@0.36.0", "threadteam@0.6.1"],
            ["{}@0.1.0".format(consumer), "strided@0.19.0", "threadteam@0.7.4"],
        ],
        "evidence": evidence or {"source_only": False},
        "waiver": waiver,
        "policy_id": policy_id,
        "proposed_version_set": proposed_version_set or {},
        "verification_level": verification_level,
        "next_action": next_action,
    }


class TestStackReconcile(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Dry-run default, enrollment gates, disable switch, permissions

    def test_dry_run_default_and_disable_switches(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config(enabled=True, enrolled=True)
        report = make_report(
            decisions=[make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])],
            tested=[{"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"}],
        )

        # Default dry_run=True -> plans create, executes zero writes.
        plan, _ = reconcile_mod.reconcile(report, cfg, client)
        self.assertEqual(plan["mode"], "dry-run")
        self.assertFalse(plan["writes_allowed"])
        self.assertEqual(plan["writes_executed"], 0)
        self.assertEqual(len(client.write_log), 0)
        self.assertEqual(plan["actions"][0]["action"], "create")
        self.assertFalse(plan["actions"][0]["executed"])

        # Config enabled=False blocks writes even when dry_run=False.
        cfg_disabled = make_enrolled_config(enabled=False, enrolled=True)
        plan2, _ = reconcile_mod.reconcile(report, cfg_disabled, client, dry_run=False)
        self.assertFalse(plan2["writes_allowed"])
        self.assertIn("disabled_by_config", plan2["write_block_reasons"])
        self.assertEqual(len(client.write_log), 0)

        # Scope enrolled=False blocks writes even when enabled=True and dry_run=False.
        cfg_unenrolled = make_enrolled_config(enabled=True, enrolled=False)
        plan3, _ = reconcile_mod.reconcile(report, cfg_unenrolled, client, dry_run=False)
        self.assertFalse(plan3["writes_allowed"])
        self.assertIn("scope_not_enrolled", plan3["write_block_reasons"])
        self.assertEqual(len(client.write_log), 0)

        # Explicit --disable switch blocks writes even when enabled+enrolled+apply.
        plan4, _ = reconcile_mod.reconcile(report, cfg, client, dry_run=False, disabled=True)
        self.assertFalse(plan4["writes_allowed"])
        self.assertIn("disabled_by_flag", plan4["write_block_reasons"])
        self.assertEqual(len(client.write_log), 0)

        # STACK_NOTIFICATIONS_DISABLED environment kill switch blocks writes even without --disable.
        for env_val in ("1", "true", " YES "):
            with unittest.mock.patch.dict(os.environ, {"STACK_NOTIFICATIONS_DISABLED": env_val}):
                plan_env, _ = reconcile_mod.reconcile(report, cfg, client, dry_run=False, disabled=False)
                self.assertEqual(plan_env["mode"], "dry-run")
                self.assertFalse(plan_env["writes_allowed"])
                self.assertIn("disabled_by_flag", plan_env["write_block_reasons"])
                self.assertEqual(plan_env["writes_executed"], 0)
        self.assertEqual(len(client.write_log), 0)

        # Non-truthy STACK_NOTIFICATIONS_DISABLED ("0") does not trigger disabled_by_flag.
        with unittest.mock.patch.dict(os.environ, {"STACK_NOTIFICATIONS_DISABLED": "0"}):
            plan_zero, _ = reconcile_mod.reconcile(report, cfg, client, dry_run=True, disabled=False)
            self.assertNotIn("disabled_by_flag", plan_zero["write_block_reasons"])

        # Checked-in stack/notifications.json defaults to disabled & unenrolled.
        checked_in = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertFalse(checked_in["enabled"])
        self.assertFalse(checked_in["scopes"]["public"]["enrolled"])

    def test_missing_permissions_preflight_and_403_on_write(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config(enabled=True, enrolled=True)
        report = make_report(
            decisions=[make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])],
        )

        # Case 1: Preflight check reports missing issues:write permission.
        client.write_permission["tensor4all/tensor4all-meta"] = (False, "missing issues:write on tensor4all/tensor4all-meta")
        plan, _ = reconcile_mod.reconcile(report, cfg, client, dry_run=False)
        self.assertEqual(plan["status"], "permission_error")
        self.assertEqual(plan["writes_executed"], 0)
        self.assertEqual(len(client.write_log), 0)
        self.assertIn("missing issues:write", plan["permission_errors"][0]["error"])

        # Case 2: Preflight passes, but POST /issues returns 403 Forbidden.
        client.write_permission["tensor4all/tensor4all-meta"] = (True, "ok")
        client.create_fault = "permission_denied"
        plan2, _ = reconcile_mod.reconcile(report, cfg, client, dry_run=False)
        self.assertEqual(plan2["status"], "permission_error")
        self.assertEqual(plan2["actions"][0]["action"], "error")
        self.assertEqual(plan2["actions"][0]["reason"], "permission_denied")
        self.assertIn("403", plan2["actions"][0]["error"])
        self.assertEqual(len(client.write_log), 0)

    # ------------------------------------------------------------------
    # 2. Identical replay -> zero writes + stable key invariance

    def test_identical_replay_zero_writes_and_key_invariance(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        d1 = make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])
        report1 = make_report(run_time="2026-12-20T03:00:00Z", run_url="https://example/run/1", decisions=[d1])

        plan1, state = reconcile_mod.reconcile(report1, cfg, client, dry_run=False)
        self.assertEqual(plan1["writes_executed"], 1)
        self.assertEqual(plan1["actions"][0]["action"], "create")
        key1 = plan1["actions"][0]["incident_key"]
        id1 = plan1["actions"][0]["incident_id"]

        # Exact replay with newer timestamp and new run URL -> ZERO writes.
        report2 = make_report(run_time="2026-12-20T06:00:00Z", run_url="https://example/run/2", decisions=[copy.deepcopy(d1)])
        plan2, state = reconcile_mod.reconcile(report2, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan2["writes_executed"], 0)
        self.assertEqual(plan2["actions"][0]["action"], "noop")
        self.assertEqual(plan2["actions"][0]["reason"], "unchanged_fingerprint")
        self.assertEqual(len(client.write_log), 1)

        # Stable key excludes SHA, detected versions, run times and machine paths.
        d_changed_meta = make_split_decision(
            "tenferro-rs",
            "9999999999999999999999999999999999999999",
            canonical_ids=["registry#threadteam@0.6.9", "registry#threadteam@0.8.0"],
        )
        _, key2, id2 = reconcile_mod.compute_incident_key("public", d_changed_meta)
        self.assertEqual(key1, key2)
        self.assertEqual(id1, id2)
        self.assertNotIn("1111111", key1)
        self.assertNotIn("0.6.1", key1)
        self.assertNotIn("2026-12-20", key1)

    # ------------------------------------------------------------------
    # 3. Concurrent runs serialized per destination (no duplicate creates)

    def test_concurrent_runs_serialized_no_duplicate_create(self):
        client = MockGitHubClient()
        client.create_delay_s = 0.08
        cfg = make_enrolled_config()
        report = make_report(
            decisions=[make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])],
        )

        results: List[dict] = []
        errors: List[Exception] = []

        def worker():
            try:
                plan, _ = reconcile_mod.reconcile(copy.deepcopy(report), copy.deepcopy(cfg), client, dry_run=False)
                results.append(plan)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        actions = sorted(r["actions"][0]["action"] for r in results)
        self.assertEqual(actions, ["create", "noop"])
        self.assertEqual(sum(r["writes_executed"] for r in results), 1)
        self.assertEqual(len(client.list_issues("tensor4all/tensor4all-meta", state="all")), 1)

    # ------------------------------------------------------------------
    # 4. Create timeout -> recheck before retry

    def test_create_timeout_rechecks_before_retry(self):
        # Case A: Issue actually landed before client timed out -> zero duplicate create!
        client_a = MockGitHubClient()
        client_a.create_fault = "timeout_after_write"
        cfg = make_enrolled_config()
        report = make_report(
            decisions=[make_split_decision("tenferro-rs", client_a.default_shas["tensor4all/tenferro-rs"])],
        )
        plan_a, _ = reconcile_mod.reconcile(report, cfg, client_a, dry_run=False)
        self.assertEqual(plan_a["actions"][0]["action"], "create")
        self.assertTrue(plan_a["actions"][0]["executed"])
        self.assertEqual(plan_a["actions"][0]["reason"], "created_recovered_after_timeout")
        self.assertEqual(client_a.create_attempts, 1)
        self.assertEqual(len(client_a.list_issues("tensor4all/tensor4all-meta")), 1)

        # Case B: Issue did NOT land -> recheck finds nothing, retries once, succeeds cleanly.
        client_b = MockGitHubClient()
        client_b.create_fault = "timeout_before_write"
        plan_b, _ = reconcile_mod.reconcile(report, cfg, client_b, dry_run=False)
        self.assertEqual(plan_b["actions"][0]["action"], "create")
        self.assertTrue(plan_b["actions"][0]["executed"])
        self.assertEqual(plan_b["actions"][0]["reason"], "created_after_timeout_retry")
        self.assertEqual(client_b.create_attempts, 2)
        self.assertEqual(len(client_b.list_issues("tensor4all/tensor4all-meta")), 1)

    # ------------------------------------------------------------------
    # 5. Stale SHA and out-of-order run rejection

    def test_stale_sha_and_out_of_order_run_skipped(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()

        # Stale SHA: default branch moved on since audit ran.
        stale_report = make_report(
            decisions=[make_split_decision("tenferro-rs", "0000000000000000000000000000000000000000")],
        )
        plan_stale, state = reconcile_mod.reconcile(stale_report, cfg, client, dry_run=False)
        self.assertEqual(plan_stale["writes_executed"], 0)
        self.assertEqual(plan_stale["actions"][0]["action"], "skip")
        self.assertEqual(plan_stale["actions"][0]["reason"], "stale_consumer_sha")

        # Fresh run at T=12:00 succeeds.
        fresh_report = make_report(
            run_time="2026-12-20T12:00:00Z",
            decisions=[make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])],
        )
        plan_ok, state = reconcile_mod.reconcile(fresh_report, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_ok["writes_executed"], 1)

        # Older run at T=06:00 arrives out of order -> skipped with zero writes!
        older_report = make_report(
            run_time="2026-12-20T06:00:00Z",
            decisions=[
                make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"]),
                make_split_decision("tensor4all-rs", client.default_shas["tensor4all/tensor4all-rs"]),
            ],
        )
        plan_ooo, _ = reconcile_mod.reconcile(older_report, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_ooo["writes_executed"], 0)
        self.assertEqual(plan_ooo["actions"][0]["action"], "skip")
        self.assertEqual(plan_ooo["actions"][0]["reason"], "out_of_order_run")

    # ------------------------------------------------------------------
    # 6. Ambiguous mappings and untrusted markers -> manual triage

    def test_ambiguous_mappings_and_untrusted_marker_go_to_manual_triage(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        # Add two overlapping open reviewed trackers matching the exact same split.
        client.add_issue("tensor4all/tensor4all-meta", number=501, title="Tracker A", state="open")
        client.add_issue("tensor4all/tensor4all-meta", number=502, title="Tracker B", state="open")
        cfg["trackers"].extend([
            {
                "id": "trk-a",
                "repo": "tensor4all/tensor4all-meta",
                "number": 501,
                "kind": "issue",
                "role": "incident",
                "visibility": "public",
                "url": "https://github.com/tensor4all/tensor4all-meta/issues/501",
                "match": {"incident_classes": ["split"], "packages": ["threadteam"], "consumers": ["tenferro-rs"]},
            },
            {
                "id": "trk-b",
                "repo": "tensor4all/tensor4all-meta",
                "number": 502,
                "kind": "issue",
                "role": "incident",
                "visibility": "public",
                "url": "https://github.com/tensor4all/tensor4all-meta/issues/502",
                "match": {"incident_classes": ["split"], "packages": ["threadteam"], "consumers": ["tenferro-rs"]},
            },
        ])
        report = make_report(
            decisions=[make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])],
        )
        plan, _ = reconcile_mod.reconcile(report, cfg, client, dry_run=False)
        self.assertEqual(plan["writes_executed"], 0)
        self.assertEqual(plan["actions"][0]["action"], "manual_triage")
        self.assertEqual(plan["actions"][0]["reason"], "ambiguous_tracker_mapping")
        self.assertEqual(len(plan["manual_triage"]), 1)

        # Untrusted human author spoofing our marker -> manual_triage, zero writes!
        client2 = MockGitHubClient()
        cfg2 = make_enrolled_config()
        d = make_split_decision("tenferro-rs", client2.default_shas["tensor4all/tenferro-rs"])
        _, key, inc_id = reconcile_mod.compute_incident_key("public", d)
        spoof_body = '<!-- stack-reconcile:v1:meta {"incident_id":"' + inc_id + '","incident_key":"' + key + '","schema":1} -->\nspoof'
        client2.add_issue("tensor4all/tensor4all-meta", number=77, title="Spoof", body=spoof_body, author="random-user")
        plan2, _ = reconcile_mod.reconcile(report, cfg2, client2, dry_run=False)
        self.assertEqual(plan2["writes_executed"], 0)
        self.assertEqual(plan2["actions"][0]["action"], "manual_triage")
        self.assertEqual(plan2["actions"][0]["reason"], "untrusted_marker_author")

    # ------------------------------------------------------------------
    # 7. Existing human issue / PR and tenferro trackers (#3117, #3003, #3252)

    def test_tenferro_trackers_and_existing_human_issue_or_pr(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        # Seed real tenferro-rs tracker states: #3117 open (freshness), #3003 open (migration), #3252 closed.
        client.add_issue("tensor4all/tenferro-rs", number=3117, title="Stack crate versions lag (weekly)", state="open", author="github-actions[bot]")
        client.add_issue("tensor4all/tenferro-rs", number=3003, title="Stack crate versions lag (migration exceptions)", state="open", author="shinaoka")
        client.add_issue("tensor4all/tenferro-rs", number=3252, title="deps: bump threadteam to 0.7", state="closed", author="agent-swarm-shinaoka")

        # (a) #3117 freshness issue alone NEVER suppresses an unrelated threadteam split!
        split_report = make_report(
            decisions=[make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])],
        )
        plan_split, _ = reconcile_mod.reconcile(split_report, cfg, client, dry_run=False)
        self.assertEqual(plan_split["writes_executed"], 1)
        self.assertEqual(plan_split["actions"][0]["action"], "create")

        # (b) #3003 covers tenferro-rs overdue_migration for threadteam -> link_existing, zero writes!
        mig_dec = make_split_decision(
            "tenferro-rs",
            client.default_shas["tensor4all/tenferro-rs"],
            reason_code="overdue_migration",
            policy_id="threadteam-0.7-migration",
        )
        mig_report = make_report(decisions=[mig_dec])
        plan_mig, _ = reconcile_mod.reconcile(mig_report, cfg, client, dry_run=False)
        self.assertEqual(plan_mig["writes_executed"], 0)
        self.assertEqual(plan_mig["actions"][0]["action"], "link_existing")
        self.assertEqual(plan_mig["actions"][0]["linked_tracker"]["number"], 3003)

        # (c) #3252 is closed -> does NOT suppress an active overdue_migration for policy threadteam-0.7-tenferro-pin!
        client_closed = MockGitHubClient()
        client_closed.add_issue("tensor4all/tenferro-rs", number=3252, title="deps: bump threadteam", state="closed")
        cfg_3252 = make_enrolled_config()
        # Keep only #3252 tracker to test closed-tracker non-suppression specifically.
        cfg_3252["trackers"] = [t for t in cfg_3252["trackers"] if t["number"] == 3252]
        dec_3252 = make_split_decision(
            "tenferro-rs",
            client_closed.default_shas["tensor4all/tenferro-rs"],
            reason_code="overdue_migration",
            policy_id="threadteam-0.7-tenferro-pin",
        )
        plan_3252, _ = reconcile_mod.reconcile(make_report(decisions=[dec_3252]), cfg_3252, client_closed, dry_run=False)
        self.assertEqual(plan_3252["writes_executed"], 1)
        self.assertEqual(plan_3252["actions"][0]["action"], "create")

        # (d) Unmapped existing human issue covering finding -> link_existing, zero writes!
        client_human = MockGitHubClient()
        client_human.add_issue(
            "tensor4all/tensor4all-meta",
            number=901,
            title="threadteam split in tensor4all-rs",
            body="Investigating duplicate threadteam versions in tensor4all-rs.",
            author="shinaoka",
        )
        rep_t4a = make_report(
            decisions=[make_split_decision("tensor4all-rs", client_human.default_shas["tensor4all/tensor4all-rs"])],
        )
        plan_h, _ = reconcile_mod.reconcile(rep_t4a, make_enrolled_config(), client_human, dry_run=False)
        self.assertEqual(plan_h["writes_executed"], 0)
        self.assertEqual(plan_h["actions"][0]["action"], "link_existing")
        self.assertEqual(plan_h["actions"][0]["reason"], "covered_by_existing_human_issue")

        # (e) Matching open update PR in consumer repo -> link_existing, zero writes!
        client_pr = MockGitHubClient()
        client_pr.add_pr(
            "tensor4all/tenferro-examples",
            number=42,
            title="deps: update threadteam to 0.7.4 to fix split",
            head_ref="deps/threadteam-0.7",
            author="shinaoka",
        )
        rep_ex = make_report(
            decisions=[make_split_decision("tenferro-examples", client_pr.default_shas["tensor4all/tenferro-examples"])],
        )
        plan_pr, _ = reconcile_mod.reconcile(rep_ex, make_enrolled_config(), client_pr, dry_run=False)
        self.assertEqual(plan_pr["writes_executed"], 0)
        self.assertEqual(plan_pr["actions"][0]["action"], "link_existing")
        self.assertEqual(plan_pr["actions"][0]["reason"], "covered_by_existing_human_pr")
        self.assertEqual(plan_pr["actions"][0]["linked_tracker"]["number"], 42)

        # (f) Explicitly attached pre-existing issue via incident_key -> link_existing, zero writes!
        client_att = MockGitHubClient()
        client_att.add_issue("tensor4all/tensor4all-meta", number=888, title="Custom maintainer issue", state="open")
        d_att = make_split_decision("tenferro-examples", client_att.default_shas["tensor4all/tenferro-examples"])
        _, key_att, _ = reconcile_mod.compute_incident_key("public", d_att)
        cfg_att = make_enrolled_config()
        cfg_att["trackers"].append({
            "id": "attached-888",
            "repo": "tensor4all/tensor4all-meta",
            "number": 888,
            "kind": "issue",
            "role": "incident",
            "visibility": "public",
            "url": "https://github.com/tensor4all/tensor4all-meta/issues/888",
            "incident_key": key_att,
        })
        plan_att, _ = reconcile_mod.reconcile(make_report(decisions=[d_att]), cfg_att, client_att, dry_run=False)
        self.assertEqual(plan_att["writes_executed"], 0)
        self.assertEqual(plan_att["actions"][0]["action"], "link_existing")
        self.assertEqual(plan_att["actions"][0]["linked_tracker"]["number"], 888)

    # ------------------------------------------------------------------
    # 8. Cross-repo fan-out consolidated into one tensor4all-meta issue

    def test_cross_repo_fanout_consolidated_into_single_issue(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        # Partial tracker #3003 covers only tenferro-rs, NOT tensor4all-rs or tenferro-examples.
        client.add_issue("tensor4all/tenferro-rs", number=3003, title="migration exceptions", state="open")
        decisions = [
            make_split_decision(
                "tenferro-rs",
                client.default_shas["tensor4all/tenferro-rs"],
                reason_code="overdue_migration",
                policy_id="threadteam-0.7-migration",
                proposed_version_set={"colmat": ["0.37.0"], "threadteam": ["0.7.4"]},
                verification_level="resolver+checker",
            ),
            make_split_decision(
                "tensor4all-rs",
                client.default_shas["tensor4all/tensor4all-rs"],
                reason_code="overdue_migration",
                policy_id="threadteam-0.7-migration",
                proposed_version_set={"colmat": ["0.37.0"], "threadteam": ["0.7.4"]},
                verification_level="resolver+checker",
            ),
            make_split_decision(
                "tenferro-examples",
                client.default_shas["tensor4all/tenferro-examples"],
                reason_code="overdue_migration",
                policy_id="threadteam-0.7-migration",
                proposed_version_set={"colmat": ["0.37.0"], "threadteam": ["0.7.4"]},
                verification_level="resolver+checker",
            ),
        ]
        plan, _ = reconcile_mod.reconcile(make_report(decisions=decisions), cfg, client, dry_run=False)
        self.assertEqual(plan["writes_executed"], 1)
        self.assertEqual(len(client.list_issues("tensor4all/tensor4all-meta")), 1)
        # Zero issues opened in consumer repos (no cross-repo fan-out!).
        self.assertEqual(len(client.list_issues("tensor4all/tensor4all-rs")), 0)
        self.assertEqual(len(client.list_issues("tensor4all/tenferro-examples")), 0)
        body = client.list_issues("tensor4all/tensor4all-meta")[0]["body"]
        self.assertIn("tenferro-rs", body)
        self.assertIn("tensor4all-rs", body)
        self.assertIn("tenferro-examples", body)
        # Partial tracker #3003 is linked inside the consolidated issue.
        self.assertIn("https://github.com/tensor4all/tenferro-rs/issues/3003", body)
        # Suggested resolution is explicitly distinguished from a tested fix.
        self.assertIn("is **not** a tested fix", body)

    # ------------------------------------------------------------------
    # 9. Human edits, manual closure, explicit reset, and auto-close recurrence

    def test_human_edits_preserved_and_prevent_auto_close(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        d1 = make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])
        d2 = make_split_decision("tensor4all-rs", client.default_shas["tensor4all/tensor4all-rs"])

        # Create issue.
        plan1, state = reconcile_mod.reconcile(
            make_report(run_time="2026-12-20T03:00:00Z", decisions=[d1, d2]), cfg, client, dry_run=False
        )
        issue_num = plan1["actions"][0]["issue_number"]

        # Human adds notes ABOVE and BELOW the bot-owned section.
        human_top = "Maintainer triage note: coordinating with release team.\n\n"
        human_bottom = "\n\nHuman follow-up: waiting on benchmark run."
        raw_issue = client.issues["tensor4all/tensor4all-meta"][0]
        raw_issue["body"] = human_top + raw_issue["body"] + human_bottom

        # Material change (tensor4all-rs fixed) updates ONLY the bot-owned section!
        plan2, state = reconcile_mod.reconcile(
            make_report(run_time="2026-12-21T03:00:00Z", decisions=[d1]), cfg, client, dry_run=False, state=state
        )
        self.assertEqual(plan2["actions"][0]["action"], "update")
        self.assertTrue(plan2["actions"][0]["executed"])
        updated_body = client.issues["tensor4all/tensor4all-meta"][0]["body"]
        self.assertTrue(updated_body.startswith(human_top))
        self.assertTrue(updated_body.endswith(human_bottom))

        # Two complete clean scheduled scans >= 24h apart -> NOT auto-closed because human edited it!
        clean1 = make_report(run_time="2026-12-22T03:00:00Z", trigger="daily", decisions=[])
        clean2 = make_report(run_time="2026-12-23T05:00:00Z", trigger="daily", decisions=[])
        _, state = reconcile_mod.reconcile(clean1, cfg, client, dry_run=False, state=state)
        plan_clean2, state = reconcile_mod.reconcile(clean2, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_clean2["writes_executed"], 0)
        self.assertEqual(plan_clean2["actions"][0]["action"], "skip")
        self.assertEqual(plan_clean2["actions"][0]["reason"], "recovery_verified_needs_manual_close_touched")
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "open")

        # Human edits INSIDE bot-owned section -> reconciler refuses to overwrite!
        raw_issue["body"] = raw_issue["body"].replace("## Effect", "## Effect (human edited)")
        plan_edited, _ = reconcile_mod.reconcile(
            make_report(run_time="2026-12-24T03:00:00Z", decisions=[d1, d2]), cfg, client, dry_run=False, state=state
        )
        self.assertEqual(plan_edited["writes_executed"], 0)
        self.assertEqual(plan_edited["actions"][0]["reason"], "human_edited_bot_section")
        self.assertIn("## Effect (human edited)", client.issues["tensor4all/tensor4all-meta"][0]["body"])

    def test_auto_close_blocked_by_human_comment_title_edit_labels_and_assignees(self):
        cfg = make_enrolled_config()

        def create_and_touch(touch_fn, *, material_update_after_touch: bool = False):
            client = MockGitHubClient()
            d1 = make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])
            d2 = make_split_decision("tensor4all-rs", client.default_shas["tensor4all/tensor4all-rs"])
            plan1, state = reconcile_mod.reconcile(
                make_report(run_time="2026-12-20T03:00:00Z", trigger="daily", decisions=[d1, d2]),
                cfg,
                client,
                dry_run=False,
            )
            issue_num = plan1["actions"][0]["issue_number"]
            touch_fn(client, issue_num)
            if material_update_after_touch:
                plan_upd, state = reconcile_mod.reconcile(
                    make_report(run_time="2026-12-21T03:00:00Z", trigger="daily", decisions=[d1]),
                    cfg,
                    client,
                    dry_run=False,
                    state=state,
                )
                self.assertEqual(plan_upd["actions"][0]["action"], "update")
            _, state = reconcile_mod.reconcile(
                make_report(run_time="2026-12-22T03:00:00Z", trigger="daily", decisions=[]),
                cfg,
                client,
                dry_run=False,
                state=state,
            )
            plan_final, _ = reconcile_mod.reconcile(
                make_report(run_time="2026-12-23T05:00:00Z", trigger="daily", decisions=[]),
                cfg,
                client,
                dry_run=False,
                state=state,
            )
            return client, issue_num, plan_final

        # 1. Human comment blocks auto-close.
        c_cmt, num_cmt, p_cmt = create_and_touch(
            lambda cl, num: cl.add_comment("tensor4all/tensor4all-meta", num, "shinaoka", "Investigating upstream.")
        )
        self.assertEqual(p_cmt["writes_executed"], 0)
        self.assertEqual(p_cmt["actions"][0]["action"], "skip")
        self.assertEqual(p_cmt["actions"][0]["reason"], "recovery_verified_needs_manual_close_touched")
        self.assertIn("issue has 1 human comment(s)", p_cmt["actions"][0]["details"]["touch_reasons"])
        self.assertEqual(c_cmt.get_issue("tensor4all/tensor4all-meta", num_cmt)["state"], "open")

        # 2. Human title edit blocks auto-close (even if a material bot update occurred afterwards).
        def edit_title(cl, _num):
            cl.issues["tensor4all/tensor4all-meta"][0]["title"] = "[stack] human-edited title"

        c_title, num_title, p_title = create_and_touch(edit_title, material_update_after_touch=True)
        self.assertEqual(p_title["writes_executed"], 0)
        self.assertEqual(p_title["actions"][0]["action"], "skip")
        self.assertEqual(p_title["actions"][0]["reason"], "recovery_verified_needs_manual_close_touched")
        self.assertIn("issue title was edited", p_title["actions"][0]["details"]["touch_reasons"])
        self.assertEqual(c_title.get_issue("tensor4all/tensor4all-meta", num_title)["state"], "open")

        # 3. Added labels block auto-close.
        def add_label(cl, _num):
            cl.issues["tensor4all/tensor4all-meta"][0]["labels"] = ["triage"]

        c_lbl, num_lbl, p_lbl = create_and_touch(add_label)
        self.assertEqual(p_lbl["writes_executed"], 0)
        self.assertEqual(p_lbl["actions"][0]["action"], "skip")
        self.assertEqual(p_lbl["actions"][0]["reason"], "recovery_verified_needs_manual_close_touched")
        self.assertIn("issue has labels (triage)", p_lbl["actions"][0]["details"]["touch_reasons"])
        self.assertEqual(c_lbl.get_issue("tensor4all/tensor4all-meta", num_lbl)["state"], "open")

        # 4. Added assignees block auto-close.
        def add_assignee(cl, _num):
            cl.issues["tensor4all/tensor4all-meta"][0]["assignees"] = ["shinaoka"]

        c_asg, num_asg, p_asg = create_and_touch(add_assignee)
        self.assertEqual(p_asg["writes_executed"], 0)
        self.assertEqual(p_asg["actions"][0]["action"], "skip")
        self.assertEqual(p_asg["actions"][0]["reason"], "recovery_verified_needs_manual_close_touched")
        self.assertIn("issue has assignees", p_asg["actions"][0]["details"]["touch_reasons"])
        self.assertEqual(c_asg.get_issue("tensor4all/tensor4all-meta", num_asg)["state"], "open")

        # 5. Bot-only comment (automation_author) does NOT block auto-close.
        c_bot, num_bot, p_bot = create_and_touch(
            lambda cl, num: cl.add_comment("tensor4all/tensor4all-meta", num, "github-actions[bot]", "Automated note.")
        )
        self.assertEqual(p_bot["writes_executed"], 1)
        self.assertEqual(p_bot["actions"][0]["action"], "close")
        self.assertEqual(c_bot.get_issue("tensor4all/tensor4all-meta", num_bot)["state"], "closed")

    def test_manual_closure_never_reopened_until_explicit_reset(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        d1 = make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])

        plan1, state = reconcile_mod.reconcile(
            make_report(run_time="2026-12-20T03:00:00Z", decisions=[d1]), cfg, client, dry_run=False
        )
        ikey = plan1["actions"][0]["incident_key"]
        issue = client.issues["tensor4all/tensor4all-meta"][0]
        # Never assigned or labeled ai-ready.
        self.assertEqual(issue["assignees"], [])
        self.assertEqual(issue["labels"], [])

        # Human manually closes the issue.
        issue["state"] = "closed"
        issue["closed_by"] = "shinaoka"
        issue["closed_at"] = "2026-12-20T12:00:00Z"

        # Next run still sees the split -> NEVER reopens, surfaces manual closure!
        plan2, state = reconcile_mod.reconcile(
            make_report(run_time="2026-12-21T03:00:00Z", decisions=[d1]), cfg, client, dry_run=False, state=state
        )
        self.assertEqual(plan2["writes_executed"], 0)
        self.assertEqual(plan2["actions"][0]["reason"], "manually_closed_awaiting_reset")
        self.assertEqual(len(plan2["manual_closures"]), 1)
        self.assertEqual(issue["state"], "closed")

        # Maintainer adds explicit reset -> opens a new issue (does not reopen the manually closed one).
        cfg["manual_closure_resets"].append({"incident_key": ikey, "reset_after": "2026-12-21T06:00:00Z"})
        plan3, _ = reconcile_mod.reconcile(
            make_report(run_time="2026-12-21T07:00:00Z", decisions=[d1]), cfg, client, dry_run=False, state=state
        )
        self.assertEqual(plan3["writes_executed"], 1)
        self.assertEqual(plan3["actions"][0]["action"], "create")
        self.assertEqual(issue["state"], "closed")

    def test_auto_close_then_confirmed_recurrence_reopens_same_issue(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        d1 = make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])

        plan1, state = reconcile_mod.reconcile(
            make_report(run_time="2026-12-20T03:00:00Z", decisions=[d1]), cfg, client, dry_run=False
        )
        issue_num = plan1["actions"][0]["issue_number"]

        # Two clean scheduled scans >= 24h apart -> auto-close.
        _, state = reconcile_mod.reconcile(
            make_report(run_time="2026-12-21T03:00:00Z", trigger="daily", decisions=[]),
            cfg, client, dry_run=False, state=state,
        )
        plan_close, state = reconcile_mod.reconcile(
            make_report(run_time="2026-12-22T04:00:00Z", trigger="daily", decisions=[]),
            cfg, client, dry_run=False, state=state,
        )
        self.assertEqual(plan_close["actions"][0]["action"], "close")
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "closed")

        # Confirmed recurrence -> reopens the SAME issue (no duplicate created!).
        plan_reopen, _ = reconcile_mod.reconcile(
            make_report(run_time="2026-12-23T04:00:00Z", trigger="daily", decisions=[d1]),
            cfg, client, dry_run=False, state=state,
        )
        self.assertEqual(plan_reopen["writes_executed"], 1)
        self.assertEqual(plan_reopen["actions"][0]["action"], "reopen")
        self.assertEqual(plan_reopen["actions"][0]["issue_number"], issue_num)
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "open")
        self.assertEqual(len(client.list_issues("tensor4all/tensor4all-meta", state="all")), 1)

    # ------------------------------------------------------------------
    # 10. Private-scope withholding, destination check, and redaction

    def test_private_scope_destination_enforcement_and_public_redaction(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        cfg["private_packages"] = ["secret-internal-gemm"]
        cfg["scopes"]["private-bad"] = {
            "visibility": "private",
            "enrolled": True,
            "destination": "tensor4all/tensor4all-meta",  # PUBLIC repo -> MUST FAIL!
            "destination_visibility": "private",
            "consumers": ["internal-app"],
            "consumer_repositories": {
                "internal-app": "tensor4all/secret-internal-repo",
            },
        }
        cfg["scopes"]["private-missing"] = {
            "visibility": "private",
            "enrolled": True,
            "destination": None,
            "destination_visibility": "private",
            "consumers": ["internal-app"],
        }
        # Matches real #198 scripts/stack/audit.py frozen.consumers[] schema (no per-consumer scope field).
        priv_consumer = {
            "id": "internal-app",
            "repository": "https://github.com/tensor4all/secret-internal-repo.git",
            "sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "root": ".",
            "configurations": [{"id": "linux-x86_64", "target": "x86_64-unknown-linux-gnu", "features": [], "default_features": True}],
            "lock_digest": "1234",
            "manifest_digest": "5678",
            "published": None,
            "published_probe": None,
        }
        priv_report = make_report(
            visibility="private",
            consumers=[priv_consumer],
            decisions=[make_split_decision("internal-app", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", managed_name="secret-internal-gemm")],
        )

        # Missing private destination -> withheld and scope fails explicitly with zero leaks!
        p_miss, _ = reconcile_mod.reconcile(priv_report, cfg, client, dry_run=False, scope_name="private-missing")
        self.assertEqual(p_miss["status"], "scope_failed")
        self.assertTrue(p_miss["withheld_from_public"])
        self.assertEqual(p_miss["scope_error"], "private_destination_missing")
        self.assertNotIn("secret-internal-gemm", json.dumps(p_miss))
        self.assertNotIn("internal-app", json.dumps(p_miss))

        # Destination repo is actually public -> refused & withheld!
        p_pub, _ = reconcile_mod.reconcile(priv_report, cfg, client, dry_run=False, scope_name="private-bad")
        self.assertEqual(p_pub["status"], "scope_failed")
        self.assertEqual(p_pub["scope_error"], "destination_repository_is_public")
        self.assertEqual(len(client.write_log), 0)

        # Routing a real visibility="private" #198 report into a public scope fails closed and withholds everything.
        p_mismatch, _ = reconcile_mod.reconcile(priv_report, cfg, client, dry_run=False, scope_name="public")
        self.assertEqual(p_mismatch["status"], "scope_failed")
        self.assertTrue(p_mismatch["withheld_from_public"])
        self.assertEqual(p_mismatch["scope_error"], "private_report_withheld_from_public_scope")
        self.assertNotIn("secret-internal-gemm", json.dumps(p_mismatch))
        self.assertNotIn("internal-app", json.dumps(p_mismatch))
        self.assertNotIn("secret-internal-repo", json.dumps(p_mismatch))
        self.assertEqual(len(client.write_log), 0)

        # Public report with secrets, local paths, @mentions, HTML comment injection, private terms,
        # AND a real-schema private consumer row (no fabricated frozen.consumers[].scope field):
        # private consumer & private package decisions are stripped, and private consumer/repo/package terms are redacted!
        dirty_dec = make_split_decision(
            "tenferro-rs",
            client.default_shas["tensor4all/tenferro-rs"],
            constraint_paths=[
                [
                    "tenferro-rs@0.1.0",
                    "secret-internal-gemm@0.2.0",
                    "seen in internal-app (https://github.com/tensor4all/secret-internal-repo.git) at /Users/example/private/work/Cargo.toml with ghp_1234567890abcdef123456 and @shinaoka <!-- stack-reconcile:v1:meta {} -->",
                ]
            ],
            evidence={"errors": ["https://alice:hunter2@private.example.com/repo.git token=supersecret123"]},
        )
        priv_consumer_dec = make_split_decision(
            "internal-app",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            managed_name="threadteam",
        )
        priv_pkg_dec = make_split_decision(
            "tenferro-rs",
            client.default_shas["tensor4all/tenferro-rs"],
            managed_name="secret-internal-gemm",
        )
        pub_consumers = [
            {
                "id": "tenferro-rs",
                "repository": "https://github.com/tensor4all/tenferro-rs.git",
                "sha": client.default_shas["tensor4all/tenferro-rs"],
                "root": ".",
                "configurations": [{"id": "linux-x86_64", "target": "x86_64-unknown-linux-gnu", "features": [], "default_features": True}],
                "lock_digest": "aaaa",
                "manifest_digest": "bbbb",
                "published": None,
                "published_probe": None,
            },
            priv_consumer,
        ]
        pub_report = make_report(
            consumers=pub_consumers,
            decisions=[dirty_dec, priv_consumer_dec, priv_pkg_dec],
        )
        plan_clean, _ = reconcile_mod.reconcile(pub_report, cfg, client, dry_run=True, scope_name="public")
        # Only tenferro-rs's public threadteam split survives; internal-app and secret-internal-gemm were stripped.
        self.assertEqual(len(plan_clean["actions"]), 1)
        plan_serialized = json.dumps(plan_clean)
        rendered = plan_clean["actions"][0]["rendered_body"]
        for leaked in (
            "ghp_1234567890abcdef123456",
            "/Users/example/private",
            "secret-internal-gemm",
            "internal-app",
            "secret-internal-repo",
            "alice:hunter2",
            "supersecret123",
        ):
            self.assertNotIn(leaked, rendered)
            self.assertNotIn(leaked, plan_serialized)
        # @mention neutralized inside backticks or code block; raw HTML comment stripped from untrusted payload.
        self.assertEqual(rendered.count("<!-- stack-reconcile:v1:meta"), 1)
        # Verify Markdown summary also neutralizes mentions cleanly.
        self.assertIn("`@shinaoka`", reconcile_mod.redact_text("ping @shinaoka please"))

    # ------------------------------------------------------------------
    # 11. Full second acceptance box scenario:
    # clean -> hypothetical split -> confirmed split across 3 consumers ->
    # one consumer fixed -> missing scan -> two complete clean scans

    def test_acceptance_box_2_full_lifecycle_simulation(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        state = reconcile_mod.empty_state()
        sha1 = client.default_shas["tensor4all/tenferro-rs"]
        sha2 = client.default_shas["tensor4all/tensor4all-rs"]
        sha3 = client.default_shas["tensor4all/tenferro-examples"]

        # Step 1: Clean baseline -> 0 writes, 0 issues.
        rep_clean = make_report(run_time="2026-12-20T03:00:00Z", trigger="daily", decisions=[])
        plan1, state = reconcile_mod.reconcile(rep_clean, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan1["writes_executed"], 0)
        self.assertEqual(len(client.list_issues("tensor4all/tensor4all-meta")), 0)

        # Step 2: Hypothetical split -> report-only, 0 writes (no early notification!).
        hypo_dec = {
            "run_url": "https://example/run/2",
            "run_time": "2026-12-21T03:00:00Z",
            "consumer": "tenferro-rs",
            "consumer_sha": sha1,
            "root": ".",
            "configuration": "linux-x86_64",
            "target": "x86_64-unknown-linux-gnu",
            "baseline": {"kind": "git", "value": sha1},
            "status": "report-only",
            "reason_code": "single_package_hypothetical_split",
            "managed_name": "threadteam",
            "canonical_ids": [],
            "constraint_paths": [],
            "evidence": {"current_version": "0.6.1", "hypothetical_version": "0.7.4"},
            "waiver": None,
            "policy_id": None,
            "proposed_version_set": {},
            "verification_level": "resolution",
            "next_action": "informational only; no mandatory rule applies",
        }
        rep_hypo = make_report(run_time="2026-12-21T03:00:00Z", trigger="daily", decisions=[hypo_dec])
        plan2, state = reconcile_mod.reconcile(rep_hypo, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan2["writes_executed"], 0)
        self.assertEqual(len(plan2["report_only"]), 1)
        self.assertEqual(len(client.list_issues("tensor4all/tensor4all-meta")), 0)

        # Step 3: Confirmed split across three consumers -> ONE issue created!
        rep_split3 = make_report(
            run_time="2026-12-22T03:00:00Z",
            trigger="daily",
            decisions=[
                make_split_decision("tenferro-rs", sha1),
                make_split_decision("tensor4all-rs", sha2),
                make_split_decision("tenferro-examples", sha3),
            ],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
            ],
        )
        plan3, state = reconcile_mod.reconcile(rep_split3, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan3["writes_executed"], 1)
        self.assertEqual(plan3["actions"][0]["action"], "create")
        issue_num = plan3["actions"][0]["issue_number"]
        self.assertEqual(len(client.list_issues("tensor4all/tensor4all-meta")), 1)
        body3 = client.get_issue("tensor4all/tensor4all-meta", issue_num)["body"]
        self.assertIn("**Provenance**", body3)
        self.assertIn("Review it before relying on it.", body3)
        self.assertIn("deterministic template rendering", body3)

        # Step 4: One consumer fixed (tenferro-examples clean; 2 still split) -> ONE material update!
        rep_split2 = make_report(
            run_time="2026-12-23T03:00:00Z",
            trigger="daily",
            decisions=[
                make_split_decision("tenferro-rs", sha1),
                make_split_decision("tensor4all-rs", sha2),
            ],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
            ],
        )
        plan4, state = reconcile_mod.reconcile(rep_split2, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan4["writes_executed"], 1)
        self.assertEqual(plan4["actions"][0]["action"], "update")
        self.assertEqual(plan4["actions"][0]["issue_number"], issue_num)

        # Step 5: Missing scan (incomplete, no actionable decisions or partial missing) -> 0 writes, no premature closure!
        rep_missing = make_report(
            run_time="2026-12-24T03:00:00Z",
            trigger="daily",
            complete=False,
            checked=[{"consumer": "tenferro-examples", "configuration": "linux-x86_64"}],
            missing=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "reason": "missing_cache"},
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64", "reason": "partial_scan"},
            ],
            tested=[{"consumer": "tenferro-examples", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"}],
            untested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "unknown", "reason": "missing_cache"},
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "unknown", "reason": "partial_scan"},
            ],
            decisions=[
                {
                    "run_url": None,
                    "run_time": "2026-12-24T03:00:00Z",
                    "consumer": "tenferro-rs",
                    "consumer_sha": sha1,
                    "root": ".",
                    "configuration": "linux-x86_64",
                    "target": "x86_64-unknown-linux-gnu",
                    "baseline": {"kind": "git", "value": sha1},
                    "status": "unknown",
                    "reason_code": "missing_cache",
                    "managed_name": None,
                    "canonical_ids": [],
                    "constraint_paths": [],
                    "evidence": {},
                    "waiver": None,
                    "policy_id": None,
                    "proposed_version_set": {},
                    "verification_level": "none",
                    "next_action": "rerun",
                }
            ],
        )
        plan5, state = reconcile_mod.reconcile(rep_missing, cfg, client, dry_run=False, state=state)
        self.assertTrue(plan5["incomplete_run"])
        self.assertEqual(plan5["writes_executed"], 0)
        self.assertEqual(plan5["actions"][0]["action"], "hold")
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "open")

        # Step 6a: First complete clean scheduled scan -> 0 writes (awaiting 2nd clean scan >= 24h later).
        rep_clean1 = make_report(run_time="2026-12-25T03:00:00Z", trigger="daily", decisions=[])
        plan6a, state = reconcile_mod.reconcile(rep_clean1, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan6a["writes_executed"], 0)
        self.assertEqual(plan6a["actions"][0]["action"], "hold")
        self.assertEqual(plan6a["actions"][0]["reason"], "awaiting_second_clean_scan_24h")
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "open")

        # Step 6b: Clean scan only 12 hours later (< 24h) -> still 0 writes, no premature closure!
        rep_clean_early = make_report(run_time="2026-12-25T15:00:00Z", trigger="daily", decisions=[])
        plan6b, state = reconcile_mod.reconcile(rep_clean_early, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan6b["writes_executed"], 0)
        self.assertEqual(plan6b["actions"][0]["action"], "hold")
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "open")

        # Step 7: Second complete clean scheduled scan >= 24h after first -> ONE verified closure!
        rep_clean2 = make_report(run_time="2026-12-26T04:00:00Z", trigger="weekly", decisions=[])
        plan7, state = reconcile_mod.reconcile(rep_clean2, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan7["writes_executed"], 1)
        self.assertEqual(plan7["actions"][0]["action"], "close")
        self.assertEqual(plan7["actions"][0]["reason"], "verified_recovery_two_clean_scans_24h")
        closed_issue = client.get_issue("tensor4all/tensor4all-meta", issue_num)
        self.assertEqual(closed_issue["state"], "closed")
        self.assertIn("## Recovery evidence", closed_issue["body"])
        self.assertIn("2026-12-25T03:00:00Z", closed_issue["body"])
        self.assertIn("2026-12-26T04:00:00Z", closed_issue["body"])

        # Total writes across the entire 7-step lifecycle: 1 create + 1 update + 1 close = 3.
        self.assertEqual(len(client.write_log), 3)
        self.assertEqual([w["op"] for w in client.write_log], ["create", "update", "update"])

    def test_skipped_waived_or_untested_published_probe_never_proves_recovery(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        sha1 = client.default_shas["tensor4all/tenferro-rs"]
        pub_dec = make_split_decision(
            "tenferro-rs",
            sha1,
            reason_code="stale_published_downstream",
            baseline_kind="published",
            baseline_value="tenferro-linalg@0.2.0",
        )
        rep1 = make_report(
            run_time="2026-12-20T03:00:00Z",
            trigger="daily",
            decisions=[pub_dec],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "published_probe", "state": "duplicate"},
            ],
        )
        plan1, state = reconcile_mod.reconcile(rep1, cfg, client, dry_run=False)
        issue_num = plan1["actions"][0]["issue_number"]

        # Clean locked scan WITHOUT published_probe clean coverage -> NEVER proves recovery!
        rep_no_pub = make_report(run_time="2026-12-21T03:00:00Z", trigger="daily", decisions=[])
        plan_no_pub, state = reconcile_mod.reconcile(rep_no_pub, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_no_pub["actions"][0]["action"], "hold")
        self.assertEqual(plan_no_pub["actions"][0]["reason"], "recovery_unproven_incomplete_or_uncovered")

        # Waived split row -> NEVER proves recovery!
        waived = {
            "run_url": None,
            "run_time": "2026-12-22T03:00:00Z",
            "consumer": "tenferro-rs",
            "consumer_sha": sha1,
            "root": ".",
            "configuration": "linux-x86_64",
            "target": "x86_64-unknown-linux-gnu",
            "baseline": {"kind": "published", "value": "tenferro-linalg@0.2.0"},
            "status": "report-only",
            "reason_code": "waived_split",
            "managed_name": "threadteam",
            "canonical_ids": [],
            "constraint_paths": [],
            "evidence": {},
            "waiver": "exc-1",
            "policy_id": None,
            "proposed_version_set": {},
            "verification_level": "checker",
            "next_action": "waived",
        }
        rep_waived = make_report(
            run_time="2026-12-22T03:00:00Z",
            trigger="daily",
            decisions=[waived],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "published_probe", "state": "clean"},
            ],
        )
        plan_w, state = reconcile_mod.reconcile(rep_waived, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_w["actions"][0]["action"], "hold")
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "open")

        # Manual clean scan (not scheduled) -> does NOT trigger auto-close.
        rep_manual = make_report(
            run_time="2026-12-23T03:00:00Z",
            trigger="manual",
            decisions=[],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "published_probe", "state": "clean"},
            ],
        )
        plan_m, state = reconcile_mod.reconcile(rep_manual, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_m["actions"][0]["reason"], "clean_scan_not_scheduled")

    def test_unchanged_skipped_scope_never_proves_recovery_and_resets_streak(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        sha1 = client.default_shas["tensor4all/tenferro-rs"]

        # Open a locked-graph split incident on tenferro-rs:linux-x86_64.
        rep1 = make_report(
            run_time="2026-12-20T03:00:00Z",
            trigger="daily",
            decisions=[make_split_decision("tenferro-rs", sha1)],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
            ],
        )
        plan1, state = reconcile_mod.reconcile(rep1, cfg, client, dry_run=False)
        issue_num = plan1["actions"][0]["issue_number"]
        ikey = plan1["actions"][0]["incident_key"]

        # First complete clean scheduled scan -> records 1 clean scan, holds for 2nd >= 24h later.
        rep_clean1 = make_report(run_time="2026-12-21T03:00:00Z", trigger="daily", decisions=[])
        plan_c1, state = reconcile_mod.reconcile(rep_clean1, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_c1["actions"][0]["action"], "hold")
        self.assertEqual(plan_c1["actions"][0]["reason"], "awaiting_second_clean_scan_24h")
        self.assertEqual(len(state["incidents"][ikey]["clean_scans"]), 1)

        # Second daily scan skips tenferro-rs:linux-x86_64 via scopes.unchanged (real #198 daily reuse):
        # MUST NOT prove recovery and MUST reset the clean streak!
        rep_unchanged = make_report(
            run_time="2026-12-22T04:00:00Z",
            trigger="daily",
            complete=True,
            decisions=[],
            checked=[
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64"},
            ],
            unchanged=[{"consumer": "tenferro-rs", "configuration": "linux-x86_64"}],
            tested=[
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
            ],
        )
        plan_unch, state = reconcile_mod.reconcile(rep_unchanged, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_unch["writes_executed"], 0)
        self.assertEqual(plan_unch["actions"][0]["action"], "hold")
        self.assertEqual(plan_unch["actions"][0]["reason"], "recovery_unproven_incomplete_or_uncovered")
        self.assertTrue(
            any("skipped (unchanged daily reuse)" in b for b in plan_unch["actions"][0]["details"]["blockers"])
        )
        self.assertEqual(state["incidents"][ikey]["clean_scans"], [])
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "open")

        # Even if coverage.tested also carried a clean row, scopes.unchanged still blocks recovery.
        rep_unchanged_with_tested = make_report(
            run_time="2026-12-22T05:00:00Z",
            trigger="daily",
            complete=True,
            decisions=[],
            unchanged=[{"consumer": "tenferro-rs", "configuration": "linux-x86_64"}],
        )
        plan_unch2, state = reconcile_mod.reconcile(rep_unchanged_with_tested, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_unch2["actions"][0]["action"], "hold")
        self.assertEqual(plan_unch2["actions"][0]["reason"], "recovery_unproven_incomplete_or_uncovered")
        self.assertTrue(
            any("skipped (unchanged daily reuse)" in b for b in plan_unch2["actions"][0]["details"]["blockers"])
        )

        # Because the streak was reset, a single fresh clean scan still holds (1/2) instead of closing...
        rep_fresh1 = make_report(run_time="2026-12-23T06:00:00Z", trigger="daily", decisions=[])
        plan_f1, state = reconcile_mod.reconcile(rep_fresh1, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_f1["actions"][0]["action"], "hold")
        self.assertEqual(plan_f1["actions"][0]["reason"], "awaiting_second_clean_scan_24h")
        self.assertEqual(plan_f1["actions"][0]["details"]["clean_scans_recorded"], 1)

        # ...and only a second fresh clean scan >= 24h later closes the issue.
        rep_fresh2 = make_report(run_time="2026-12-24T07:00:00Z", trigger="weekly", decisions=[])
        plan_f2, state = reconcile_mod.reconcile(rep_fresh2, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_f2["writes_executed"], 1)
        self.assertEqual(plan_f2["actions"][0]["action"], "close")
        self.assertEqual(client.get_issue("tensor4all/tensor4all-meta", issue_num)["state"], "closed")

    def test_unchanged_skipped_scope_not_dropped_from_open_issue_on_update(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        sha1 = client.default_shas["tensor4all/tenferro-rs"]
        sha2 = client.default_shas["tensor4all/tensor4all-rs"]

        # Open a consolidated split incident affecting two scopes.
        rep1 = make_report(
            run_time="2026-12-20T03:00:00Z",
            trigger="daily",
            decisions=[
                make_split_decision("tenferro-rs", sha1),
                make_split_decision("tensor4all-rs", sha2),
            ],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
            ],
        )
        plan1, state = reconcile_mod.reconcile(rep1, cfg, client, dry_run=False)
        self.assertEqual(plan1["writes_executed"], 1)
        issue_num = plan1["actions"][0]["issue_number"]
        body1 = client.get_issue("tensor4all/tensor4all-meta", issue_num)["body"]
        self.assertIn("tenferro-rs", body1)
        self.assertIn("tensor4all-rs", body1)

        # Daily complete=True run: tenferro-rs is re-scanned as actionable, while
        # tensor4all-rs is still broken but skipped via scopes.unchanged with zero decisions.
        # The open issue body MUST NOT be overwritten and tensor4all-rs MUST be kept.
        rep_daily = make_report(
            run_time="2026-12-21T03:00:00Z",
            trigger="daily",
            complete=True,
            decisions=[make_split_decision("tenferro-rs", sha1)],
            checked=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64"},
            ],
            unchanged=[{"consumer": "tensor4all-rs", "configuration": "linux-x86_64"}],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
            ],
        )
        plan_daily, state = reconcile_mod.reconcile(rep_daily, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_daily["writes_executed"], 0)
        self.assertEqual(len(client.write_log), 1)
        self.assertEqual(plan_daily["actions"][0]["action"], "skip")
        self.assertEqual(plan_daily["actions"][0]["reason"], "incomplete_scan_for_affected_scopes")
        self.assertEqual(
            plan_daily["actions"][0]["details"]["missing_affected_scopes"],
            ["tensor4all-rs:linux-x86_64"],
        )
        body_after_daily = client.get_issue("tensor4all/tensor4all-meta", issue_num)["body"]
        self.assertEqual(body_after_daily, body1)
        self.assertIn("tensor4all-rs", body_after_daily)

        # Once a full run freshly checks tensor4all-rs and confirms it is clean, update proceeds.
        rep_weekly = make_report(
            run_time="2026-12-22T03:00:00Z",
            trigger="weekly",
            complete=True,
            decisions=[make_split_decision("tenferro-rs", sha1)],
            tested=[
                {"consumer": "tenferro-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "duplicate"},
                {"consumer": "tensor4all-rs", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
                {"consumer": "tenferro-examples", "configuration": "linux-x86_64", "kind": "locked", "state": "clean"},
            ],
        )
        plan_weekly, state = reconcile_mod.reconcile(rep_weekly, cfg, client, dry_run=False, state=state)
        self.assertEqual(plan_weekly["writes_executed"], 1)
        self.assertEqual(plan_weekly["actions"][0]["action"], "update")
        self.assertEqual(plan_weekly["actions"][0]["issue_number"], issue_num)

    # ------------------------------------------------------------------
    # 12. CLI smoke test against checked-in real #198 baseline report

    def test_cli_dry_run_against_checked_in_baseline_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            snap_path = tmp_dir / "github-state.json"
            snap_path.write_text(
                json.dumps({
                    "repos": {"tensor4all/tensor4all-meta": {"full_name": "tensor4all/tensor4all-meta", "private": False}},
                    "issues": {"tensor4all/tensor4all-meta": []},
                    "pulls": {},
                    "default_branch_shas": {"tensor4all/tenferro-examples": "5b8bb243c8649926bc4115240627811128c1d468"},
                }),
                encoding="utf-8",
            )
            plan_out = tmp_dir / "plan.json"
            md_out = tmp_dir / "plan.md"
            state_out = tmp_dir / "state.json"
            rc = reconcile_mod.main([
                "--report", str(BASELINE_REPORT_PATH),
                "--config", str(DEFAULT_CONFIG_PATH),
                "--github-state", str(snap_path),
                "--plan-out", str(plan_out),
                "--markdown-out", str(md_out),
                "--state-out", str(state_out),
            ])
            self.assertEqual(rc, 0)
            plan = json.loads(plan_out.read_text(encoding="utf-8"))
            self.assertEqual(plan["mode"], "dry-run")
            self.assertEqual(plan["writes_executed"], 0)
            self.assertEqual(plan["actions"], [])
            md = md_out.read_text(encoding="utf-8")
            self.assertIn("# Stack dependency notification reconciliation", md)
            self.assertIn("**Provenance**", md)

    def test_incident_key_grouping_for_independent_failures_and_missing_parent(self):
        client = MockGitHubClient()
        cfg = make_enrolled_config()
        sha1 = client.default_shas["tensor4all/tenferro-rs"]
        sha2 = client.default_shas["tensor4all/tensor4all-rs"]

        # Two independent resolution failures in different consumers/roots -> TWO distinct issues.
        rf1 = make_split_decision(
            "tenferro-rs", sha1, managed_name=None, reason_code="resolution_failure_confirmed",
            canonical_ids=[], constraint_paths=[], evidence={"errors": ["cargo metadata failed"]},
        )
        rf2 = make_split_decision(
            "tensor4all-rs", sha2, managed_name=None, reason_code="resolution_failure_confirmed",
            canonical_ids=[], constraint_paths=[], evidence={"errors": ["cargo metadata failed"]},
        )
        # Policy-less missing_parent keys by version-free blocking parent edge (colmat->threadteam).
        mp1 = make_split_decision(
            "tenferro-rs", sha1, managed_name="threadteam", reason_code="missing_parent",
            canonical_ids=[], constraint_paths=[["tenferro-rs@0.1.0", "colmat@0.36.0", "threadteam@0.6.1"]],
            evidence={
                "blocking_edge": "colmat@0.36.0 -> threadteam",
                "published_version": "0.36.0",
                "blocked_by": "^0.6.1",
                "next_prerequisite": "colmat",
            },
        )
        mp2 = make_split_decision(
            "tenferro-rs", sha1, managed_name="threadteam", reason_code="missing_parent",
            canonical_ids=[], constraint_paths=[],
            evidence={"blocking_edge": "colmat@0.37.0 -> threadteam", "next_prerequisite": "colmat"},
        )
        _, mp_key1, _ = reconcile_mod.compute_incident_key("public", mp1)
        _, mp_key2, _ = reconcile_mod.compute_incident_key("public", mp2)
        self.assertEqual(mp_key1, mp_key2)
        self.assertIn("edge=colmat->threadteam", mp_key1)
        self.assertNotIn("0.36.0", mp_key1)

        plan, _ = reconcile_mod.reconcile(make_report(decisions=[rf1, rf2, mp1]), cfg, client, dry_run=False)
        self.assertEqual(plan["writes_executed"], 3)
        mp_body = [a["rendered_body"] for a in plan["actions"] if "colmat->threadteam" in a["incident_key"]][0]
        self.assertIn("upstream prerequisite: colmat", mp_body)

    def test_cli_disable_switch_and_missing_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            cfg = make_enrolled_config(enabled=True, enrolled=True)
            cfg_path = tmp_dir / "notifications.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            sha1 = "1111111111111111111111111111111111111111"
            rep_path = tmp_dir / "audit.json"
            rep_path.write_text(
                json.dumps(make_report(decisions=[make_split_decision("tenferro-rs", sha1)])),
                encoding="utf-8",
            )
            snap_path = tmp_dir / "gh.json"
            snap_path.write_text(
                json.dumps({
                    "repos": {"tensor4all/tensor4all-meta": {"full_name": "tensor4all/tensor4all-meta", "private": False}},
                    "issues": {"tensor4all/tensor4all-meta": []},
                    "pulls": {},
                    "default_branch_shas": {"tensor4all/tenferro-rs": sha1},
                    "permissions": {"tensor4all/tensor4all-meta": False},
                }),
                encoding="utf-8",
            )
            plan_dis = tmp_dir / "plan-disabled.json"
            rc_dis = reconcile_mod.main([
                "--report", str(rep_path),
                "--config", str(cfg_path),
                "--github-state", str(snap_path),
                "--apply",
                "--disable",
                "--plan-out", str(plan_dis),
            ])
            self.assertEqual(rc_dis, 0)
            p_dis = json.loads(plan_dis.read_text(encoding="utf-8"))
            self.assertFalse(p_dis["writes_allowed"])
            self.assertIn("disabled_by_flag", p_dis["write_block_reasons"])
            self.assertEqual(p_dis["writes_executed"], 0)

            # CLI --apply without --disable still stays dry-run when STACK_NOTIFICATIONS_DISABLED=1.
            plan_env = tmp_dir / "plan-env-disabled.json"
            with unittest.mock.patch.dict(os.environ, {"STACK_NOTIFICATIONS_DISABLED": "1"}):
                rc_env = reconcile_mod.main([
                    "--report", str(rep_path),
                    "--config", str(cfg_path),
                    "--github-state", str(snap_path),
                    "--apply",
                    "--plan-out", str(plan_env),
                ])
            self.assertEqual(rc_env, 0)
            p_env = json.loads(plan_env.read_text(encoding="utf-8"))
            self.assertEqual(p_env["mode"], "dry-run")
            self.assertFalse(p_env["writes_allowed"])
            self.assertIn("disabled_by_flag", p_env["write_block_reasons"])
            self.assertEqual(p_env["writes_executed"], 0)

            # Without --disable, --apply against snapshot lacking write permissions fails closed with exit 1.
            plan_perm = tmp_dir / "plan-perm.json"
            rc_perm = reconcile_mod.main([
                "--report", str(rep_path),
                "--config", str(cfg_path),
                "--github-state", str(snap_path),
                "--apply",
                "--plan-out", str(plan_perm),
            ])
            self.assertEqual(rc_perm, 1)
            p_perm = json.loads(plan_perm.read_text(encoding="utf-8"))
            self.assertEqual(p_perm["status"], "permission_error")
            self.assertEqual(p_perm["writes_executed"], 0)

    def test_config_reloader_aborts_write_if_disabled_before_lock(self):
        client = MockGitHubClient()
        cfg_initial = make_enrolled_config(enabled=True, enrolled=True)
        cfg_disabled_now = make_enrolled_config(enabled=False, enrolled=True)
        report = make_report(
            decisions=[make_split_decision("tenferro-rs", client.default_shas["tensor4all/tenferro-rs"])],
        )
        plan, _ = reconcile_mod.reconcile(
            report,
            cfg_initial,
            client,
            dry_run=False,
            config_reloader=lambda: cfg_disabled_now,
        )
        self.assertFalse(plan["writes_allowed"])
        self.assertIn("disabled_by_config", plan["write_block_reasons"])
        self.assertEqual(plan["writes_executed"], 0)
        self.assertEqual(len(client.write_log), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
