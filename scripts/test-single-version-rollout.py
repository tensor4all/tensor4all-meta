#!/usr/bin/env python3
"""Offline tests for the #197 single-version rollout runner, waivers, workflow and matrix.

Run with ``python3 scripts/test-single-version-rollout.py``. Uses only Python
stdlib, local checked-in fixtures and generated path-only Cargo workspaces with
an empty temporary CARGO_HOME. No network or GitHub access is used.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
FIXTURES = SCRIPTS / "fixtures" / "single-versions"
RUNNER_SCRIPT = SCRIPTS / "run-single-version-check.py"
REAL_OWNED = ROOT / "stack" / "owned.json"
REAL_COVERAGE = ROOT / "stack" / "coverage.json"
REAL_WORKSPACES = ROOT / "stack" / "workspaces.json"
REAL_MATRIX_JSON = ROOT / "stack" / "rollout-matrix.json"
REAL_MATRIX_MD = ROOT / "stack" / "rollout-matrix.md"
REAL_WAIVERS = ROOT / "stack" / "waivers.json"
REUSABLE_WORKFLOW = ROOT / ".github" / "workflows" / "single-version-check.yml"
TARGET = "aarch64-apple-darwin"
PINNED_SHA = "755cb964187cea708be605168f03a9bc93e4df5b"
CONSUMER_SHA = "1111111111111111111111111111111111111111"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from single_versions import checker, runner, waivers  # noqa: E402
from stack import rollout_matrix  # noqa: E402


def write_file(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_json(path: pathlib.Path, data: object) -> None:
    write_file(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def sha256_bytes(path: pathlib.Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def make_waiver_entry(
    repo="tensor4all/pilot-rs",
    root="Cargo.toml",
    configuration="manifest-default",
    name="threadteam",
    instances=None,
    expires_at="2027-01-15T00:00:00Z",
):
    if instances is None:
        instances = [
            {"version": "0.6.1", "source": "path:vendor/threadteam-old"},
            {"version": "0.7.4", "source": "path:vendor/threadteam-new"},
        ]
    return {
        "repo": repo,
        "root": root,
        "configuration": configuration,
        "name": name,
        "instances": instances,
        "owner": "@shinaoka",
        "reason": "Temporary pre-existing split tracked for migration",
        "tracking_url": "https://github.com/tensor4all/tensor4all-meta/issues/197",
        "expires_at": expires_at,
        "deletion_condition": "Delete once colmat upgrades to threadteam 0.7.4",
    }


class RolloutTestCase(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.tmp = pathlib.Path(self.tempdir.name)
        self.cargo_home = self.tmp / "cargo-home"
        self.cargo_home.mkdir()
        self.cwd = self.tmp / "cwd"
        self.cwd.mkdir()

    def run_runner(
        self,
        repo_root: pathlib.Path,
        extra=(),
        repo="tensor4all/pilot-rs",
        manifest_path="Cargo.toml",
        inventory: pathlib.Path = REAL_OWNED,
        target=TARGET,
        expect=None,
    ):
        env = os.environ.copy()
        env["CARGO_HOME"] = str(self.cargo_home)
        cmd = [
            sys.executable,
            str(RUNNER_SCRIPT),
            "--repo-root",
            str(repo_root),
            "--repo",
            repo,
            "--manifest-path",
            manifest_path,
            "--inventory",
            str(inventory),
            "--consumer-sha",
            CONSUMER_SHA,
            "--checker-sha",
            PINNED_SHA,
            "--require-pinned-checker-sha",
            "--format",
            "json",
        ]
        if target is not None:
            cmd.extend(["--target", target])
        cmd.extend(list(extra))
        proc = subprocess.run(
            cmd,
            cwd=str(self.cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=120,
        )
        if expect is not None:
            self.assertEqual(
                proc.returncode,
                expect,
                "stdout:\n{}\nstderr:\n{}".format(proc.stdout, proc.stderr),
            )
        data = json.loads(proc.stdout)
        self.assertEqual(data["schema"], 1)
        return proc, data

    def make_workspace(self, name: str, root_manifest: str, packages: dict, lock=True):
        root = self.tmp / name
        root.mkdir(parents=True, exist_ok=True)
        write_file(root / "Cargo.toml", root_manifest)
        for rel_dir, (manifest, src) in packages.items():
            pkg_dir = root / rel_dir
            write_file(pkg_dir / "Cargo.toml", manifest)
            write_file(pkg_dir / "src" / "lib.rs", src)
        if lock:
            env = os.environ.copy()
            env["CARGO_HOME"] = str(self.cargo_home)
            env["CARGO_NET_OFFLINE"] = "true"
            proc = subprocess.run(
                ["cargo", "generate-lockfile", "--offline"],
                cwd=str(root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=120,
            )
            self.assertEqual(
                proc.returncode,
                0,
                "cargo generate-lockfile failed:\n{}\n{}".format(
                    proc.stdout, proc.stderr
                ),
            )
        return root


class WaiverAndEnforcementTests(RolloutTestCase):
    def test_exact_waiver_passes_and_normalizes_path_sources_across_machines(self):
        waivers_file = self.tmp / "waivers.json"
        write_json(waivers_file, {"schema": 1, "waivers": [make_waiver_entry()]})

        # Copy the same split workspace to two completely different paths to
        # verify workspace-relative path normalization across machines.
        machine_a = self.tmp / "runner-linux" / "work" / "pilot-rs"
        machine_b = self.tmp / "Users" / "dev" / "src" / "pilot-rs"
        shutil.copytree(FIXTURES / "threadteam-split", machine_a)
        shutil.copytree(FIXTURES / "threadteam-split", machine_b)

        for idx, checkout in enumerate((machine_a, machine_b)):
            md_out = self.tmp / "report-{}.md".format(idx)
            json_out = self.tmp / "report-{}.json".format(idx)
            _, data = self.run_runner(
                checkout,
                extra=[
                    "--waivers",
                    str(waivers_file),
                    "--now",
                    "2026-12-20T12:00:00Z",
                    "--mode",
                    "enforcing",
                    "--json-out",
                    str(json_out),
                    "--markdown-out",
                    str(md_out),
                ],
                expect=0,
            )
            self.assertEqual(data["status"], "waived")
            self.assertEqual(data["enforcing_exit_code"], 0)
            self.assertTrue(data["clean"])
            cfg = data["configurations"][0]
            self.assertEqual(cfg["unwaived_duplicates"], [])
            self.assertEqual(len(cfg["matched_waivers"]), 1)
            self.assertEqual(cfg["matched_waivers"][0]["waiver"]["name"], "threadteam")
            self.assertEqual(cfg["stale_waivers"], [])
            self.assertEqual(cfg["expired_waivers"], [])
            self.assertEqual(cfg["mismatched_waivers"], [])
            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("Matched waiver", md_text)
            self.assertIn("threadteam", md_text)

    def test_stale_waiver_is_flagged_for_deletion(self):
        waivers_file = self.tmp / "waivers.json"
        write_json(waivers_file, {"schema": 1, "waivers": [make_waiver_entry()]})
        md_out = self.tmp / "stale.md"
        _, data = self.run_runner(
            FIXTURES / "threadteam-clean",
            extra=[
                "--waivers",
                str(waivers_file),
                "--now",
                "2026-12-20T12:00:00Z",
                "--mode",
                "enforcing",
                "--markdown-out",
                str(md_out),
            ],
            expect=0,
        )
        self.assertEqual(data["status"], "clean")
        cfg = data["configurations"][0]
        self.assertEqual(len(cfg["stale_waivers"]), 1)
        self.assertEqual(cfg["stale_waivers"][0]["waiver"]["name"], "threadteam")
        self.assertFalse(cfg["stale_waivers"][0]["expired"])
        self.assertIn("Stale waiver flagged for deletion", md_out.read_text(encoding="utf-8"))

    def test_expired_waiver_never_waives_split_and_fails_clean(self):
        waivers_file = self.tmp / "expired-waivers.json"
        write_json(
            waivers_file,
            {
                "schema": 1,
                "waivers": [make_waiver_entry(expires_at="2026-12-20T00:00:00Z")],
            },
        )
        # Split still present + expired waiver -> exit 1, unwaived duplicate.
        _, split_data = self.run_runner(
            FIXTURES / "threadteam-split",
            extra=[
                "--waivers",
                str(waivers_file),
                "--now",
                "2026-12-20T00:00:00Z",
                "--mode",
                "enforcing",
            ],
            expect=1,
        )
        self.assertEqual(split_data["status"], "duplicate")
        self.assertFalse(split_data["clean"])
        cfg = split_data["configurations"][0]
        self.assertEqual(cfg["matched_waivers"], [])
        self.assertEqual(len(cfg["expired_waivers"]), 1)
        self.assertTrue(cfg["expired_waivers"][0]["still_present"])
        self.assertEqual([d["name"] for d in cfg["unwaived_duplicates"]], ["threadteam"])

        # Clean graph + expired waiver -> still fails with exit 1 (never silently ignored).
        _, clean_data = self.run_runner(
            FIXTURES / "threadteam-clean",
            extra=[
                "--waivers",
                str(waivers_file),
                "--now",
                "2026-12-20T00:00:01Z",
                "--mode",
                "enforcing",
            ],
            expect=1,
        )
        self.assertEqual(clean_data["status"], "expired-waiver")
        clean_cfg = clean_data["configurations"][0]
        self.assertEqual(len(clean_cfg["expired_waivers"]), 1)
        self.assertFalse(clean_cfg["expired_waivers"][0]["still_present"])
        self.assertEqual(len(clean_cfg["stale_waivers"]), 1)
        self.assertTrue(clean_cfg["stale_waivers"][0]["expired"])

    def test_expanded_id_set_and_shifted_source_are_rejected(self):
        # Workspace with THREE distinct threadteam IDs: 0.6.1, 0.7.4, and 0.8.0.
        root = self.make_workspace(
            "expanded-ids",
            """[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[dependencies]
colmat = { path = "vendor/colmat-old", version = "=0.36.0" }
mid = { path = "vendor/mid", version = "=0.1.0" }
threadteam = { path = "vendor/threadteam-new", version = "=0.7.4" }
""",
            {
                ".": (
                    """[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[dependencies]
colmat = { path = "vendor/colmat-old", version = "=0.36.0" }
mid = { path = "vendor/mid", version = "=0.1.0" }
threadteam = { path = "vendor/threadteam-new", version = "=0.7.4" }
""",
                    "pub fn run() {}\n",
                ),
                "vendor/colmat-old": (
                    """[package]
name = "colmat"
version = "0.36.0"
edition = "2021"

[dependencies]
threadteam = { path = "../threadteam-old", version = "=0.6.1" }
""",
                    "",
                ),
                "vendor/mid": (
                    """[package]
name = "mid"
version = "0.1.0"
edition = "2021"

[dependencies]
threadteam = { path = "../threadteam-extra", version = "=0.8.0" }
""",
                    "",
                ),
                "vendor/threadteam-old": (
                    '[package]\nname = "threadteam"\nversion = "0.6.1"\nedition = "2021"\n',
                    "",
                ),
                "vendor/threadteam-new": (
                    '[package]\nname = "threadteam"\nversion = "0.7.4"\nedition = "2021"\n',
                    "",
                ),
                "vendor/threadteam-extra": (
                    '[package]\nname = "threadteam"\nversion = "0.8.0"\nedition = "2021"\n',
                    "",
                ),
            },
        )
        # Waiver only covers {0.6.1, 0.7.4}; extra 0.8.0 MUST fail.
        waivers_file = self.tmp / "waivers-expanded.json"
        write_json(waivers_file, {"schema": 1, "waivers": [make_waiver_entry()]})
        _, data = self.run_runner(
            root,
            extra=[
                "--waivers",
                str(waivers_file),
                "--now",
                "2026-12-20T12:00:00Z",
                "--mode",
                "enforcing",
            ],
            expect=1,
        )
        cfg = data["configurations"][0]
        self.assertEqual(cfg["matched_waivers"], [])
        self.assertEqual(len(cfg["mismatched_waivers"]), 1)
        extra_insts = cfg["mismatched_waivers"][0]["extra_instances"]
        self.assertEqual(
            extra_insts, [{"version": "0.8.0", "source": "path:vendor/threadteam-extra"}]
        )
        self.assertEqual([d["name"] for d in cfg["unwaived_duplicates"]], ["threadteam"])

        # Same versions {0.6.1, 0.7.4} but different source path must also fail.
        shifted_file = self.tmp / "waivers-shifted.json"
        write_json(
            shifted_file,
            {
                "schema": 1,
                "waivers": [
                    make_waiver_entry(
                        instances=[
                            {"version": "0.6.1", "source": "path:vendor/other-old"},
                            {"version": "0.7.4", "source": "path:vendor/threadteam-new"},
                        ]
                    )
                ],
            },
        )
        _, shifted = self.run_runner(
            FIXTURES / "threadteam-split",
            extra=[
                "--waivers",
                str(shifted_file),
                "--now",
                "2026-12-20T12:00:00Z",
                "--mode",
                "enforcing",
            ],
            expect=1,
        )
        self.assertEqual(shifted["configurations"][0]["matched_waivers"], [])
        self.assertEqual(len(shifted["configurations"][0]["mismatched_waivers"]), 1)

    def test_offline_failure_exit_2_is_never_waived_and_writes_report(self):
        # Tracked workspace with missing Cargo.lock -> exit 2 even when waived.
        missing_lock = self.tmp / "missing-lock"
        shutil.copytree(FIXTURES / "threadteam-split", missing_lock)
        (missing_lock / "Cargo.lock").unlink()
        waivers_file = self.tmp / "waivers-offline.json"
        write_json(waivers_file, {"schema": 1, "waivers": [make_waiver_entry()]})
        json_out = self.tmp / "err-report.json"
        md_out = self.tmp / "err-report.md"
        _, data = self.run_runner(
            missing_lock,
            extra=[
                "--lock-policy",
                "tracked",
                "--waivers",
                str(waivers_file),
                "--now",
                "2026-12-20T12:00:00Z",
                "--mode",
                "enforcing",
                "--json-out",
                str(json_out),
                "--markdown-out",
                str(md_out),
            ],
            expect=2,
        )
        self.assertEqual(data["status"], "error")
        self.assertEqual(data["enforcing_exit_code"], 2)
        self.assertFalse(data["clean"])
        self.assertTrue(json_out.is_file())
        self.assertTrue(md_out.is_file())

        # Unresolvable offline Cargo failure (tracked lock present, broken dep) -> exit 2.
        broken = self.tmp / "broken-offline"
        write_file(
            broken / "Cargo.toml",
            """[package]
name = "broken"
version = "0.1.0"
edition = "2021"

[dependencies]
nonexistent_offline_crate_xyz = "9.9.9"
""",
        )
        write_file(broken / "src" / "lib.rs", "")
        write_file(broken / "Cargo.lock", "version = 4\n")
        _, broken_data = self.run_runner(
            broken,
            extra=[
                "--lock-policy",
                "tracked",
                "--waivers",
                str(waivers_file),
                "--now",
                "2026-12-20T12:00:00Z",
                "--mode",
                "enforcing",
            ],
            expect=2,
        )
        self.assertEqual(broken_data["status"], "error")
        self.assertEqual(broken_data["enforcing_exit_code"], 2)
        self.assertFalse(broken_data["clean"])


class LockPolicyAndProvenanceTests(RolloutTestCase):
    def test_tracked_lock_stays_byte_identical_and_logs_provenance(self):
        checkout = self.tmp / "tracked-copy"
        shutil.copytree(FIXTURES / "threadteam-clean", checkout)
        lock_file = checkout / "Cargo.lock"
        before_bytes = lock_file.read_bytes()
        before_digest = sha256_bytes(lock_file)

        _, data = self.run_runner(
            checkout,
            extra=["--lock-policy", "tracked", "--mode", "enforcing"],
            expect=0,
        )
        self.assertEqual(lock_file.read_bytes(), before_bytes)
        self.assertEqual(data["lock"]["policy"], "tracked")
        self.assertFalse(data["lock"]["ephemeral"])
        self.assertTrue(data["lock"]["byte_identical"])
        self.assertEqual(data["lock"]["digest"], before_digest)

        # Provenance fields match requirements and stack/coverage.json digest.
        coverage = json.loads(REAL_COVERAGE.read_text(encoding="utf-8"))
        self.assertEqual(data["consumer_sha"], CONSUMER_SHA)
        self.assertEqual(data["checker_sha"], PINNED_SHA)
        self.assertEqual(data["inventory_digest"], coverage["content_digest"])
        self.assertTrue(data["cargo_version"].startswith("cargo "))
        self.assertEqual(data["manifest_path"], "Cargo.toml")
        self.assertEqual(data["configurations"][0]["target"], TARGET)

        # Unpinned checker SHA must fail when --require-pinned-checker-sha is set.
        env = os.environ.copy()
        env["CARGO_HOME"] = str(self.cargo_home)
        proc = subprocess.run(
            [
                sys.executable,
                str(RUNNER_SCRIPT),
                "--repo-root",
                str(checkout),
                "--repo",
                "tensor4all/pilot-rs",
                "--inventory",
                str(REAL_OWNED),
                "--target",
                TARGET,
                "--checker-sha",
                "main",
                "--require-pinned-checker-sha",
                "--format",
                "json",
            ],
            cwd=str(self.cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 2)
        err_data = json.loads(proc.stdout)
        self.assertEqual(err_data["status"], "error")

    def test_ephemeral_lock_generated_in_disposable_copy_only(self):
        checkout = self.tmp / "ephemeral-copy"
        shutil.copytree(FIXTURES / "threadteam-clean", checkout)
        lock_file = checkout / "Cargo.lock"
        lock_file.unlink()
        before_entries = sorted(p.relative_to(checkout).as_posix() for p in checkout.rglob("*"))

        _, data = self.run_runner(
            checkout,
            extra=["--lock-policy", "ephemeral", "--mode", "enforcing"],
            expect=0,
        )
        # Original checkout must remain completely untouched (still no Cargo.lock).
        self.assertFalse(lock_file.exists())
        after_entries = sorted(p.relative_to(checkout).as_posix() for p in checkout.rglob("*"))
        self.assertEqual(before_entries, after_entries)
        self.assertEqual(data["status"], "clean")
        self.assertEqual(data["lock"]["policy"], "ephemeral")
        self.assertTrue(data["lock"]["ephemeral"])
        self.assertRegex(data["lock"]["digest"], r"^sha256:[0-9a-f]{64}$")

        # Ephemeral copy skips top-level build target/ but preserves src/target/ module dirs.
        with_target_mod = self.tmp / "ephemeral-src-target"
        shutil.copytree(checkout, with_target_mod)
        write_file(with_target_mod / "target" / "debug" / "junk.txt", "build-artifact\n")
        write_file(with_target_mod / "src" / "target" / "mod.rs", "pub fn ok() {}\n")
        copied = self.tmp / "ephemeral-copied"
        runner._copy_repo_for_ephemeral(str(with_target_mod), str(copied))
        self.assertFalse((copied / "target").exists())
        self.assertTrue((copied / "src" / "target" / "mod.rs").is_file())

    def test_reporting_mode_exits_zero_and_preserves_enforcing_exit_code(self):
        json_out = self.tmp / "reporting-split.json"
        md_out = self.tmp / "reporting-split.md"
        _, data = self.run_runner(
            FIXTURES / "threadteam-split",
            extra=[
                "--mode",
                "reporting",
                "--json-out",
                str(json_out),
                "--markdown-out",
                str(md_out),
            ],
            expect=0,
        )
        self.assertEqual(data["mode"], "reporting")
        self.assertEqual(data["status"], "duplicate")
        self.assertEqual(data["enforcing_exit_code"], 1)
        self.assertFalse(data["clean"])
        self.assertTrue(json_out.is_file())
        self.assertTrue(md_out.is_file())

        # Reporting mode on exit-2 error still records status=error, enforcing_exit_code=2.
        missing_lock = self.tmp / "reporting-missing-lock"
        shutil.copytree(FIXTURES / "threadteam-clean", missing_lock)
        (missing_lock / "Cargo.lock").unlink()
        _, err_rep = self.run_runner(
            missing_lock, extra=["--mode", "reporting"], expect=0
        )
        self.assertEqual(err_rep["status"], "error")
        self.assertEqual(err_rep["enforcing_exit_code"], 2)
        self.assertFalse(err_rep["clean"])

        # With --fail-on-error, reporting mode exits 2 on error.
        self.run_runner(
            missing_lock,
            extra=["--mode", "reporting", "--fail-on-error"],
            expect=2,
        )


class IsolationAndPilotCoverageTests(RolloutTestCase):
    def test_feature_isolated_graphs_pass_and_hostbuf_is_covered_by_owned_inventory(self):
        # Mutually exclusive optional features feat-a and feat-b each pull one
        # hostbuf copy; checking them separately passes, merging them splits hostbuf.
        root = self.make_workspace(
            "feature-isolation",
            """[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[features]
default = []
feat-a = ["dep:hostbuf_a"]
feat-b = ["dep:hostbuf_b"]

[dependencies]
hostbuf_a = { package = "hostbuf", path = "vendor/hostbuf-a", version = "=0.1.0", optional = true }
hostbuf_b = { package = "hostbuf", path = "vendor/hostbuf-b", version = "=0.2.0", optional = true }
""",
            {
                ".": (
                    """[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[features]
default = []
feat-a = ["dep:hostbuf_a"]
feat-b = ["dep:hostbuf_b"]

[dependencies]
hostbuf_a = { package = "hostbuf", path = "vendor/hostbuf-a", version = "=0.1.0", optional = true }
hostbuf_b = { package = "hostbuf", path = "vendor/hostbuf-b", version = "=0.2.0", optional = true }
""",
                    "",
                ),
                "vendor/hostbuf-a": (
                    '[package]\nname = "hostbuf"\nversion = "0.1.0"\nedition = "2021"\n',
                    "",
                ),
                "vendor/hostbuf-b": (
                    '[package]\nname = "hostbuf"\nversion = "0.2.0"\nedition = "2021"\n',
                    "",
                ),
            },
        )
        isolated_cfgs = json.dumps(
            [
                {
                    "id": "feat-a",
                    "target": TARGET,
                    "default_features": False,
                    "features": ["feat-a"],
                },
                {
                    "id": "feat-b",
                    "target": TARGET,
                    "default_features": False,
                    "features": ["feat-b"],
                },
            ]
        )
        _, ok_data = self.run_runner(
            root,
            target=None,
            extra=["--configurations-json", isolated_cfgs, "--mode", "enforcing"],
            expect=0,
        )
        self.assertEqual(ok_data["status"], "clean")
        self.assertEqual(len(ok_data["configurations"]), 2)
        for cfg in ok_data["configurations"]:
            self.assertIn("hostbuf", cfg["checked"])

        # Enabling both in one config triggers hostbuf split (exit 1).
        _, split_data = self.run_runner(
            root,
            extra=[
                "--no-default-features",
                "--features",
                "feat-a,feat-b",
                "--mode",
                "enforcing",
            ],
            expect=1,
        )
        self.assertEqual(
            [d["name"] for d in split_data["configurations"][0]["unwaived_duplicates"]],
            ["hostbuf"],
        )

    def test_pilot_clean_upstream_split_final_consumer_and_source_only_duplicate(self):
        # Clean upstream passes, final consumer reintroducing old threadteam fails.
        _, clean = self.run_runner(
            FIXTURES / "threadteam-clean", extra=["--mode", "enforcing"], expect=0
        )
        self.assertEqual(clean["status"], "clean")
        _, final = self.run_runner(
            FIXTURES / "final-consumer", extra=["--mode", "enforcing"], expect=1
        )
        self.assertEqual(final["status"], "duplicate")
        self.assertEqual(
            [d["name"] for d in final["configurations"][0]["unwaived_duplicates"]],
            ["threadteam"],
        )

        # Same version from two different sources (registry vs git) must be rejected
        # and distinguished by source identity during waiver evaluation.
        synthetic = FIXTURES / "synthetic"
        metadata = json.loads(
            (synthetic / "same-version-sources-metadata.json").read_text(encoding="utf-8")
        )
        tree_text = (synthetic / "same-version-sources-tree.txt").read_text(
            encoding="utf-8"
        )
        raw = checker.evaluate(
            manifest_path=str(FIXTURES / "threadteam-clean" / "Cargo.toml"),
            inventory_packages=["dup"],
            target=TARGET,
            features=[],
            default_features=True,
            metadata=metadata,
            tree_text=tree_text,
        )
        self.assertEqual(raw["status"], "duplicate")
        self.assertEqual(len(raw["duplicates"]), 1)
        dup = raw["duplicates"][0]
        self.assertEqual(dup["name"], "dup")
        self.assertEqual(len({i["version"] for i in dup["instances"]}), 1)
        sources = sorted(i["source"] for i in dup["instances"])
        self.assertEqual(len(set(sources)), 2)

        now = waivers.parse_utc_timestamp("2026-12-20T12:00:00Z")
        no_waiver = waivers.evaluate_waivers(
            repo="tensor4all/pilot-rs",
            root="Cargo.toml",
            configuration="manifest-default",
            duplicates=raw["duplicates"],
            waivers=[],
            now_utc=now,
            repo_root=str(FIXTURES / "threadteam-clean"),
        )
        self.assertEqual(len(no_waiver["unwaived_duplicates"]), 1)

        exact_source_waiver = make_waiver_entry(
            name="dup",
            instances=[
                {"version": dup["instances"][0]["version"], "source": sources[0]},
                {"version": dup["instances"][0]["version"], "source": sources[1]},
            ],
        )
        waived_eval = waivers.evaluate_waivers(
            repo="tensor4all/pilot-rs",
            root="Cargo.toml",
            configuration="manifest-default",
            duplicates=raw["duplicates"],
            waivers=[exact_source_waiver],
            now_utc=now,
            repo_root=str(FIXTURES / "threadteam-clean"),
        )
        self.assertEqual(waived_eval["unwaived_duplicates"], [])
        self.assertEqual(len(waived_eval["matched_waivers"]), 1)


class WaiverSchemaWorkflowAndMatrixTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.tmp = pathlib.Path(self.tempdir.name)

    def test_waiver_schema_rejects_malformed_inputs(self):
        bad_cases = [
            {"schema": 2, "waivers": []},
            {"schema": 1, "waivers": [], "extra": True},
            {"schema": 1, "waivers": [dict(make_waiver_entry(), expires_at="2027-01-01T00:00:00")]},
            {"schema": 1, "waivers": [dict(make_waiver_entry(), expires_at="2027-01-01T00:00:00+09:00")]},
            {"schema": 1, "waivers": [dict(make_waiver_entry(), tracking_url="http://insecure.example")]},
            {"schema": 1, "waivers": [dict(make_waiver_entry(), instances=[{"version": "0.6.1", "source": "path:a"}])]},
            {
                "schema": 1,
                "waivers": [
                    dict(
                        make_waiver_entry(),
                        instances=[
                            {"version": "0.6.1", "source": "path:../escape"},
                            {"version": "0.7.4", "source": "path:vendor/b"},
                        ],
                    )
                ],
            },
            {"schema": 1, "waivers": [make_waiver_entry(), make_waiver_entry()]},
        ]
        for idx, payload in enumerate(bad_cases):
            path = self.tmp / "bad-{}.json".format(idx)
            write_json(path, payload)
            with self.assertRaises(checker.CheckError, msg="case {}".format(idx)):
                waivers.load_waivers(str(path))

    def test_reusable_workflow_has_read_only_permissions_and_pin_guard(self):
        text = REUSABLE_WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("workflow_call:", text)
        self.assertIn("permissions:\n  contents: read", text)
        self.assertNotIn("issues: write", text)
        self.assertNotIn("pull-requests: write", text)
        self.assertNotIn("contents: write", text)
        # Reusable workflows must use job context (callee identity), never github.workflow_* (caller).
        self.assertNotIn("github.workflow_sha", text)
        self.assertNotIn("github.workflow_ref", text)
        self.assertIn("JOB_CONTEXT_JSON: ${{ toJSON(job) }}", text)
        self.assertIn("repository: ${{ steps.pin.outputs.workflow_repository }}", text)
        self.assertIn("ref: ${{ steps.pin.outputs.workflow_sha }}", text)
        self.assertIn("CHECKER_SHA: ${{ steps.pin.outputs.workflow_sha }}", text)
        self.assertIn("if: always()", text)
        self.assertIn("actions/upload-artifact@v4", text)
        self.assertIn("--require-pinned-checker-sha", text)

        # Execute the embedded pin-guard Python script against pinned and mutable refs.
        marker_start = "python3 - <<'PY'\n"
        marker_end = "\n          PY\n"
        start = text.index(marker_start) + len(marker_start)
        end = text.index(marker_end, start)
        raw_lines = text[start:end].splitlines()
        script_src = "\n".join(
            line[10:] if line.startswith("          ") else line for line in raw_lines
        )

        def run_pin_guard(job_ctx: dict):
            report_dir = self.tmp / f"pin-report-{abs(hash(json.dumps(job_ctx, sort_keys=True)))}"
            gh_output = self.tmp / f"gh-out-{abs(hash(json.dumps(job_ctx, sort_keys=True)))}"
            gh_output.write_text("", encoding="utf-8")
            env = os.environ.copy()
            env.update(
                {
                    "JOB_CONTEXT_JSON": json.dumps(job_ctx),
                    "CONSUMER_REPO": "tensor4all/tenferro-rs",
                    "CONSUMER_SHA": CONSUMER_SHA,
                    "INPUT_MANIFEST_PATH": "Cargo.toml",
                    "INPUT_LOCK_POLICY": "tracked",
                    "INPUT_MODE": "enforcing",
                    "REPORT_DIR": str(report_dir),
                    "GITHUB_OUTPUT": str(gh_output),
                }
            )
            proc = subprocess.run(
                [sys.executable, "-c", script_src],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=30,
            )
            return proc, report_dir, gh_output

        ok_proc, _, ok_out = run_pin_guard(
            {
                "workflow_repository": "tensor4all/tensor4all-meta",
                "workflow_sha": PINNED_SHA,
                "workflow_ref": f"tensor4all/tensor4all-meta/.github/workflows/single-version-check.yml@{PINNED_SHA}",
            }
        )
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
        out_text = ok_out.read_text(encoding="utf-8")
        self.assertIn("workflow_repository=tensor4all/tensor4all-meta\n", out_text)
        self.assertIn(f"workflow_sha={PINNED_SHA}\n", out_text)

        bad_proc, bad_dir, _ = run_pin_guard(
            {
                "workflow_repository": "tensor4all/tensor4all-meta",
                "workflow_sha": PINNED_SHA,
                "workflow_ref": "tensor4all/tensor4all-meta/.github/workflows/single-version-check.yml@refs/heads/main",
            }
        )
        self.assertEqual(bad_proc.returncode, 2)
        bad_report = json.loads((bad_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(bad_report["status"], "error")
        self.assertEqual(bad_report["enforcing_exit_code"], 2)
        self.assertTrue((bad_dir / "report.md").is_file())

    def test_checked_in_rollout_matrix_and_waivers_are_valid_and_synced(self):
        workspaces = json.loads(REAL_WORKSPACES.read_text(encoding="utf-8"))
        matrix = json.loads(REAL_MATRIX_JSON.read_text(encoding="utf-8"))
        loaded_waivers = waivers.load_waivers(str(REAL_WAIVERS))
        summary = rollout_matrix.validate_matrix(matrix, workspaces, loaded_waivers)
        self.assertEqual(summary["rows_total"], summary["expected_inventory_rows"])
        self.assertEqual(summary["rows_total"], 37)
        self.assertFalse(summary["complete"])
        rendered = rollout_matrix.render_markdown(matrix, workspaces, loaded_waivers)
        self.assertEqual(REAL_MATRIX_MD.read_text(encoding="utf-8"), rendered)
        self.assertIn("tenferro-sci-benchmark", rendered)
        self.assertIn("## Active exceptions (temporary waivers)", rendered)

        # Dropping a #196 row must fail validation.
        dropped = copy.deepcopy(matrix)
        dropped["rows"].pop()
        with self.assertRaises(rollout_matrix.MatrixError):
            rollout_matrix.validate_matrix(dropped, workspaces, loaded_waivers)

        # Blocked row requires reason, owner and issue; valid blocked row renders visibly.
        bad_blocked = copy.deepcopy(matrix)
        bad_blocked["rows"][0]["status"] = "blocked"
        bad_blocked["rows"][0]["blocked"] = {"reason": "waiting", "owner": "", "issue": ""}
        with self.assertRaises(rollout_matrix.MatrixError):
            rollout_matrix.validate_matrix(bad_blocked, workspaces, loaded_waivers)

        good_blocked = copy.deepcopy(matrix)
        good_blocked["rows"][0]["status"] = "blocked"
        good_blocked["rows"][0]["blocked"] = {
            "reason": "upstream release pending",
            "owner": "@shinaoka",
            "issue": "https://github.com/tensor4all/tensor4all-meta/issues/197",
        }
        blocked_md = rollout_matrix.render_markdown(
            good_blocked, workspaces, [make_waiver_entry()]
        )
        self.assertIn("upstream release pending", blocked_md)
        self.assertIn("path:vendor/threadteam-old", blocked_md)

        # Reporting row without pinned 40-char SHAs + https evidence URL must fail.
        bad_reporting = copy.deepcopy(matrix)
        bad_reporting["rows"][0]["status"] = "reporting"
        bad_reporting["rows"][0]["checker_inventory_revision"] = "main"
        with self.assertRaises(rollout_matrix.MatrixError):
            rollout_matrix.validate_matrix(bad_reporting, workspaces, loaded_waivers)


if __name__ == "__main__":
    unittest.main()
