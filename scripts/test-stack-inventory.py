#!/usr/bin/env python3
"""Offline tests for the stack workspace inventory.

Run with ``python3 scripts/test-stack-inventory.py``.  All inputs are checked-in
fixtures under ``scripts/fixtures/stack/`` or generated local git checkouts;
there is no network, registry or GitHub access.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
FIXTURES = SCRIPTS / "fixtures" / "stack"
SCRIPT = SCRIPTS / "stack" / "inventory.py"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(SCRIPTS / "single_versions") not in sys.path:
    sys.path.insert(0, str(SCRIPTS / "single_versions"))

from stack import inventory  # noqa: E402
from single_versions.checker import load_inventory  # noqa: E402


def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


class StackInventoryTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.root = pathlib.Path(self.tempdir.name)

    def write_json(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def make_repo(self, name, files):
        repo = self.root / "checkouts" / name
        repo.mkdir(parents=True)
        for rel, content in files.items():
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        env = os.environ.copy()
        env.update(
            {
                "GIT_AUTHOR_NAME": "fixture",
                "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                "GIT_COMMITTER_NAME": "fixture",
                "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
                "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z",
                "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z",
            }
        )
        subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True, env=env)
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True, env=env)
        subprocess.run(
            ["git", "commit", "-qm", "fixture"], cwd=str(repo), check=True, env=env
        )
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo),
            check=True,
            stdout=subprocess.PIPE,
            universal_newlines=True,
            env=env,
        )
        return repo, proc.stdout.strip()

    def public_checkouts(self):
        mixed_files = {
            "Cargo.toml": (
                '[workspace]\nmembers = ["crates/a", "crates/b"]\n'
                'exclude = ["tests", "vendor", "archived-probe"]\nresolver = "2"\n'
            ),
            "crates/a/Cargo.toml": (
                '[package]\nname = "alpha-core"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "crates/a/src/lib.rs": "",
            "crates/b/Cargo.toml": (
                '[package]\nname = "beta-unpublished"\nversion = "0.2.0"\n'
                'edition = "2021"\npublish = false\n'
            ),
            "crates/b/src/lib.rs": "",
            "tests/indep/Cargo.toml": (
                '[package]\nname = "hostbuf"\nversion = "1.2.3"\nedition = "2021"\n\n'
                "[workspace]\n"
            ),
            "tests/indep/src/lib.rs": "",
            "vendor/vendored/Cargo.toml": (
                '[package]\nname = "vendored-x"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "vendor/vendored/src/lib.rs": "",
            "archived-probe/Cargo.toml": (
                '[package]\nname = "old-probe"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "archived-probe/src/lib.rs": "",
        }
        mixed, mixed_sha = self.make_repo("mixed-rs", mixed_files)
        fork_files = {
            "Cargo.toml": (
                '[package]\nname = "t4a-gemm"\nversion = "0.2.0"\nedition = "2021"\n'
            ),
            "src/lib.rs": "",
        }
        fork, fork_sha = self.make_repo("upstream-fork", fork_files)
        return {
            "mixed-rs": (mixed, mixed_sha),
            "upstream-fork": (fork, fork_sha),
        }

    def test_discovery_paginates_and_accounts_for_every_repo(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        client = inventory.FixtureClient(read_json(FIXTURES / "api.json"))
        report = inventory.discover(manifest, client, "public", per_page=2)
        self.assertTrue(report["complete"])
        self.assertEqual(report["coverage_percent"], 100)
        self.assertEqual(report["summary"]["pages"], 2)
        self.assertEqual(report["summary"]["repositories_total"], 4)
        self.assertEqual(report["summary"]["repositories_active"], 2)
        self.assertEqual(report["summary"]["repositories_archived"], 1)
        self.assertEqual(report["summary"]["repositories_no_cargo"], 1)
        statuses = {r["name"]: r["status"] for r in report["repositories"]}
        self.assertEqual(
            statuses,
            {
                "archived-probe": "archived",
                "mixed-language": "no-cargo",
                "mixed-rs": "active",
                "upstream-fork": "active",
            },
        )
        # Mixed-language repo and fork are recorded.
        by_name = {r["name"]: r for r in report["repositories"]}
        self.assertTrue(by_name["upstream-fork"]["fork"])
        self.assertFalse(by_name["mixed-rs"]["fork"])
        self.assertEqual(report["unmapped_manifests"], [])
        self.assertEqual(report["unregistered_repositories"], [])
        self.assertEqual(report["unknown"], [])
        self.assertNotIn("private-lab", [r["name"] for r in report["repositories"]])
        self.assertNotIn("private-lab", json.dumps(report))

    def test_missing_reviewed_repository_fails_closed(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        api = copy.deepcopy(read_json(FIXTURES / "api.json"))
        api["repository_pages"] = [
            [repo for repo in page if repo["name"] != "mixed-language"]
            for page in api["repository_pages"]
        ]
        report = inventory.discover(manifest, inventory.FixtureClient(api), "public", per_page=2)
        self.assertFalse(report["complete"])
        self.assertIsNone(report["coverage_percent"])
        self.assertEqual(report["summary"]["repositories_total"], 3)
        self.assertIn(
            {"repo": "mixed-language", "path": None, "kind": "repository"},
            report["missing_reviewed"],
        )
        fixture = self.write_json("api-missing.json", api)
        report_out = self.root / "missing.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "discover",
                "--manifest",
                str(FIXTURES / "manifest.json"),
                "--api-fixture",
                str(fixture),
                "--scope",
                "public",
                "--per-page",
                "2",
                "--report-out",
                str(report_out),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(read_json(report_out)["complete"])

    def test_reviewed_archived_and_fork_mismatch_fails_closed(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        api = copy.deepcopy(read_json(FIXTURES / "api.json"))
        for page in api["repository_pages"]:
            for repo in page:
                if repo["name"] == "archived-probe":
                    repo["archived"] = False
                if repo["name"] == "upstream-fork":
                    repo["isFork"] = False
        report = inventory.discover(manifest, inventory.FixtureClient(api), "public", per_page=2)
        self.assertFalse(report["complete"])
        self.assertIsNone(report["coverage_percent"])
        self.assertIn(
            {"repo": "archived-probe", "path": None, "kind": "archived"},
            report["missing_reviewed"],
        )
        self.assertIn(
            {"repo": "upstream-fork", "path": None, "kind": "fork"},
            report["missing_reviewed"],
        )

    def test_per_page_below_one_is_rejected(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        client = inventory.FixtureClient(read_json(FIXTURES / "api.json"))
        with self.assertRaises(inventory.InventoryError):
            inventory.discover(manifest, client, "public", per_page=0)
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "discover",
                "--manifest",
                str(FIXTURES / "manifest.json"),
                "--api-fixture",
                str(FIXTURES / "api.json"),
                "--scope",
                "public",
                "--per-page",
                "0",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--per-page", proc.stderr)

    def test_fatal_listing_error_exits_2_without_report(self):
        api = read_json(FIXTURES / "api.json")
        api["repository_pages"] = [{"not": "a page"}]
        fixture = self.write_json("api-malformed.json", api)
        report_out = self.root / "malformed.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "discover",
                "--manifest",
                str(FIXTURES / "manifest.json"),
                "--api-fixture",
                str(fixture),
                "--scope",
                "public",
                "--report-out",
                str(report_out),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("error:", proc.stderr)
        self.assertFalse(report_out.exists())

    def test_contradictory_scope_and_visibility_are_rejected(self):
        raw = read_json(FIXTURES / "manifest.json")
        private_public_scope = copy.deepcopy(raw)
        repo = [
            r for r in private_public_scope["repositories"] if r["name"] == "mixed-rs"
        ][0]
        repo["visibility"] = "private"
        with self.assertRaises(inventory.InventoryError):
            inventory.load_manifest(self.write_json("bad1.json", private_public_scope))
        omitted_scope = copy.deepcopy(raw)
        repo = [r for r in omitted_scope["repositories"] if r["name"] == "mixed-rs"][0]
        del repo["scope"]
        repo["visibility"] = "private"
        with self.assertRaises(inventory.InventoryError):
            inventory.load_manifest(self.write_json("bad2.json", omitted_scope))

    def test_private_discovery_scope_contains_only_private_repo(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        client = inventory.FixtureClient(read_json(FIXTURES / "api.json"))
        report = inventory.discover(manifest, client, "private", per_page=2)
        self.assertTrue(report["complete"])
        self.assertEqual(report["visibility"], "private")
        self.assertEqual(report["summary"]["repositories_total"], 1)
        self.assertEqual(
            [r["name"] for r in report["repositories"]], ["private-lab"]
        )
        self.assertEqual(report["repositories"][0]["visibility"], "private")

    def test_discovery_descends_truncated_tree_listing(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest-truncated.json")
        client = inventory.FixtureClient(read_json(FIXTURES / "api-truncated.json"))
        report = inventory.discover(manifest, client, "public")
        self.assertTrue(report["complete"])
        self.assertEqual(report["repositories"][0]["status"], "active")
        self.assertEqual(
            report["repositories"][0]["cargo_manifests"],
            ["Cargo.toml", "sub/Cargo.toml"],
        )
        self.assertEqual(report["unmapped_manifests"], [])

    def test_partial_listing_is_unknown_never_clean(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest-partial.json")
        client = inventory.FixtureClient(read_json(FIXTURES / "api-partial.json"))
        report = inventory.discover(manifest, client, "public")
        self.assertFalse(report["complete"])
        self.assertIsNone(report["coverage_percent"])
        self.assertEqual(report["summary"]["repositories_inaccessible"], 1)
        self.assertEqual([u["repo"] for u in report["unknown"]], ["partial-rs"])
        self.assertEqual(report["repositories"][0]["status"], "inaccessible")
        text = inventory._discovery_markdown(report)
        self.assertIn("partial (unknown", text)
        self.assertNotIn("100%", text)

    def test_discovery_flags_unmapped_manifest_and_unregistered_repo(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        mixed = [r for r in manifest["repositories"] if r["name"] == "mixed-rs"][0]
        mixed["exclusions"] = [
            exc for exc in mixed["exclusions"] if exc["path"] != "archived-probe/Cargo.toml"
        ]
        api = read_json(FIXTURES / "api.json")
        api = copy.deepcopy(api)
        api["repository_pages"][1].append({"name": "new-rs", "archived": False, "isFork": False, "default_branch": {"name": "main"}})
        api["commits"]["tensor4all/new-rs"] = "1" * 40
        api["trees"]["tensor4all/new-rs@" + "1" * 40] = {
            "recursive": {
                "truncated": False,
                "tree": [{"path": "Cargo.toml", "type": "blob", "sha": "2" * 40}],
            }
        }
        report = inventory.discover(manifest, inventory.FixtureClient(api), "public")
        self.assertFalse(report["complete"])
        self.assertIsNone(report["coverage_percent"])
        self.assertEqual(
            report["unmapped_manifests"],
            [
                {"repo": "mixed-rs", "path": "archived-probe/Cargo.toml"},
                {"repo": "new-rs", "path": "Cargo.toml"},
            ],
        )
        self.assertIn("new-rs", report["unregistered_repositories"])
        manifest_with_unresolved = inventory.load_manifest(FIXTURES / "manifest.json")
        manifest_with_unresolved["unresolved"] = [
            {"repo": "mixed-rs", "manifest": "Cargo.toml", "reason": "fixture", "scope": "public"}
        ]
        report2 = inventory.discover(
            manifest_with_unresolved,
            inventory.FixtureClient(read_json(FIXTURES / "api.json")),
            "public",
        )
        self.assertFalse(report2["complete"])
        self.assertEqual([u["repo"] for u in report2["unresolved"]], ["mixed-rs"])

    def test_generate_public_baseline(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        repos = self.public_checkouts()
        checkouts_dir = self.root / "checkouts"
        owned, coverage = inventory.generate(
            manifest, str(checkouts_dir), "public", previous_owned=None
        )
        self.assertTrue(coverage["complete"])
        self.assertEqual(coverage["status"], "complete")
        self.assertEqual(coverage["coverage_percent"], 100)
        self.assertEqual(
            owned,
            {
                "schema": 1,
                "packages": [
                    "alpha-core",
                    "beta-unpublished",
                    "hostbuf",
                    "old-name",
                    "t4a-gemm",
                ],
            },
        )
        self.assertEqual(coverage["visibility"], "public")
        self.assertEqual(coverage["summary"]["repositories_denominator"], 4)
        self.assertEqual(coverage["summary"]["repositories_with_roots"], 2)
        self.assertEqual(coverage["summary"]["repositories_scanned"], 2)
        self.assertEqual(coverage["summary"]["roots_total"], 3)
        self.assertEqual(coverage["summary"]["roots_scanned"], 3)
        self.assertEqual(coverage["summary"]["packages_unpublished"], 1)
        self.assertEqual(coverage["summary"]["exclusions"], 2)
        self.assertEqual(coverage["summary"]["historical_names"], 1)
        self.assertEqual(
            [item["path"] for item in coverage["exclusions"]],
            ["archived-probe/Cargo.toml", "vendor/vendored/Cargo.toml"],
        )
        package_by_name = {p["name"]: p for p in coverage["packages"]}
        self.assertFalse(package_by_name["beta-unpublished"]["publishable"])
        self.assertTrue(package_by_name["alpha-core"]["publishable"])
        self.assertTrue(package_by_name["old-name"]["historical"])
        self.assertEqual(
            package_by_name["hostbuf"]["manifest"], "tests/indep/Cargo.toml"
        )
        self.assertEqual(package_by_name["hostbuf"]["sha"], repos["mixed-rs"][1])
        self.assertEqual(package_by_name["t4a-gemm"]["sha"], repos["upstream-fork"][1])
        # Nested independent workspace and root-lock members both appear.
        roots = {(r["repo"], r["manifest"]): r for r in coverage["roots"]}
        self.assertEqual(
            sorted(m["name"] for m in roots[("mixed-rs", "Cargo.toml")]["members"]),
            ["alpha-core", "beta-unpublished"],
        )
        self.assertEqual(
            [m["name"] for m in roots[("mixed-rs", "tests/indep/Cargo.toml")]["members"]],
            ["hostbuf"],
        )
        # The excluded archived probe and vendored crate never reach owned.json.
        self.assertNotIn("old-probe", owned["packages"])
        self.assertNotIn("vendored-x", owned["packages"])
        # #195 accepts the generated inventory and sees the new managed names.
        owned_path = self.write_json("owned.json", owned)
        self.assertEqual(
            load_inventory(str(owned_path)),
            ["alpha-core", "beta-unpublished", "hostbuf", "old-name", "t4a-gemm"],
        )

    def test_public_output_never_contains_private_entries(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        self.public_checkouts()
        private_files = {
            "Cargo.toml": (
                '[package]\nname = "private-crate"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "src/lib.rs": "",
        }
        self.make_repo("private-lab", private_files)
        checkouts_dir = self.root / "checkouts"
        owned, coverage = inventory.generate(
            manifest, str(checkouts_dir), "public", previous_owned=None
        )
        public_text = json.dumps(owned) + json.dumps(coverage) + inventory.render_coverage_markdown(coverage)
        for secret in ("private-crate", "private-old", "private-lab"):
            self.assertNotIn(secret, public_text)
        owned_private, coverage_private = inventory.generate(
            manifest, str(checkouts_dir), "private", previous_owned=None
        )
        self.assertEqual(
            owned_private["packages"], ["private-crate", "private-old"]
        )
        self.assertEqual(coverage_private["visibility"], "private")
        self.assertTrue(private_ok(coverage_private))

    def test_generate_is_deterministic(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        self.public_checkouts()
        checkouts_dir = self.root / "checkouts"
        out1 = self.root / "out1"
        out2 = self.root / "out2"
        command = [
            sys.executable,
            str(SCRIPT),
            "generate",
            "--manifest",
            str(FIXTURES / "manifest.json"),
            "--checkouts",
            str(checkouts_dir),
            "--scope",
            "public",
        ]
        for out in (out1, out2):
            out.mkdir()
            subprocess.run(
                command
                + [
                    "--owned-out",
                    str(out / "owned.json"),
                    "--coverage-json",
                    str(out / "coverage.json"),
                    "--coverage-md",
                    str(out / "coverage.md"),
                ],
                check=True,
                cwd=str(self.root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
        for name in ("owned.json", "coverage.json", "coverage.md"):
            self.assertEqual((out1 / name).read_bytes(), (out2 / name).read_bytes())

    def test_unresolved_root_preserves_previously_owned_name(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        # Only mixed-rs is available; upstream-fork cannot be scanned.
        mixed_files = {
            "Cargo.toml": (
                '[workspace]\nmembers = ["crates/a"]\n'
                'exclude = ["tests", "vendor", "archived-probe"]\nresolver = "2"\n'
            ),
            "crates/a/Cargo.toml": (
                '[package]\nname = "alpha-core"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "crates/a/src/lib.rs": "",
            "tests/indep/Cargo.toml": (
                '[package]\nname = "hostbuf"\nversion = "1.2.3"\nedition = "2021"\n\n'
                "[workspace]\n"
            ),
            "tests/indep/src/lib.rs": "",
            "vendor/vendored/Cargo.toml": (
                '[package]\nname = "vendored-x"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "vendor/vendored/src/lib.rs": "",
            "archived-probe/Cargo.toml": (
                '[package]\nname = "old-probe"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "archived-probe/src/lib.rs": "",
        }
        self.make_repo("mixed-rs", mixed_files)
        previous_obj = {"schema": 1, "packages": ["alpha-core", "old-crate"]}
        previous = self.write_json("previous-owned.json", previous_obj)
        prev_digest = "sha256:" + hashlib.sha256(
            inventory._canonical_json_bytes(
                {"schema": 1, "packages": sorted(previous_obj["packages"])}
            )
        ).hexdigest()
        previous_coverage = self.write_json(
            "previous-coverage.json",
            {
                "schema": 1,
                "visibility": "public",
                "content_digest": prev_digest,
            },
        )
        checkouts_dir = self.root / "checkouts"
        owned, coverage = inventory.generate(
            manifest,
            str(checkouts_dir),
            "public",
            previous_owned=str(previous),
            previous_coverage=str(previous_coverage),
        )
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["status"], "partial")
        self.assertIsNone(coverage["coverage_percent"])
        self.assertEqual(coverage["summary"]["roots_unresolved"], 1)
        self.assertEqual(
            [item["repo"] for item in coverage["unresolved"]], ["upstream-fork"]
        )
        self.assertEqual(coverage["preserved_previous_names"], ["old-crate"])
        self.assertIn("old-crate", owned["packages"])
        markdown = inventory.render_coverage_markdown(coverage)
        self.assertIn("partial (not 100%", markdown)
        self.assertNotIn("100% (complete)", markdown)

    def test_partial_generation_refuses_without_previous_and_rejects_wrong_scope(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        mixed_files = {
            "Cargo.toml": (
                '[workspace]\nmembers = ["crates/a"]\n'
                'exclude = ["tests", "vendor", "archived-probe"]\nresolver = "2"\n'
            ),
            "crates/a/Cargo.toml": (
                '[package]\nname = "alpha-core"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "crates/a/src/lib.rs": "",
        }
        self.make_repo("mixed-rs", mixed_files)
        checkouts_dir = self.root / "checkouts"
        with self.assertRaises(inventory.InventoryError):
            inventory.generate(manifest, str(checkouts_dir), "public")
        previous_obj = {"schema": 1, "packages": ["alpha-core", "private-old"]}
        previous = self.write_json("previous-owned.json", previous_obj)
        digest = "sha256:" + hashlib.sha256(
            inventory._canonical_json_bytes(
                {"schema": 1, "packages": sorted(previous_obj["packages"])}
            )
        ).hexdigest()
        wrong_scope = self.write_json(
            "wrong-scope.json",
            {"schema": 1, "visibility": "private", "content_digest": digest},
        )
        with self.assertRaises(inventory.InventoryError):
            inventory.generate(
                manifest,
                str(checkouts_dir),
                "public",
                previous_owned=str(previous),
                previous_coverage=str(wrong_scope),
            )
        existing = self.write_json("existing-owned.json", {"schema": 1, "packages": ["alpha-core"]})
        before = existing.read_text(encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "generate",
                "--manifest",
                str(FIXTURES / "manifest.json"),
                "--checkouts",
                str(checkouts_dir),
                "--scope",
                "public",
                "--owned-out",
                str(existing),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(existing.read_text(encoding="utf-8"), before)

    def test_member_manifest_registered_as_root_is_unresolved(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        files = {
            "Cargo.toml": (
                '[workspace]\nmembers = ["crates/a"]\nresolver = "2"\n'
            ),
            "crates/a/Cargo.toml": (
                '[package]\nname = "alpha-core"\nversion = "0.1.0"\nedition = "2021"\n'
            ),
            "crates/a/src/lib.rs": "",
        }
        self.make_repo("mixed-rs", files)
        mixed = [r for r in manifest["repositories"] if r["name"] == "mixed-rs"][0]
        mixed["roots"].append(
            {
                "manifest": "crates/a/Cargo.toml",
                "role": "both",
                "lock_policy": "tracked",
                "supported_configurations": [
                    {
                        "id": "manifest-default",
                        "target": "x86_64-unknown-linux-gnu",
                        "default_features": True,
                        "features": [],
                    }
                ],
                "existing_checks": [],
                "owner": "shinaoka",
                "scope": "public",
            }
        )
        previous = self.write_json(
            "previous-owned.json", {"schema": 1, "packages": ["alpha-core"]}
        )
        owned, coverage = inventory.generate(
            manifest,
            str(self.root / "checkouts"),
            "public",
            previous_owned=str(previous),
        )
        self.assertFalse(coverage["complete"])
        reasons = " ".join(item["reason"] for item in coverage["unresolved"])
        self.assertIn("belongs to workspace root", reasons)
        self.assertIn("alpha-core", owned["packages"])

    def test_empty_scope_generation_is_refused(self):
        manifest = inventory.load_manifest(FIXTURES / "manifest.json")
        # Remove the only private repository so the private scope has no names.
        manifest["repositories"] = [
            r for r in manifest["repositories"] if r["scope"] == "public"
        ]
        self.public_checkouts()
        with self.assertRaises(inventory.InventoryError):
            inventory.generate(manifest, str(self.root / "checkouts"), "private")

    def test_discovery_cli_with_fixture_and_partial_exit_code(self):
        report_out = self.root / "discovery.json"
        md_out = self.root / "discovery.md"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "discover",
                "--manifest",
                str(FIXTURES / "manifest.json"),
                "--api-fixture",
                str(FIXTURES / "api.json"),
                "--scope",
                "public",
                "--per-page",
                "2",
                "--report-out",
                str(report_out),
                "--markdown-out",
                str(md_out),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(read_json(report_out)["complete"])
        self.assertIn("Visibility: `public`", md_out.read_text(encoding="utf-8"))
        partial = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "discover",
                "--manifest",
                str(FIXTURES / "manifest-partial.json"),
                "--api-fixture",
                str(FIXTURES / "api-partial.json"),
                "--scope",
                "public",
                "--report-out",
                str(self.root / "partial.json"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.assertEqual(partial.returncode, 1)
        self.assertFalse(read_json(self.root / "partial.json")["complete"])


def private_ok(coverage):
    return coverage["complete"] and coverage["coverage_percent"] == 100


if __name__ == "__main__":
    unittest.main()
