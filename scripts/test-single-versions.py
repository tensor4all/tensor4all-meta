#!/usr/bin/env python3
"""Offline tests for the Cargo single-version checker.

Run with ``python3 scripts/test-single-versions.py``.  The tests use only the
Python standard library, local checked-in fixtures and generated path-only Cargo
workspaces.  No network, registry, sibling repository or GitHub access is used.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
FIXTURES = SCRIPTS / "fixtures" / "single-versions"
SYNTHETIC = FIXTURES / "synthetic"
SCRIPT = SCRIPTS / "check-single-versions.py"
INVENTORY = FIXTURES / "cpu-stack-owned.json"
TARGET = "aarch64-apple-darwin"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from single_versions import checker  # noqa: E402


def load_cli_module():
    spec = importlib.util.spec_from_file_location("check_single_versions_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli_module = load_cli_module()


def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def fixture_metadata_tree(prefix):
    return (
        read_json(SYNTHETIC / (prefix + "-metadata.json")),
        (SYNTHETIC / (prefix + "-tree.txt")).read_text(encoding="utf-8"),
    )


def digest_tree(paths):
    h = hashlib.sha256()
    for path in sorted(paths, key=lambda item: str(item)):
        h.update(str(path).encode())
        h.update(pathlib.Path(path).read_bytes())
    return h.hexdigest()


class FixtureCase(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.cargo_home = pathlib.Path(self.tempdir.name) / "cargo-home"
        self.cargo_home.mkdir()
        self.cwd = pathlib.Path(self.tempdir.name) / "cwd"
        self.cwd.mkdir()

    def run_cli(self, manifest, inventory, target=TARGET, extra=(), expect=None):
        env = os.environ.copy()
        env["CARGO_HOME"] = str(self.cargo_home)
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--manifest-path",
            str(manifest),
            "--inventory",
            str(inventory),
            "--target",
            target,
            "--format",
            "json",
        ] + list(extra)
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


class CheckedInFixtureTests(FixtureCase):
    def test_reduced_threadteam_split(self):
        manifest = FIXTURES / "threadteam-split" / "Cargo.toml"
        proc, data = self.run_cli(manifest, INVENTORY, expect=1)
        self.assertEqual(data["status"], "duplicate")
        self.assertEqual(len(data["duplicates"]), 1)
        dup = data["duplicates"][0]
        self.assertEqual(dup["name"], "threadteam")
        by_version = {i["version"]: i for i in dup["instances"]}
        self.assertEqual(sorted(by_version), ["0.6.1", "0.7.4"])
        old, new = by_version["0.6.1"], by_version["0.7.4"]
        self.assertEqual(old["requirements"], ["=0.6.1"])
        self.assertEqual(new["requirements"], ["=0.7.4"])
        self.assertEqual(len(old["path"]), 3)
        self.assertIn("colmat", old["path"][1])
        self.assertIn("threadteam-old", old["path"][2])
        self.assertEqual(len(new["path"]), 2)
        self.assertIn("threadteam-new", new["path"][1])
        # Diagnostics also mention both IDs and version requirements in text mode.
        text_env = os.environ.copy()
        text_env["CARGO_HOME"] = str(self.cargo_home)
        proc_text = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--manifest-path",
                str(manifest),
                "--inventory",
                str(INVENTORY),
                "--target",
                TARGET,
            ],
            cwd=str(self.cwd),
            env=text_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=120,
        )
        self.assertEqual(proc_text.returncode, 1)
        self.assertIn("status: duplicate", proc_text.stdout)
        self.assertIn("duplicate: threadteam", proc_text.stdout)
        self.assertIn("version: 0.6.1", proc_text.stdout)
        self.assertIn("version: 0.7.4", proc_text.stdout)
        self.assertIn("requirements: =0.6.1", proc_text.stdout)
        self.assertIn("requirements: =0.7.4", proc_text.stdout)
        self.assertIn(" -> ", proc_text.stdout)
        self.assertEqual(proc.stderr, proc_text.stderr)

    def test_coordinated_clean(self):
        manifest = FIXTURES / "threadteam-clean" / "Cargo.toml"
        proc, data = self.run_cli(manifest, INVENTORY, expect=0)
        self.assertEqual(data["status"], "clean")
        self.assertEqual(data["duplicates"], [])
        self.assertEqual(data["checked"], ["colmat", "consumer", "threadteam"])
        self.assertEqual(data["errors"], [])

    def test_clean_upstream_becomes_failure_at_final_consumer(self):
        _, clean = self.run_cli(
            FIXTURES / "threadteam-clean" / "Cargo.toml", INVENTORY, expect=0
        )
        self.assertEqual(clean["status"], "clean")
        _, final = self.run_cli(
            FIXTURES / "final-consumer" / "Cargo.toml", INVENTORY, expect=1
        )
        self.assertEqual(final["status"], "duplicate")
        dup = final["duplicates"][0]
        self.assertEqual(dup["name"], "threadteam")
        by_version = {i["version"]: i for i in dup["instances"]}
        self.assertEqual(sorted(by_version), ["0.6.1", "0.7.4"])
        old = by_version["0.6.1"]
        self.assertEqual(old["requirements"], ["=0.6.1"])
        self.assertEqual(len(old["path"]), 2)
        new = by_version["0.7.4"]
        self.assertEqual(new["requirements"], ["=0.7.4"])
        self.assertEqual(len(new["path"]), 3)
        self.assertIn("colmat-new", new["path"][1])

    def test_json_is_deterministic_and_text_agrees(self):
        manifest = FIXTURES / "threadteam-split" / "Cargo.toml"
        proc1, data1 = self.run_cli(manifest, INVENTORY, expect=1)
        proc2, data2 = self.run_cli(manifest, INVENTORY, expect=1)
        self.assertEqual(proc1.stdout, proc2.stdout)
        self.assertEqual(data1, data2)
        self.assertEqual(data1["target"], TARGET)
        self.assertEqual(data1["features"], [])
        self.assertIs(data1["default_features"], True)

    def test_unmanaged_duplicate_is_not_reported(self):
        inventory = pathlib.Path(self.tempdir.name) / "owned.json"
        inventory.write_text('{"schema":1,"packages":["hostbuf"]}\n', encoding="utf-8")
        manifest = FIXTURES / "threadteam-split" / "Cargo.toml"
        _, data = self.run_cli(manifest, inventory, expect=0)
        self.assertEqual(data["status"], "clean")
        self.assertEqual(data["checked"], ["consumer"])

    def test_inputs_unchanged_on_success_and_failure(self):
        manifest = FIXTURES / "threadteam-split" / "Cargo.toml"
        files = [
            manifest.with_name("Cargo.lock"),
            manifest.with_name("Cargo.toml"),
            manifest.parent / "vendor" / "colmat-old" / "Cargo.toml",
            manifest.parent / "vendor" / "threadteam-old" / "Cargo.toml",
            manifest.parent / "vendor" / "threadteam-new" / "Cargo.toml",
        ]
        before = digest_tree(files)
        self.run_cli(manifest, INVENTORY, expect=1)
        self.assertEqual(before, digest_tree(files))
        bad_inventory = pathlib.Path(self.tempdir.name) / "bad.json"
        bad_inventory.write_text('{"schema":1,"packages":[]}\n', encoding="utf-8")
        self.run_cli(manifest, bad_inventory, expect=2)
        self.assertEqual(before, digest_tree(files))

    def test_tree_parser_strips_proc_macro_marker(self):
        entries = checker.parse_tree(
            "0app v0.1.0 (/tmp/app)\n"
            "1helper v1.0.0 (proc-macro)\n"
            "1pathhelper v1.0.0 (proc-macro) (/tmp/pathhelper)\n"
        )
        self.assertEqual(entries[1]["name"], "helper")
        self.assertEqual(entries[1]["version"], "1.0.0")
        self.assertIsNone(entries[1]["hint"])
        self.assertEqual(entries[2]["hint"], "/tmp/pathhelper")

    def test_git_source_hint_accepts_abbreviated_revision(self):
        source = "git+https://example.invalid/r.git?rev=abcdef0123456789#abcdef0123456789"
        pkg = {
            "name": "r",
            "version": "1.0.0",
            "source": source,
            "manifest_path": None,
        }
        self.assertTrue(
            checker._hint_matches(pkg, "https://example.invalid/r.git?rev=abcdef0123456789#abcdef01")
        )
        self.assertFalse(
            checker._hint_matches(pkg, "https://example.invalid/r.git?rev=abcdef0123456789#deadbeef")
        )
        queryless = {
            "name": "r",
            "version": "1.0.0",
            "source": "git+https://example.invalid/r.git#abcdef0123456789",
            "manifest_path": None,
        }
        self.assertTrue(
            checker._hint_matches(queryless, "https://example.invalid/r.git#abcdef01")
        )

    def test_target_specific_requirement_uses_active_target_only(self):
        parent = {
            "id": "p",
            "dependencies": [
                {
                    "name": "tt",
                    "rename": None,
                    "req": "=2.0.0",
                    "kind": None,
                    "target": None,
                    "path": None,
                },
                {
                    "name": "tt",
                    "rename": None,
                    "req": "=1.0.0",
                    "kind": None,
                    "target": 'cfg(target_os = "macos")',
                    "path": None,
                },
            ],
        }
        child = {"id": "c", "name": "tt"}
        self.assertEqual(
            checker._edge_requirements(parent, child, [("tt", None)]), ["=2.0.0"]
        )
        self.assertEqual(
            checker._edge_requirements(
                parent, child, [("tt", 'cfg(target_os = "macos")')]
            ),
            ["=1.0.0"],
        )

    def test_orphan_repeated_subtree_marker_exits_2(self):
        metadata, tree = fixture_metadata_tree("diamond")
        tree = tree.replace(
            "2d v1.0.0 (/fx/diamond/d)\n",
            "2d v1.0.0 (/fx/diamond/d) (*)\n",
            1,
        )
        with self.assertRaises(checker.CheckError):
            checker.evaluate(
                str(FIXTURES / "threadteam-clean" / "Cargo.toml"),
                ["d"],
                TARGET,
                [],
                True,
                metadata=metadata,
                tree_text=tree,
            )

    def test_synthetic_diamond_repeated_subtree_is_clean(self):
        metadata, tree = fixture_metadata_tree("diamond")
        result = checker.evaluate(
            str(FIXTURES / "threadteam-clean" / "Cargo.toml"),
            ["d"],
            TARGET,
            [],
            True,
            metadata=metadata,
            tree_text=tree,
        )
        self.assertEqual(result["status"], "clean")
        self.assertEqual(result["checked"], ["a", "d"])

    def test_synthetic_alias_uses_canonical_name(self):
        metadata, tree = fixture_metadata_tree("alias-split")
        result = checker.evaluate(
            str(FIXTURES / "threadteam-clean" / "Cargo.toml"),
            ["colmat"],
            TARGET,
            [],
            True,
            metadata=metadata,
            tree_text=tree,
        )
        self.assertEqual(result["status"], "duplicate")
        dup = result["duplicates"][0]
        self.assertEqual(dup["name"], "colmat")
        self.assertEqual(
            sorted(i["requirements"] for i in dup["instances"]),
            [["^0.36"], ["^0.37"]],
        )

    def test_synthetic_same_version_two_sources_split(self):
        metadata, tree = fixture_metadata_tree("same-version-sources")
        result = checker.evaluate(
            str(FIXTURES / "threadteam-clean" / "Cargo.toml"),
            ["dup"],
            TARGET,
            [],
            True,
            metadata=metadata,
            tree_text=tree,
        )
        self.assertEqual(result["status"], "duplicate")
        instances = result["duplicates"][0]["instances"]
        self.assertEqual([i["version"] for i in instances], ["1.0.0", "1.0.0"])
        self.assertEqual(
            [i["source"] for i in instances],
            [
                "git+https://example.invalid/dup#deadbeef",
                "registry+https://example.invalid/index",
            ],
        )
        self.assertEqual(len({i["id"] for i in instances}), 2)

    def test_synthetic_repeated_subtree_and_tie_breaking(self):
        metadata, tree = fixture_metadata_tree("tie")
        result = checker.evaluate(
            str(FIXTURES / "threadteam-clean" / "Cargo.toml"),
            ["x"],
            TARGET,
            [],
            True,
            metadata=metadata,
            tree_text=tree,
        )
        self.assertEqual(result["status"], "duplicate")
        instances = result["duplicates"][0]["instances"]
        old = [i for i in instances if i["version"] == "1.0.0"][0]
        # Paths a->b->x-old and a->c->x-old are equal length; lexical ID tie breaks.
        self.assertEqual(
            old["path"],
            [
                "/fx/tie/a#a@1.0.0",
                "/fx/tie/b#b@1.0.0",
                "/fx/tie/x-old#x@1.0.0",
            ],
        )
        self.assertEqual(old["requirements"], ["=1.0.0"])

    def test_synthetic_ambiguous_join_exits_2(self):
        metadata, tree = fixture_metadata_tree("ambiguous")
        dummy_manifest = FIXTURES / "threadteam-clean" / "Cargo.toml"
        import io
        from contextlib import redirect_stdout

        with mock.patch.object(
            checker, "run_metadata", return_value=metadata
        ), mock.patch.object(checker, "run_tree", return_value=tree), redirect_stdout(io.StringIO()):
            code = cli_module.main(
                [
                    "--manifest-path",
                    str(dummy_manifest),
                    "--inventory",
                    str(INVENTORY),
                    "--target",
                    TARGET,
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(code, 2)


class TempWorkspaceCase(FixtureCase):
    def make_workspace(self, root_manifest, packages, generate_lock=True, root_name="ws"):
        root = pathlib.Path(self.tempdir.name) / root_name
        root.mkdir()
        (root / "Cargo.toml").write_text(root_manifest, encoding="utf-8")
        for rel, content in packages.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        if generate_lock:
            env = os.environ.copy()
            env["CARGO_HOME"] = str(self.cargo_home)
            env["CARGO_TERM_COLOR"] = "never"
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
                "generate-lockfile failed:\n{}\n{}".format(proc.stdout, proc.stderr),
            )
        return root

    def simple_dep(self, name, version):
        return (
            '[package]\nname = "{}"\nversion = "{}"\nedition = "2021"\n'.format(
                name, version
            )
        )

    def lib_rs(self):
        return ""

    def base_packages(self, names_versions):
        packages = {}
        for dirname, name, version in names_versions:
            base = "vendor/{}/".format(dirname)
            packages[base + "Cargo.toml"] = self.simple_dep(name, version)
            packages[base + "src/lib.rs"] = self.lib_rs()
        packages["src/lib.rs"] = self.lib_rs()
        return packages

    def test_default_and_optional_feature_selection(self):
        manifest = """\
[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[workspace]
exclude = ["vendor"]

[dependencies]
threadteam = { version = "=0.7.4", path = "vendor/new" }
old = { package = "threadteam", version = "=0.6.1", path = "vendor/old", optional = true }

[features]
default = ["old"]
old = ["dep:old"]
"""
        packages = self.base_packages(
            [("new", "threadteam", "0.7.4"), ("old", "threadteam", "0.6.1")]
        )
        root = self.make_workspace(manifest, packages)
        inventory = pathlib.Path(self.tempdir.name) / "owned.json"
        inventory.write_text('{"schema":1,"packages":["threadteam"]}\n', encoding="utf-8")

        _, default_data = self.run_cli(root / "Cargo.toml", inventory, expect=1)
        self.assertEqual(default_data["status"], "duplicate")
        self.assertIs(default_data["default_features"], True)

        _, nodefault = self.run_cli(
            root / "Cargo.toml",
            inventory,
            extra=["--no-default-features"],
            expect=0,
        )
        self.assertEqual(nodefault["status"], "clean")
        self.assertIs(nodefault["default_features"], False)
        self.assertEqual(nodefault["checked"], ["consumer", "threadteam"])

        _, enabled = self.run_cli(
            root / "Cargo.toml",
            inventory,
            extra=["--no-default-features", "--features", "old"],
            expect=1,
        )
        self.assertEqual(enabled["status"], "duplicate")
        self.assertEqual(enabled["features"], ["old"])
        self.assertIs(enabled["default_features"], False)

    def test_mutually_exclusive_target_edges_separate_runs(self):
        manifest = """\
[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[workspace]
exclude = ["vendor"]

[dependencies]
threadteam = { version = "=0.7.4", path = "vendor/new" }

[target.'cfg(target_os = "macos")'.dependencies]
old = { package = "threadteam", version = "=0.6.1", path = "vendor/old" }
"""
        packages = self.base_packages(
            [("new", "threadteam", "0.7.4"), ("old", "threadteam", "0.6.1")]
        )
        root = self.make_workspace(manifest, packages)
        inventory = pathlib.Path(self.tempdir.name) / "owned.json"
        inventory.write_text('{"schema":1,"packages":["threadteam"]}\n', encoding="utf-8")

        _, mac = self.run_cli(
            root / "Cargo.toml", inventory, target="aarch64-apple-darwin", expect=1
        )
        self.assertEqual(mac["status"], "duplicate")
        _, linux = self.run_cli(
            root / "Cargo.toml", inventory, target="x86_64-unknown-linux-gnu", expect=0
        )
        self.assertEqual(linux["status"], "clean")
        self.assertEqual(linux["target"], "x86_64-unknown-linux-gnu")

    def test_build_and_dev_only_duplicates_are_ignored(self):
        manifest = """\
[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[workspace]
exclude = ["vendor"]

[dependencies]
threadteam = { version = "=0.7.4", path = "vendor/tt-new" }
hostbuf = { version = "=1.1.0", path = "vendor/hb-new" }

[dev-dependencies]
tt-old = { package = "threadteam", version = "=0.6.1", path = "vendor/tt-old" }

[build-dependencies]
hb-old = { package = "hostbuf", version = "=1.0.0", path = "vendor/hb-old" }
"""
        packages = self.base_packages(
            [
                ("tt-new", "threadteam", "0.7.4"),
                ("tt-old", "threadteam", "0.6.1"),
                ("hb-new", "hostbuf", "1.1.0"),
                ("hb-old", "hostbuf", "1.0.0"),
            ]
        )
        root = self.make_workspace(manifest, packages)
        inventory = pathlib.Path(self.tempdir.name) / "owned.json"
        inventory.write_text(
            '{"schema":1,"packages":["threadteam","hostbuf"]}\n', encoding="utf-8"
        )
        _, data = self.run_cli(root / "Cargo.toml", inventory, expect=0)
        self.assertEqual(data["status"], "clean")
        self.assertEqual(data["checked"], ["consumer", "hostbuf", "threadteam"])

    def test_workspace_members_outside_default_members(self):
        root_manifest = """\
[workspace]
members = ["a", "b"]
default-members = ["a"]
exclude = ["vendor"]
resolver = "2"
"""
        packages = {
            "a/Cargo.toml": """\
[package]
name = "a"
version = "0.1.0"
edition = "2021"

[dependencies]
threadteam = { version = "=0.7.4", path = "../vendor/new" }
""",
            "a/src/lib.rs": "",
            "b/Cargo.toml": """\
[package]
name = "b"
version = "0.1.0"
edition = "2021"

[dependencies]
threadteam = { version = "=0.6.1", path = "../vendor/old" }
""",
            "b/src/lib.rs": "",
            "vendor/new/Cargo.toml": self.simple_dep("threadteam", "0.7.4"),
            "vendor/new/src/lib.rs": "",
            "vendor/old/Cargo.toml": self.simple_dep("threadteam", "0.6.1"),
            "vendor/old/src/lib.rs": "",
        }
        root = self.make_workspace(root_manifest, packages)
        inventory = pathlib.Path(self.tempdir.name) / "owned.json"
        inventory.write_text('{"schema":1,"packages":["threadteam"]}\n', encoding="utf-8")
        _, data = self.run_cli(root / "Cargo.toml", inventory, expect=1)
        self.assertEqual(data["status"], "duplicate")
        instances = data["duplicates"][0]["instances"]
        roots = sorted(instance["path"][0].split("/")[-1].split("#")[0] for instance in instances)
        self.assertEqual(roots, ["a", "b"])

    def test_managed_name_outside_old_regex(self):
        manifest = """\
[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[workspace]
exclude = ["vendor"]

[dependencies]
hb-new = { package = "hostbuf", version = "=1.1.0", path = "vendor/new" }
hb-old = { package = "hostbuf", version = "=1.0.0", path = "vendor/old" }
"""
        packages = self.base_packages(
            [("new", "hostbuf", "1.1.0"), ("old", "hostbuf", "1.0.0")]
        )
        root = self.make_workspace(manifest, packages)
        inventory = pathlib.Path(self.tempdir.name) / "owned.json"
        inventory.write_text('{"schema":1,"packages":["hostbuf"]}\n', encoding="utf-8")
        _, data = self.run_cli(root / "Cargo.toml", inventory, expect=1)
        self.assertEqual(data["duplicates"][0]["name"], "hostbuf")
        self.assertEqual(
            sorted(i["requirements"] for i in data["duplicates"][0]["instances"]),
            [["=1.0.0"], ["=1.1.0"]],
        )

    def test_invalid_inventories_exit_2(self):
        good_manifest = FIXTURES / "threadteam-clean" / "Cargo.toml"
        bad_inputs = [
            "not json\n",
            "[]\n",
            '{"schema":2,"packages":["a"]}\n',
            '{"schema":1,"packages":[]}\n',
            '{"schema":1,"packages":["a","a"]}\n',
            '{"schema":1,"packages":[""]}\n',
            '{"schema":1,"packages":["a b"]}\n',
            '{"schema":1,"packages":[1]}\n',
            '{"schema":1,"packages":["a"],"extra":true}\n',
        ]
        for index, content in enumerate(bad_inputs):
            path = pathlib.Path(self.tempdir.name) / "bad{}.json".format(index)
            path.write_text(content, encoding="utf-8")
            _, data = self.run_cli(good_manifest, path, expect=2)
            self.assertEqual(data["status"], "error")
            self.assertTrue(data["errors"])
            self.assertEqual(data["duplicates"], [])
            self.assertEqual(data["checked"], [])

    def test_missing_lock_cargo_failure_and_missing_manifest_exit_2(self):
        manifest = """\
[package]
name = "locked"
version = "0.1.0"
edition = "2021"
"""
        packages = {"src/lib.rs": ""}
        root = self.make_workspace(manifest, packages, generate_lock=False)
        inventory = pathlib.Path(self.tempdir.name) / "owned.json"
        inventory.write_text('{"schema":1,"packages":["locked"]}\n', encoding="utf-8")
        _, missing_lock = self.run_cli(root / "Cargo.toml", inventory, expect=2)
        self.assertEqual(missing_lock["status"], "error")
        self.assertIn("locked", " ".join(missing_lock["errors"]).lower())

        broken_root = self.make_workspace(
            "[package\nname = \"broken\"\n",
            {"src/lib.rs": ""},
            generate_lock=False,
            root_name="broken",
        )
        _, broken = self.run_cli(broken_root / "Cargo.toml", inventory, expect=2)
        self.assertEqual(broken["status"], "error")

        _, missing = self.run_cli(
            pathlib.Path(self.tempdir.name) / "nope" / "Cargo.toml",
            inventory,
            expect=2,
        )
        self.assertEqual(missing["status"], "error")

    def test_invalid_cli_argument_emits_json_error(self):
        env = os.environ.copy()
        env["CARGO_HOME"] = str(self.cargo_home)
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--format", "json", "--manifest-path", "x"],
            cwd=str(self.cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.assertEqual(proc.returncode, 2)
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "error")
        self.assertTrue(data["errors"])

    def test_target_validation_and_json_error_shape(self):
        inventory = pathlib.Path(self.tempdir.name) / "owned.json"
        inventory.write_text('{"schema":1,"packages":["threadteam"]}\n', encoding="utf-8")
        manifest = FIXTURES / "threadteam-clean" / "Cargo.toml"
        _, all_target = self.run_cli(manifest, inventory, target="all", expect=2)
        self.assertEqual(all_target["status"], "error")
        self.assertTrue(all_target["errors"])
        _, empty_target = self.run_cli(manifest, inventory, target="", expect=2)
        self.assertEqual(empty_target["status"], "error")


if __name__ == "__main__":
    unittest.main()
