#!/usr/bin/env python3
"""Local and CI rollout entrypoint for the offline single-version check.

See docs/design/single-version-rollout.md for full usage, waiver policy and
pin-upgrade instructions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from single_versions.checker import CheckError, parse_features  # noqa: E402
from single_versions.runner import (  # noqa: E402
    LOCK_POLICIES,
    MODES,
    render_markdown,
    render_text,
    run_check,
    runner_error_result,
)
from single_versions.waivers import parse_utc_timestamp  # noqa: E402

DEFAULT_INVENTORY = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "stack", "owned.json")
)


class CliParser(argparse.ArgumentParser):
    def error(self, message):
        raise CheckError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = CliParser(
        description=(
            "Run the offline Cargo single-version checker for a consumer "
            "workspace with provenance logging, lock handling and waiver policy."
        )
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="path to the checked-out consumer repository root (default: .)",
    )
    parser.add_argument(
        "--repo",
        default="local/workspace",
        help="repository identifier as owner/repo (used for waiver scoping and logs)",
    )
    parser.add_argument(
        "--manifest-path",
        default="Cargo.toml",
        help="workspace manifest path relative to --repo-root (default: Cargo.toml)",
    )
    parser.add_argument(
        "--inventory",
        default=DEFAULT_INVENTORY,
        help="schema-1 managed package inventory JSON (default: stack/owned.json)",
    )
    parser.add_argument(
        "--lock-policy",
        choices=LOCK_POLICIES,
        default="tracked",
        help="tracked (must exist, kept byte-identical) or ephemeral (generated in disposable copy)",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="enforcing",
        help="enforcing (exit 0/1/2) or reporting (record findings, exit 0 unless --fail-on-error)",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="in reporting mode, still exit 2 on inconclusive/resolution errors",
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="prefetch dependencies using established sources before invoking offline checker",
    )
    parser.add_argument(
        "--configurations-json",
        default=None,
        help="JSON list of isolated configurations: [{id, target, default_features, features}]",
    )
    parser.add_argument(
        "--configurations-file",
        default=None,
        help="path to JSON file containing a list of isolated configurations",
    )
    parser.add_argument(
        "--config-id",
        default="manifest-default",
        help="configuration ID for single-configuration mode (default: manifest-default)",
    )
    parser.add_argument(
        "--target",
        default="host",
        help="explicit Cargo target triple, or 'host' to detect from rustc -vV (default: host)",
    )
    parser.add_argument(
        "--features",
        default=None,
        help="comma- or space-separated features for single-configuration mode",
    )
    parser.add_argument(
        "--no-default-features",
        action="store_true",
        help="disable default features in single-configuration mode",
    )
    parser.add_argument(
        "--waivers",
        default=None,
        help="optional path to schema-1 reviewed waivers JSON",
    )
    parser.add_argument(
        "--consumer-sha",
        default=None,
        help="override consumer checked-out git SHA (default: git rev-parse HEAD)",
    )
    parser.add_argument(
        "--checker-sha",
        default=None,
        help="override checker/inventory tensor4all-meta git SHA (default: git rev-parse HEAD)",
    )
    parser.add_argument(
        "--require-pinned-checker-sha",
        action="store_true",
        help="fail with exit 2 unless checker_sha is a full 40-char commit SHA",
    )
    parser.add_argument(
        "--now",
        default=None,
        help="override current UTC timestamp (ISO-8601 UTC) for deterministic waiver checks",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="stdout output format (default: text)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="write structured JSON report to this path even on failure",
    )
    parser.add_argument(
        "--markdown-out",
        default=None,
        help="write Markdown summary report to this path even on failure",
    )
    return parser


def _write_file(path: str, content: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def _load_configurations(args: argparse.Namespace) -> list:
    if args.configurations_json and args.configurations_file:
        raise CheckError("pass at most one of --configurations-json and --configurations-file")
    if args.configurations_json:
        try:
            data = json.loads(args.configurations_json)
        except ValueError as exc:
            raise CheckError("invalid --configurations-json: {}".format(exc))
        if not isinstance(data, list):
            raise CheckError("--configurations-json must decode to a JSON list")
        return data
    if args.configurations_file:
        try:
            with open(args.configurations_file, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            raise CheckError(
                "cannot read --configurations-file {}: {}".format(
                    args.configurations_file, exc
                )
            )
        if not isinstance(data, list):
            raise CheckError("--configurations-file must contain a JSON list")
        return data
    return [
        {
            "id": args.config_id,
            "target": args.target,
            "default_features": not args.no_default_features,
            "features": parse_features(args.features),
        }
    ]


def _emit_report(report: dict, fmt: str, json_out: str | None, md_out: str | None) -> None:
    json_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if json_out:
        _write_file(json_out, json_text)
    if md_out:
        _write_file(md_out, render_markdown(report))
    if fmt == "json":
        sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
    else:
        sys.stdout.write(render_text(report))


def main(argv=None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    json_requested = "--format=json" in raw_argv or any(
        raw_argv[i] == "--format" and i + 1 < len(raw_argv) and raw_argv[i + 1] == "json"
        for i in range(len(raw_argv))
    )
    try:
        args = parser.parse_args(raw_argv)
    except CheckError as exc:
        report = runner_error_result(
            repo="unknown",
            manifest_rel="Cargo.toml",
            mode="enforcing",
            lock_policy="tracked",
            consumer_sha=None,
            checker_sha=None,
            inventory_path=None,
            message=str(exc),
        )
        _emit_report(report, "json" if json_requested else "text", None, None)
        return 2

    now_utc = None
    try:
        if args.now is not None:
            now_utc = parse_utc_timestamp(args.now, field_name="--now")
        configs = _load_configurations(args)
        report = run_check(
            repo_root=args.repo_root,
            repo=args.repo,
            manifest_rel=args.manifest_path,
            inventory_path=args.inventory,
            configurations=configs,
            lock_policy=args.lock_policy,
            mode=args.mode,
            waivers_path=args.waivers,
            consumer_sha=args.consumer_sha,
            checker_sha=args.checker_sha,
            require_pinned_checker_sha=args.require_pinned_checker_sha,
            prefetch=args.prefetch,
            now_utc=now_utc,
        )
        _emit_report(report, args.format, args.json_out, args.markdown_out)
        enforcing_exit = report["enforcing_exit_code"]
        if args.mode == "enforcing":
            return enforcing_exit
        if args.fail_on_error and enforcing_exit == 2:
            return 2
        return 0
    except CheckError as exc:
        report = runner_error_result(
            repo=args.repo,
            manifest_rel=args.manifest_path,
            mode=args.mode,
            lock_policy=args.lock_policy,
            consumer_sha=args.consumer_sha,
            checker_sha=args.checker_sha,
            inventory_path=args.inventory,
            message=str(exc),
            now_utc=now_utc,
        )
        _emit_report(report, args.format, args.json_out, args.markdown_out)
        if args.mode == "reporting" and not args.fail_on_error:
            return 0
        return 2


if __name__ == "__main__":
    sys.exit(main())
