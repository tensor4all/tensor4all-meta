#!/usr/bin/env python3
"""Offline Cargo single-version checker (schema 1). See docs/design/single-version-check.md."""

from __future__ import annotations

import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from single_versions.checker import (  # noqa: E402
    CheckError,
    error_result,
    evaluate,
    load_inventory,
    parse_features,
    render_text,
    validate_target,
)


class CliParser(argparse.ArgumentParser):
    def error(self, message):
        raise CheckError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = CliParser(
        description="Report managed Cargo crates that resolve to multiple package IDs."
    )
    parser.add_argument("--manifest-path", required=True, help="consumer workspace Cargo.toml")
    parser.add_argument("--inventory", required=True, help="schema 1 managed package inventory")
    parser.add_argument("--target", required=True, help="one explicit target triple")
    parser.add_argument(
        "--format", choices=("text", "json"), default="text", help="output format (default: text)"
    )
    parser.add_argument(
        "--features", default=None, help="comma- or space-separated feature list"
    )
    parser.add_argument(
        "--no-default-features",
        action="store_true",
        help="do not enable default features",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    json_requested = "--format=json" in raw_argv or any(
        raw_argv[index] == "--format"
        and index + 1 < len(raw_argv)
        and raw_argv[index + 1] == "json"
        for index in range(len(raw_argv))
    )
    try:
        args = parser.parse_args(raw_argv)
    except CheckError as exc:
        result = error_result(None, [], True, str(exc))
        if json_requested:
            sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        else:
            sys.stderr.write("error: {}\n".format(exc))
        return 2
    features = []
    target = args.target
    default_features = not args.no_default_features
    try:
        features = parse_features(args.features)
        validate_target(args.target)
        manifest_path = os.path.abspath(args.manifest_path)
        if not os.path.isfile(manifest_path):
            raise CheckError("manifest path not found: {}".format(manifest_path))
        packages = load_inventory(args.inventory)
        result = evaluate(
            manifest_path=manifest_path,
            inventory_packages=packages,
            target=target,
            features=features,
            default_features=default_features,
        )
        if args.format == "json":
            sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        else:
            sys.stdout.write(render_text(result))
        return 1 if result["duplicates"] else 0
    except CheckError as exc:
        result = error_result(target, features, default_features, str(exc))
        if args.format == "json":
            sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        else:
            sys.stdout.write(render_text(result))
            sys.stderr.write("error: {}\n".format(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
