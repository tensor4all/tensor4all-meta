#!/usr/bin/env python3
"""Render the evo2 `perf` job template.

    perf-job.py --dry-run  [OPTIONS] [-- ARGS...]   print the sbatch script, write nothing
    perf-job.py render --out FILE [OPTIONS] [-- ARGS...]   render it to FILE (mode 0755)

No cluster is needed and nothing is submitted. The template is `perf-job.sbatch.tmpl` beside this
file; the defaults below are the assumptions listed in `SKILL.md` under `## Assumptions` (partition
`perf`, one node, `--time=00:30:00`, `--cpus-per-task=8`). Passing an option changes that value in
the rendered script and in its rendered assumption line; it does not change the list in SKILL.md.

The job script itself runs a prebuilt binary through `record.py`: no build, no network, no package
install. The binary, the recorder and the result directory must be absolute paths the compute node
can read/write.

Exit status: 0 ok, 2 refused (usage, an invalid value, an unresolved placeholder).
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "perf-job.sbatch.tmpl")

DEFAULTS = {
    "partition": "perf",
    "time": "00:30:00",
    "cpus_per_task": 8,
}

PLACEHOLDER = re.compile(r"@@([A-Z0-9_]+)@@")
TIME = re.compile(r"[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]")
PARTITION = re.compile(r"[A-Za-z0-9._-]{1,64}")
JOB_NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")
LABEL = re.compile(r"[A-Za-z0-9._-]{1,64}")
RESULT_DIR = re.compile(r"/[A-Za-z0-9._/+@:=-]+")


class Refused(Exception):
    pass


def check(name, value, pattern):
    if not pattern.fullmatch(value):
        raise Refused(f"{name}={value!r} does not match {pattern.pattern}")
    return value


def job_name_from(label):
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-")
    return ("perf-" + name)[:64] if name else "perf-job"


def render_values(args, command):
    values = {
        "JOB_NAME": check("--job-name", args.job_name or job_name_from(args.label), JOB_NAME),
        "PARTITION": check("--partition", args.partition, PARTITION),
        "TIME": check("--time", args.time, TIME),
        "CPUS_PER_TASK": str(args.cpus_per_task),
        # Shell values: quoted here, not in the template.
        "BINARY": shlex.quote(args.binary),
        "ARGS": " ".join(shlex.quote(arg) for arg in command),
        "RECORD_PY": shlex.quote(args.record),
        "RESULT_DIR": check("--result-dir", args.result_dir, RESULT_DIR),
        "RESULT_DIR_Q": shlex.quote(args.result_dir),
        "LABEL": shlex.quote(check("--label", args.label, LABEL)),
        "PYTHON": shlex.quote(args.python),
        "ASSUMPTIONS": (
            f"#   partition={args.partition} nodes=1 cpus-per-task={args.cpus_per_task} "
            f"time={args.time} nodelist=<none> reservation=<none> mem=<none>"
        ),
    }
    return values


def render(args, command):
    if not os.path.isfile(TEMPLATE):
        raise Refused(f"template missing: {TEMPLATE}")
    with open(TEMPLATE, "r", encoding="utf-8") as handle:
        text = handle.read()
    values = render_values(args, command)
    try:
        script = PLACEHOLDER.sub(lambda match: values[match.group(1)], text)
    except KeyError as exc:
        raise Refused(f"template placeholder {exc.args[0]!r} has no value") from exc
    leftover = sorted(set(PLACEHOLDER.findall(script)))
    if leftover:
        raise Refused("unresolved placeholders: " + ", ".join("@@%s@@" % name for name in leftover))
    return script


def build_parser():
    parser = argparse.ArgumentParser(
        prog="perf-job.py",
        description="Render the evo2 perf sbatch job (no cluster, no submission).",
        epilog="Anything after `--` is the measured binary's argument vector, verbatim.",
    )
    parser.add_argument("mode", nargs="?", choices=["render"],
                        help="the literal `render` before --out (the form SKILL.md uses)")
    parser.add_argument("--dry-run", action="store_true", help="print the script to stdout")
    parser.add_argument("--out", help="write the script here instead (mode 0755)")
    parser.add_argument("--binary", required=True, help="absolute path of the prebuilt binary on the evo2 side")
    parser.add_argument("--label", required=True,
                        help="label, a filename token: letters, digits, '.', '_', '-' (1-64)")
    parser.add_argument("--result-dir", required=True,
                        help="absolute directory on the evo2 side for the row and the job log")
    parser.add_argument("--record", default=os.path.join(HERE, "record.py"),
                        help="absolute path of record.py on the evo2 side (default: beside this file)")
    parser.add_argument("--python", default="python3", help="interpreter for record.py (default: python3)")
    parser.add_argument("--partition", default=DEFAULTS["partition"], help="assumed: perf")
    parser.add_argument("--time", default=DEFAULTS["time"], help="HH:MM:SS, assumed: 00:30:00")
    parser.add_argument("--cpus-per-task", type=int, default=DEFAULTS["cpus_per_task"],
                        help="assumed: 8")
    parser.add_argument("--job-name", help="default: derived from --label")
    return parser


def split_command(argv):
    if "--" in argv:
        index = argv.index("--")
        return argv[:index], argv[index + 1:]
    return argv, []


def main(argv):
    options, command = split_command(argv)
    parser = build_parser()
    args = parser.parse_args(options)

    try:
        if args.mode == "render":
            if args.dry_run:
                raise Refused("`render` writes a file; give --out FILE and not --dry-run")
            if not args.out:
                raise Refused("`render` needs --out FILE")
        elif bool(args.dry_run) == bool(args.out):
            raise Refused("give exactly one of --dry-run and --out FILE")
        if args.cpus_per_task < 1:
            raise Refused("--cpus-per-task must be positive")
        if not os.path.isabs(args.binary):
            raise Refused(f"--binary must be absolute: {args.binary!r}")
        if not os.path.isabs(args.record):
            raise Refused(f"--record must be absolute: {args.record!r}")
        if args.label in (".", ".."):
            raise Refused(f"--label must not be {args.label!r}: it names a file")
        script = render(args, command)
    except Refused as exc:
        print(f"perf-job: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        sys.stdout.write(script)
        return 0

    try:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(script)
        os.chmod(args.out, 0o755)
    except OSError as exc:
        print(f"perf-job: cannot write {args.out}: {exc}", file=sys.stderr)
        return 2
    print(f"perf-job: wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
