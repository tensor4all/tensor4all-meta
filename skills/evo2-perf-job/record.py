#!/usr/bin/env python3
"""Record one evo2 `perf` job as one JSON row.

    record.py run --json-out ROW.json --label LABEL --binary BINARY [-- ARGS...]

Run this *inside* the Slurm job (the job template does). It reads the cgroup the job actually
got (`cpuset.cpus.effective`, `cpu.max`), samples `scaling_cur_freq` every `--interval` seconds
while the measured command runs, reads the governor and `cpufreq/boost` of the CPUs in the
allocation, and writes exactly one JSON row: job id, node, cpus, wall time, frequency
min/median/max, binary sha256, exit code, label. It does not aggregate across jobs, does not
judge the number, and does not need the network, a build, or anything outside the standard
library.

Exit status: the measured command's exit code (128+N when it died from signal N); 2 when the
recorder itself cannot run; 3 when it cannot write the row. The row is written whenever the
allocation could be read, even when the command could not be started (`exit_code` 127, `error`).

The sysfs roots are arguments so the self-test can use a fake tree; on a node the defaults are
the real ones. `PERFJOB_CGROUP_ROOT`, `PERFJOB_PROC_CGROUP` and `PERFJOB_CPU_ROOT` override them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

SCHEMA = "evo2-perf-job/1"
DEFAULT_CGROUP_ROOT = "/sys/fs/cgroup"
DEFAULT_PROC_CGROUP = "/proc/self/cgroup"
DEFAULT_CPU_ROOT = "/sys/devices/system/cpu"
INTERVAL_S = 2.0


def read_text(path):
    """The file's stripped text, or None when it is absent or unreadable."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read().strip()
    except OSError:
        return None


def read_int(path):
    text = read_text(path)
    return int(text) if text and text.isdigit() else None


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_cpu_list(text):
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]. Raises ValueError on malformed input."""
    cpus = []
    if not text:
        return cpus
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            first, last = int(first), int(last)
            if last < first:
                raise ValueError(f"reversed range {part!r}")
            cpus.extend(range(first, last + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def format_cpu_list(cpus):
    """[0, 1, 2, 3, 8] -> '0-3,8'."""
    if not cpus:
        return None
    ranges = []
    first = last = cpus[0]
    for cpu in cpus[1:]:
        if cpu == last + 1:
            last = cpu
            continue
        ranges.append(str(first) if first == last else f"{first}-{last}")
        first = last = cpu
    ranges.append(str(first) if first == last else f"{first}-{last}")
    return ",".join(ranges)


def cgroup_path(proc_cgroup_text):
    """The cgroup v2 path from /proc/<pid>/cgroup ('0::/path'), or None."""
    if not proc_cgroup_text:
        return None
    for line in proc_cgroup_text.splitlines():
        fields = line.split(":", 2)
        if len(fields) == 3 and fields[0] == "0" and fields[1] == "":
            return fields[2] or "/"
    return None


def read_allocation(cgroup_root, proc_cgroup):
    """What the job's own cgroup says it got. Missing files are recorded, not fatal.

    Without a cgroup v2 entry there is no job cgroup to read: the hierarchy root holds the node's
    values, not this job's, so no cgroup file is read there and the affinity is the fallback.
    """
    warnings = []
    relative = cgroup_path(read_text(proc_cgroup))
    base = None
    if relative is None:
        warnings.append(
            f"no cgroup v2 entry in {proc_cgroup}; not reading cgroup files at the hierarchy root"
        )
    else:
        base = os.path.join(cgroup_root, relative.lstrip("/"))

    cpu_max = None
    cpuset = None
    cpuset_source = None
    if base is not None:
        cpu_max = read_text(os.path.join(base, "cpu.max"))
        if cpu_max is None:
            warnings.append(f"no cpu.max under {base}")

        for name in ("cpuset.cpus.effective", "cpuset.effective_cpus", "cpuset.cpus"):
            value = read_text(os.path.join(base, name))
            if value:
                cpuset, cpuset_source = value, name
                break
        if cpuset is None:
            warnings.append(f"no cpuset file under {base}")

    cpus = []
    if cpuset:
        try:
            cpus = parse_cpu_list(cpuset)
        except ValueError as exc:
            warnings.append(f"unparsable {cpuset_source} {cpuset!r}: {exc}")
    if not cpus:
        try:
            cpus = sorted(os.sched_getaffinity(0))
            cpuset_source = "sched_getaffinity"
            cpuset = format_cpu_list(cpus)
        except (AttributeError, OSError) as exc:
            warnings.append(f"cannot read the CPU affinity: {exc}")

    return {
        "cgroup": relative,
        "cpus": cpus,
        "cpuset": cpuset,
        "cpuset_source": cpuset_source,
        "cpu_max": cpu_max,
    }, warnings


def read_governors(cpu_root, cpus):
    """The distinct scaling_governor values of these CPUs, sorted, plus unreadable CPUs."""
    governors = set()
    missing = []
    for cpu in cpus:
        value = read_text(os.path.join(cpu_root, f"cpu{cpu}", "cpufreq", "scaling_governor"))
        if value:
            governors.add(value)
        else:
            missing.append(cpu)
    return sorted(governors), missing


def read_boost(cpu_root):
    return read_int(os.path.join(cpu_root, "cpufreq", "boost"))


def read_freq(cpu_root, cpu):
    return read_int(os.path.join(cpu_root, f"cpu{cpu}", "cpufreq", "scaling_cur_freq"))


def aggregate(values):
    """min / median / max over every sample (CPU x time), or None when nothing was read."""
    if not values:
        return None
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": float(statistics.median(ordered)),
        "max": ordered[-1],
        "samples": len(ordered),
    }


class FreqSampler(threading.Thread):
    """Sample scaling_cur_freq for the allocation while the measured command runs."""

    def __init__(self, cpu_root, cpus, interval):
        super().__init__(daemon=True)
        self.cpu_root = cpu_root
        self.cpus = list(cpus)
        self.interval = interval
        self.stop_event = threading.Event()
        self.values = []
        self.missing = set()

    def sample(self):
        for cpu in self.cpus:
            if cpu in self.missing:
                continue
            value = read_freq(self.cpu_root, cpu)
            if value is None:
                value = read_freq(self.cpu_root, cpu)  # one retry, for a transient read
            if value is None:
                self.missing.add(cpu)
            else:
                self.values.append(value)

    def run(self):
        while True:
            self.sample()
            if self.stop_event.wait(self.interval):
                break

    def stop(self):
        self.stop_event.set()
        self.join()
        self.sample()  # one last reading so even a very short command has a value


def file_sha256(path):
    """(sha256, size) of the binary, or (None, None) when it cannot be read."""
    digest = hashlib.sha256()
    size = 0
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
                size += len(chunk)
    except OSError:
        return None, None
    return digest.hexdigest(), size


def write_row(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(row, handle, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def run(options, command):
    if options.interval <= 0:
        print("perf-job: --interval must be positive", file=sys.stderr)
        return 2

    warnings = []
    allocation, allocation_warnings = read_allocation(options.cgroup_root, options.proc_cgroup)
    warnings.extend(allocation_warnings)
    cpus = allocation["cpus"]

    governor, governor_missing = read_governors(options.cpu_root, cpus)
    if governor_missing:
        warnings.append("no scaling_governor for CPUs: " + format_cpu_list(governor_missing))
    boost = read_boost(options.cpu_root)
    if boost is None:
        warnings.append(f"no cpufreq/boost under {options.cpu_root}")

    binary_sha = binary_bytes = None
    if options.binary:
        binary_sha, binary_bytes = file_sha256(options.binary)
        if binary_sha is None:
            warnings.append(f"cannot read the binary {options.binary}")

    sampler = FreqSampler(options.cpu_root, cpus, options.interval)
    sampler.sample()  # a baseline before the command can change anything
    sampler.start()

    exit_code = None
    signal_number = None
    error = None
    started = utc_now()
    began = time.monotonic()
    try:
        exit_code = subprocess.run(command).returncode
    except FileNotFoundError as exc:
        exit_code, error = 127, f"cannot execute: {exc}"
    except OSError as exc:
        exit_code, error = 126, f"cannot execute: {exc}"
    wall_s = time.monotonic() - began
    ended = utc_now()

    sampler.stop()
    if sampler.missing:
        warnings.append(
            "no scaling_cur_freq for CPUs: " + format_cpu_list(sorted(sampler.missing))
        )

    if exit_code is not None and exit_code < 0:
        signal_number = -exit_code
        reported_exit = 128 + signal_number
    else:
        reported_exit = exit_code

    freq = aggregate(sampler.values)
    if freq is None:
        warnings.append("no scaling_cur_freq samples")
        freq = {"min": None, "median": None, "max": None, "samples": 0}
    freq.update(
        {
            "interval_s": options.interval,
            "cpus_sampled": format_cpu_list(sorted(set(cpus) - sampler.missing)),
        }
    )

    row = {
        "schema": SCHEMA,
        "label": options.label,
        "job_id": options.job_id or os.environ.get("SLURM_JOB_ID") or "local",
        "node": options.node or os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
        "partition": options.partition or os.environ.get("SLURM_JOB_PARTITION"),
        "cgroup": allocation["cgroup"],
        "cpus": allocation["cpuset"],
        "cpus_count": len(cpus),
        "cpuset_source": allocation["cpuset_source"],
        "cpus_requested": os.environ.get("SLURM_CPUS_PER_TASK"),
        "cpu_max": allocation["cpu_max"],
        "governor": governor,
        "cpufreq_boost": boost,
        "freq_khz": freq,
        "wall_s": round(wall_s, 3),
        "started": started,
        "ended": ended,
        "binary_sha256": binary_sha,
        "binary_bytes": binary_bytes,
        "exit_code": reported_exit,
        "signal": signal_number,
        "error": error,
        "warnings": warnings,
    }

    try:
        write_row(options.json_out, row)
    except OSError as exc:
        print(f"perf-job: cannot write {options.json_out}: {exc}", file=sys.stderr)
        return 3

    print(
        f"perf-job: job {row['job_id']} on {row['node']} cpus {row['cpus']} "
        f"exit {row['exit_code']} wall {row['wall_s']} s -> {options.json_out}",
        file=sys.stderr,
    )
    return 0 if reported_exit is None else reported_exit


def split_command(argv):
    """('--json-out x -- /bin/sh -c ...') -> (options, ['/bin/sh', '-c', ...])."""
    if "--" in argv:
        index = argv.index("--")
        return argv[:index], argv[index + 1:]
    return argv, []


def main(argv):
    parser = argparse.ArgumentParser(
        prog="record.py",
        description="Record one evo2 perf job as one JSON row (stdlib only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="read the allocation, run the command, write the row")
    run_parser.add_argument("--json-out", required=True, help="where the one row is written")
    run_parser.add_argument("--label", default="", help="free-text label passed by the caller")
    run_parser.add_argument("--binary", help="the measured binary; its sha256 goes into the row")
    run_parser.add_argument("--job-id", help="default: $SLURM_JOB_ID, else 'local'")
    run_parser.add_argument("--node", help="default: $SLURMD_NODENAME, else the hostname")
    run_parser.add_argument("--partition", help="default: $SLURM_JOB_PARTITION")
    run_parser.add_argument("--interval", type=float, default=INTERVAL_S,
                            help=f"seconds between frequency samples (default {INTERVAL_S})")
    run_parser.add_argument("--cgroup-root", default=os.environ.get("PERFJOB_CGROUP_ROOT", DEFAULT_CGROUP_ROOT))
    run_parser.add_argument("--proc-cgroup", default=os.environ.get("PERFJOB_PROC_CGROUP", DEFAULT_PROC_CGROUP))
    run_parser.add_argument("--cpu-root", default=os.environ.get("PERFJOB_CPU_ROOT", DEFAULT_CPU_ROOT))
    options, command = split_command(argv)
    parsed = parser.parse_args(options)

    if parsed.command != "run":
        parser.error(f"unknown subcommand {parsed.command!r}")
    if not command:
        parser.error("no command: put it after `--`, e.g. `record.py run --json-out r.json -- /abs/bin arg`")
    return run(parsed, command)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
