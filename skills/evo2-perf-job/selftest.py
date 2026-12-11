#!/usr/bin/env python3
"""Self-test for skills/evo2-perf-job: no cluster, no network, no /sys, stdlib only.

    python3 skills/evo2-perf-job/selftest.py

It builds a fake cgroup/frequency tree in a temporary directory, runs `record.py` against it as a
real subprocess, and checks the renderer, the template and the skill. It passes on any Linux host:
every sysfs path the recorder reads is redirected into the temporary tree, and the cgroup-v1/cpufreq
absent paths are exercised too.

Exit status: 0 when every check passes, 1 when one fails.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parent
RECORD = HERE / "record.py"
PERF_JOB = HERE / "perf-job.py"
TEMPLATE = HERE / "perf-job.sbatch.tmpl"
SKILL = HERE / "SKILL.md"

CHECKS = []


def check(name):
    def register(function):
        CHECKS.append((name, function))
        return function

    return register


def load_record():
    spec = importlib.util.spec_from_file_location("evo2_perf_record", RECORD)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {RECORD}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


record = load_record()


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")


def make_cgroup(root, relative):
    write(root / relative / "cpuset.cpus.effective", "0-3")
    write(root / relative / "cpu.max", "400000 100000")


def make_cpus(root, cpus, freq, governor="performance", boost=0):
    for cpu in cpus:
        write(root / f"cpu{cpu}" / "cpufreq" / "scaling_cur_freq", str(freq))
        write(root / f"cpu{cpu}" / "cpufreq" / "scaling_governor", governor)
    write(root / "cpufreq" / "boost", str(boost))


def run_record(args, env):
    merged = dict(os.environ)
    merged.update(env)
    return subprocess.run(
        [sys.executable, str(RECORD), "run", *args],
        capture_output=True,
        text=True,
        env=merged,
    )


def base_record_args(tmp, out, command, interval="0.2", binary=None):
    return [
        "--json-out", str(out),
        "--label", "selftest label",
        "--binary", binary or "/bin/sh",
        "--interval", interval,
        "--cgroup-root", str(tmp / "cgroup"),
        "--proc-cgroup", str(tmp / "proc" / "self" / "cgroup"),
        "--cpu-root", str(tmp / "cpu"),
        "--",
        *command,
    ]


SLURM = {
    "SLURM_JOB_ID": "4242",
    "SLURMD_NODENAME": "fake-node",
    "SLURM_JOB_PARTITION": "perf",
    "SLURM_CPUS_PER_TASK": "4",
}


# ---------------------------------------------------------------------------------------------
# record.py: pure functions
# ---------------------------------------------------------------------------------------------
@check("record: parse_cpu_list handles ranges, singles and a set")
def _():
    assert record.parse_cpu_list("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]
    assert record.parse_cpu_list("0-3,2,3") == [0, 1, 2, 3]
    assert record.parse_cpu_list("") == []
    assert record.parse_cpu_list("4") == [4]
    try:
        record.parse_cpu_list("3-1")
    except ValueError:
        pass
    else:
        raise AssertionError("a reversed range was accepted")


@check("record: format_cpu_list compresses ranges")
def _():
    assert record.format_cpu_list([0, 1, 2, 3, 8, 10, 11]) == "0-3,8,10-11"
    assert record.format_cpu_list([5]) == "5"
    assert record.format_cpu_list([]) is None


@check("record: cgroup_path reads only the cgroup v2 entry")
def _():
    assert record.cgroup_path("0::/a/b\n") == "/a/b"
    assert record.cgroup_path("4:cpu,cpuacct:/x\n") is None
    assert record.cgroup_path("") is None


@check("record: aggregate reports min/median/max over all samples, not per CPU")
def _():
    assert record.aggregate([]) is None
    odd = record.aggregate([3000, 1000, 5000])
    assert (odd["min"], odd["median"], odd["max"], odd["samples"]) == (1000, 3000.0, 5000, 3)
    even = record.aggregate([1000, 2000, 3000, 4000])
    assert even["median"] == 2500.0
    assert record.aggregate([7, 7])["median"] == 7.0


# ---------------------------------------------------------------------------------------------
# record.py: end to end against a fake tree
# ---------------------------------------------------------------------------------------------
@check("record: one row with cgroup, governor, boost, frequency and exit code (cgroup v2)")
def _():
    with tempfile.TemporaryDirectory() as name:
        tmp = pathlib.Path(name)
        relative = "system.slice/slurmstepd.scope/job_4242/step_batch"
        make_cgroup(tmp / "cgroup", relative)
        write(tmp / "cgroup" / "cpuset.cpus.effective", "0-31")  # node root: must be ignored
        write(tmp / "proc" / "self" / "cgroup", f"0::/{relative}")
        make_cpus(tmp / "cpu", range(6), 2400000)
        for cpu in (4, 5):  # outside the allocation
            write(tmp / "cpu" / f"cpu{cpu}" / "cpufreq" / "scaling_cur_freq", "999000")

        out = tmp / "row.json"
        result = run_record(base_record_args(tmp, out, ["/bin/sh", "-c", "sleep 0.5; exit 7"]), SLURM)
        assert result.returncode == 7, f"exit {result.returncode}: {result.stderr}"
        row = json.loads(out.read_text())

        assert row["schema"] == "evo2-perf-job/1"
        assert row["job_id"] == "4242" and row["node"] == "fake-node" and row["partition"] == "perf"
        assert row["cgroup"] == "/" + relative
        assert row["cpus"] == "0-3" and row["cpus_count"] == 4
        assert row["cpuset_source"] == "cpuset.cpus.effective"
        assert row["cpus_requested"] == "4"
        assert row["cpu_max"] == "400000 100000"
        assert row["governor"] == ["performance"] and row["cpufreq_boost"] == 0
        assert row["exit_code"] == 7 and row["signal"] is None and row["error"] is None
        assert row["wall_s"] >= 0.4
        assert row["freq_khz"]["min"] == 2400000 and row["freq_khz"]["max"] == 2400000
        assert row["freq_khz"]["median"] == 2400000.0
        assert row["freq_khz"]["samples"] >= 2
        assert row["freq_khz"]["interval_s"] == 0.2
        assert row["freq_khz"]["cpus_sampled"] == "0-3"
        expected = hashlib.sha256(pathlib.Path("/bin/sh").read_bytes()).hexdigest()
        assert row["binary_sha256"] == expected and row["binary_bytes"] > 0
        assert row["started"].endswith("Z") and row["ended"].endswith("Z")
        assert row["warnings"] == [], row["warnings"]


@check("record: min and max follow a frequency change during the run")
def _():
    with tempfile.TemporaryDirectory() as name:
        tmp = pathlib.Path(name)
        relative = "job_4242"
        make_cgroup(tmp / "cgroup", relative)
        write(tmp / "proc" / "self" / "cgroup", f"0::/{relative}")
        make_cpus(tmp / "cpu", range(4), 2400000)
        cpu_root = str(tmp / "cpu")
        script = (
            'for c in 0 1 2 3; do echo 3000000 > "$1/cpu$c/cpufreq/scaling_cur_freq"; done; '
            "sleep 0.8; exit 7"
        )
        out = tmp / "row.json"
        args = base_record_args(tmp, out, ["/bin/sh", "-c", script, "sh", cpu_root])
        result = run_record(args, SLURM)
        assert result.returncode == 7, result.stderr
        freq = json.loads(out.read_text())["freq_khz"]
        assert freq["min"] == 2400000, freq
        assert freq["max"] == 3000000, freq
        assert freq["min"] < freq["median"] <= freq["max"], freq


@check("record: cpuset.cpus is the fallback when cpuset.cpus.effective is absent")
def _():
    with tempfile.TemporaryDirectory() as name:
        tmp = pathlib.Path(name)
        relative = "job_4242"
        write(tmp / "cgroup" / relative / "cpuset.cpus", "0-1")
        write(tmp / "cgroup" / relative / "cpu.max", "max 100000")
        write(tmp / "proc" / "self" / "cgroup", f"0::/{relative}")
        make_cpus(tmp / "cpu", range(2), 2000000)
        out = tmp / "row.json"
        result = run_record(base_record_args(tmp, out, ["/bin/sh", "-c", "exit 0"]), SLURM)
        assert result.returncode == 0, result.stderr
        row = json.loads(out.read_text())
        assert row["cpuset_source"] == "cpuset.cpus"
        assert row["cpus"] == "0-1" and row["cpus_count"] == 2
        assert row["cpu_max"] == "max 100000"


@check("record: absent cpufreq is recorded as null plus a warning, not a crash")
def _():
    with tempfile.TemporaryDirectory() as name:
        tmp = pathlib.Path(name)
        relative = "job_4242"
        make_cgroup(tmp / "cgroup", relative)
        write(tmp / "proc" / "self" / "cgroup", f"0::/{relative}")
        (tmp / "cpu").mkdir()
        out = tmp / "row.json"
        result = run_record(base_record_args(tmp, out, ["/bin/sh", "-c", "exit 0"]), SLURM)
        assert result.returncode == 0, result.stderr
        row = json.loads(out.read_text())
        assert row["freq_khz"]["min"] is None
        assert row["freq_khz"]["median"] is None
        assert row["freq_khz"]["max"] is None
        assert row["freq_khz"]["samples"] == 0
        assert row["governor"] == [] and row["cpufreq_boost"] is None
        joined = " ".join(row["warnings"])
        assert "no scaling_cur_freq samples" in joined, joined
        assert "no scaling_cur_freq for CPUs: 0-3" in joined, joined
        assert "cpufreq/boost" in joined, joined


@check("record: a cgroup v1 proc file is not read as an allocation")
def _():
    with tempfile.TemporaryDirectory() as name:
        tmp = pathlib.Path(name)
        # The hierarchy root carries the node's values; a v1 proc line must not pick them up.
        write(tmp / "cgroup" / "cpuset.cpus.effective", "0-31")
        write(tmp / "cgroup" / "cpu.max", "max 100000")
        write(tmp / "proc" / "self" / "cgroup", "4:cpu,cpuacct:/x")
        make_cpus(tmp / "cpu", range(2), 2000000)
        out = tmp / "row.json"
        result = run_record(base_record_args(tmp, out, ["true"]), SLURM)
        assert result.returncode == 0, result.stderr
        row = json.loads(out.read_text())
        assert row["cgroup"] is None
        assert row["cpu_max"] is None
        assert row["cpuset_source"] == "sched_getaffinity"
        assert row["cpus"] != "0-31", row["cpus"]
        assert row["cpus_count"] == len(os.sched_getaffinity(0))
        joined = " ".join(row["warnings"])
        assert "no cgroup v2 entry" in joined, joined


@check("record: a binary that cannot be started still gets a row (exit 127)")
def _():
    with tempfile.TemporaryDirectory() as name:
        tmp = pathlib.Path(name)
        relative = "job_4242"
        make_cgroup(tmp / "cgroup", relative)
        write(tmp / "proc" / "self" / "cgroup", f"0::/{relative}")
        make_cpus(tmp / "cpu", range(2), 2000000)
        missing = str(tmp / "absent-binary")
        out = tmp / "row.json"
        args = base_record_args(tmp, out, [missing], binary=missing)
        result = run_record(args, SLURM)
        assert result.returncode == 127, result.stderr
        row = json.loads(out.read_text())
        assert row["exit_code"] == 127
        assert row["binary_sha256"] is None and row["binary_bytes"] is None
        assert "cannot execute" in (row["error"] or "")
        assert any("cannot read the binary" in warning for warning in row["warnings"])


# ---------------------------------------------------------------------------------------------
# renderer and template
# ---------------------------------------------------------------------------------------------
DRY = [
    sys.executable, str(PERF_JOB), "--dry-run",
    "--binary", "/opt/perf/bin/measured",
    "--record", str(RECORD),
    "--result-dir", "/scratch/results/perf",
    "--label", "colmat-s-gemm-1T",
    "--", "-n", "1",
]


@check("renderer: --dry-run prints a complete, bash-valid script with no cluster")
def _():
    result = subprocess.run(DRY, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    script = result.stdout
    for needle in (
        "#!/usr/bin/env bash",
        "#SBATCH --job-name=perf-colmat-s-gemm-1T",
        "#SBATCH --partition=perf",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --time=00:30:00",
        "#SBATCH --output=/scratch/results/perf/slurm-%j.out",
        "partition=perf nodes=1 cpus-per-task=8 time=00:30:00",
        "BIN=/opt/perf/bin/measured",
        "ARGS=(-n 1)",
        "RESULT_DIR=/scratch/results/perf",
        "exec \"$PYTHON\" \"$RECORD\" run",
    ):
        assert needle in script, f"missing {needle!r}"
    assert "@@" not in script, "unresolved placeholder"
    parsed = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert parsed.returncode == 0, parsed.stderr


@check("renderer: render --out writes an executable copy of the dry-run")
def _():
    with tempfile.TemporaryDirectory() as name:
        out = pathlib.Path(name) / "job.sbatch"
        argv = [sys.executable, str(PERF_JOB), "--out", str(out), *DRY[3:]]
        result = subprocess.run(argv, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert out.exists() and out.stat().st_mode & 0o100
        assert out.read_text().startswith("#!/usr/bin/env bash")
        assert "--partition=perf" in out.read_text()


@check("renderer: the literal `render` command printed by SKILL.md works")
def _():
    text = SKILL.read_text()
    blocks = re.findall(r"```sh\n(.*?)```", text, flags=re.S)
    block = next(b for b in blocks if " render --out " in b)
    lines = block.splitlines()
    start = next(i for i, line in enumerate(lines) if " render --out " in line)
    parts = []
    for line in lines[start:]:
        parts.append(line.rstrip().rstrip("\\").strip())
        if not line.rstrip().endswith("\\"):
            break
    command = " ".join(parts)
    with tempfile.TemporaryDirectory() as name:
        tmp = pathlib.Path(name)
        values = (
            ("$EVO2_RECORD", str(RECORD)),
            ("$EVO2_RESULTS", str(tmp / "results")),
            ("$EVO2_BIN", str(tmp / "bin" / "measured")),
            ("$SKILL", str(HERE)),
            ("$LABEL", "selftest-render"),
            ('"${BINARGS[@]}"', "-n 1"),
        )
        for key, value in values:
            command = command.replace(key, value)
        assert "$" not in command, command
        (tmp / "bin").mkdir()
        (tmp / "bin" / "measured").write_text("", encoding="utf-8")
        (tmp / "results").mkdir()
        result = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
        assert result.returncode == 0, (command, result.stderr)
        assert "perf-job: wrote" in result.stderr, result.stderr
        out = tmp / "results" / "selftest-render.sbatch"
        assert out.exists() and out.stat().st_mode & 0o100, command
        assert "--partition=perf" in out.read_text()
        parsed = subprocess.run(["bash", "-n", str(out)], capture_output=True, text=True)
        assert parsed.returncode == 0, parsed.stderr


@check("template + recorder: the rendered script runs end to end on a fake tree")
def _():
    with tempfile.TemporaryDirectory() as name:
        tmp = pathlib.Path(name)
        relative = "job_99"
        make_cgroup(tmp / "cgroup", relative)
        write(tmp / "proc" / "self" / "cgroup", f"0::/{relative}")
        make_cpus(tmp / "cpu", range(4), 2100000)
        results = tmp / "results"
        script_path = tmp / "job.sbatch"
        argv = [
            sys.executable, str(PERF_JOB), "--out", str(script_path),
            "--binary", "/bin/sh", "--record", str(RECORD),
            "--result-dir", str(results), "--label", "e2e", "--", "-c", "exit 3",
        ]
        rendered = subprocess.run(argv, capture_output=True, text=True)
        assert rendered.returncode == 0, rendered.stderr
        env = dict(os.environ)
        env.update(SLURM)
        env.update({
            "SLURM_JOB_ID": "99",
            "SLURMD_NODENAME": "fake-node",
            "PERFJOB_CGROUP_ROOT": str(tmp / "cgroup"),
            "PERFJOB_PROC_CGROUP": str(tmp / "proc" / "self" / "cgroup"),
            "PERFJOB_CPU_ROOT": str(tmp / "cpu"),
        })
        ran = subprocess.run(["bash", str(script_path)], capture_output=True, text=True, env=env)
        assert ran.returncode == 3, (ran.returncode, ran.stdout, ran.stderr)
        row = json.loads((results / "99.json").read_text())
        assert row["job_id"] == "99" and row["label"] == "e2e"
        assert row["exit_code"] == 3 and row["cpus"] == "0-3"
        assert row["freq_khz"]["min"] == 2100000


@check("renderer: refuses a relative path, a bad time and no output mode")
def _():
    common = ["--binary", "/opt/perf/bin/x", "--label", "t", "--result-dir", "/scratch/r"]
    relative = subprocess.run([sys.executable, str(PERF_JOB), "--dry-run", "--binary", "rel/x",
                               "--label", "t", "--result-dir", "/scratch/r"],
                              capture_output=True, text=True)
    assert relative.returncode == 2 and "absolute" in relative.stderr
    bad_time = subprocess.run([sys.executable, str(PERF_JOB), "--dry-run", *common,
                               "--time", "30"], capture_output=True, text=True)
    assert bad_time.returncode == 2 and "--time" in bad_time.stderr
    no_mode = subprocess.run([sys.executable, str(PERF_JOB), *common], capture_output=True, text=True)
    assert no_mode.returncode == 2 and "exactly one" in no_mode.stderr
    bad_minute = subprocess.run([sys.executable, str(PERF_JOB), "--dry-run", *common,
                                 "--time", "00:99:99"], capture_output=True, text=True)
    assert bad_minute.returncode == 2 and "--time" in bad_minute.stderr
    bad_label = subprocess.run([sys.executable, str(PERF_JOB), "--dry-run", *common,
                                "--label", "../x"], capture_output=True, text=True)
    assert bad_label.returncode == 2 and "--label" in bad_label.stderr


@check("template: placeholders only, no build and no network command")
def _():
    text = TEMPLATE.read_text()
    assert text.lstrip().startswith("#!/usr/bin/env bash")
    for placeholder in ("@@JOB_NAME@@", "@@PARTITION@@", "@@CPUS_PER_TASK@@", "@@TIME@@",
                        "@@BINARY@@", "@@ARGS@@", "@@RECORD_PY@@", "@@RESULT_DIR@@",
                        "@@RESULT_DIR_Q@@", "@@LABEL@@", "@@PYTHON@@", "@@ASSUMPTIONS@@"):
        assert placeholder in text, f"missing {placeholder}"
    for forbidden in ("cargo", "curl", "wget", "git clone", "pip install", "apt-get", "conda"):
        assert forbidden not in text.lower(), f"template contains {forbidden!r}"
    assert "#SBATCH --time=@@TIME@@" in text and "#SBATCH --nodes=1" in text


@check("skill: exactly one Assumptions block, naming the facts the cluster must give")
def _():
    text = SKILL.read_text()
    assert text.startswith("---\nname: evo2-perf-job\n")
    assert re.findall(r"^## Assumptions$", text, flags=re.M) == ["## Assumptions"]
    for needle in ("`perf`", "--time=00:30:00", "--cpus-per-task=8", "cpuset.cpus.effective",
                   "cpu.max", "scaling_governor", "cpufreq/boost", "scaling_cur_freq",
                   "python3", "nodelist", "reservation"):
        assert needle in text, f"skill's Assumptions does not mention {needle}"
    assert "not a publication run" in text or "not a publication" in text


def main():
    failures = 0
    for name, function in CHECKS:
        try:
            function()
        except Exception as exc:  # noqa: BLE001 - a self-test reports, it does not classify
            failures += 1
            print(f"FAIL - {name}: {exc}")
        else:
            print(f"ok - {name}")
    total = len(CHECKS)
    print(f"\n{total - failures}/{total} checks passed" + ("" if not failures else " (FAILED)"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
