---
name: evo2-perf-job
description: Submit one short performance job to evo2's Slurm `perf` partition and report its single result row. The binary is built on the worker, copied to an evo2-visible path, run once by an sbatch template that records its cgroup allocation, governor, boost and CPU frequency, and the executor waits with scontrol/sacct, reads the one JSON row and pastes it verbatim. A `perf` row is not a publication run and not a bench cell; the skill claims no number of its own.
---

# One short performance job on evo2's `perf` partition

You are the **executor**. A lead hands you a prebuilt binary, its argument vector, a label and the
revision it was built from. You copy the binary to the path evo2 can read, submit **one** short
Slurm job, wait for it, read the **one** result row, and report it verbatim. You do not build,
choose arguments, interpret the number, compare it, rerun it for a nicer value, or publish.

Where a step says **STOP**, run nothing further except the report in step 7, and say the one-line
reason. The files are `perf-job.sbatch.tmpl` (the job), `perf-job.py` (the renderer), `record.py`
(the recorder, called inside the job) and `selftest.py` (checks all of them without a cluster).

## Ground rules

1. **Build on the worker, measure on evo2.** The job runs a binary it is given; it never runs
   `cargo build`, never needs a toolchain, and never installs anything.
2. **No network in the job.** The binary must not fetch anything either; if it does, it is not a
   `perf` job.
3. **Read governor and boost, never change them.** The operator sets them; the recorder only
   reports what the CPUs were doing.
4. **One job per instruction, one row per job.** Do not run a second job to "check" or to get a
   smaller spread unless the lead asks for it.
5. **No number in your report that is not in the row.** No speedup, no average, no "about". The
   lead compares rows; you paste one.
6. **Edit the template and this file, not a rendered copy.** A hand-edited rendered script hides
   which value was assumed. A corrected cluster fact is a change to the template (and this page's
   `## Assumptions`), not a local edit.
7. **Write nothing about the run into a repository.** The binary, the script, the log and the row
   live in the result directory on the evo2-visible path; the row is an artefact, not a commit.
   Do not put a node name, an account, a home path or a credential into a file under `tensor4all/*`.
8. **Wait in the foreground.** Do not tail the job log, do not poll the result file; the bounded
   `squeue` loop in step 5 is the only waiting.
9. If the `perf` partition is not there, or the worker cannot reach evo2's Slurm controller:
   **STOP**. Do not submit elsewhere, do not run anything on evo2 by hand, do not measure on the
   worker: a number from another machine is not used for a performance decision.
10. Script exit codes: `perf-job.py` 0 ok, 2 refused (usage or an invalid value); `record.py`
    exits with the measured program's exit code (128+N after signal N), 2 when it cannot run,
    3 when it cannot write the row.

## Assumptions

The cluster is not installed yet. Every unknown fact is here, in this one list; the template
renders the values it substitutes into a comment, so a rendered script says which assumptions it
carries. When the first real job runs, **only the node facts** should need filling in: the
partition name and its limits, the node names, the reservation and the `--cpus-per-task` that a
whole core (or L3 domain) requires. Nothing else should move.

- **Partition.** A Slurm partition named `perf` exists on evo2 and accepts one-node, CPU-only,
  short jobs. Whether it is exclusive, shared, or has a `MaxTime` below 30 minutes is unknown.
- **Time.** `--time=00:30:00` is the rendered budget, not the partition's limit. If `sinfo` shows
  a lower `MaxTime`, STOP and report it; do not shorten the job silently.
- **Allocation.** `--nodes=1`, `--ntasks=1`, `--cpus-per-task=8`. Whether 8 means eight whole
  cores, eight SMT threads or one L3 domain on the Ryzen AI MAX+ 395 is unknown; the row records
  the effective cpuset, so the allocation is visible rather than assumed. No `--mem`, no
  `--exclusive`, no `--nodelist`, no `--constraint`, no `reservation`: none of them is known to
  exist or to be needed.
- **cgroup.** Slurm constrains the job with cgroup v2, and the job's own cgroup (the `0::` entry of
  `/proc/self/cgroup`) carries `cpuset.cpus.effective` and `cpu.max` under
  `/sys/fs/cgroup/<job cgroup>`. Within v2, a cgroup without `cpuset.cpus.effective` falls back to
  `cpuset.effective_cpus` and then `cpuset.cpus`, and `cpuset_source` names the file that was read.
  A cgroup v1 host has no `0::` entry: the recorder does not map v1 controller mounts and reads no
  cgroup file at the hierarchy root (the node's values are not the job's), so it records
  `cgroup: null`, `cpu_max: null` and `cpuset_source: "sched_getaffinity"` with a warning. That
  row has no allocation: **STOP** instead of reporting it. A `cpu.max` of `max 100000` means no
  bandwidth cap was visible in the job's cgroup; it does not mean the node was uncapped.
- **cpufreq.** The compute node exposes `scaling_governor`, `scaling_cur_freq` and
  `cpufreq/boost` in sysfs for the CPUs in the allocation. If a file is absent the row says
  `null` and carries a warning; that is a recorded fact about the node, not a reason to rerun.
- **Python.** `python3` (3.8 or newer, standard library only) is on `PATH` on the compute node.
  `record.py` imports nothing else.
- **Paths.** One directory is visible to both sides: the worker writes the binary, the recorder, the
  rendered script, and submits; the compute node reads them and writes the log and the row back to
  the same tree. Whether that is a shared filesystem, a bind mount or something else is unknown; if
  no path is visible to both sides, **STOP** and report it, because the template does not guess a
  copy direction. Every path in the rendered script is absolute and the job's working directory is
  not used.
- **Result.** Slurm writes `slurm-<job id>.out`/`.err` and the recorder writes `<job id>.json`
  into the result directory. The result directory must exist and be writable by the job user
  *before* submission (Slurm opens the log there), and the recorder writes one JSON object, one
  line, and nothing else.
- **Frequency sampling.** `scaling_cur_freq` is sampled every 2 s while the measured command runs,
  plus once before it starts and once after it stops. min/median/max are over all
  (CPU, sample) readings, not per CPU; the row also reports the sampled CPU set, the interval and
  the sample count.
- **Who submits.** The worker has a Slurm client configured for evo2 (`sbatch`, `squeue`,
  `scontrol`, `sacct`, `sinfo`) and may submit to `perf` without an interactive session on evo2.
  The job's exit code is the measured program's exit code; a non-zero code makes Slurm report
  `FAILED` even when the row is valid, so the state alone is not the verdict.
- **Isolation.** Nothing here isolates the job from another job on the same node beyond the
  allocation. Whether `perf` is quiet or shared is unknown and is not claimed.

## Step 0. What you are given

From the lead: the absolute path of the binary **as built on the worker**, its arguments, a
label, and the revision it was built from. If one is missing: **STOP**, report "brief incomplete:
<what is missing>". You do not fill it in.

```sh
META=$(git rev-parse --show-toplevel)   # in the tensor4all-meta checkout
SKILL=$META/skills/evo2-perf-job
REPO=<the repository the binary was built from>
BIN=/absolute/path/to/prebuilt/binary
BINARGS=()                              # or the vector the lead gave, e.g. BINARGS=(-n 4)
LABEL=colmat-gemm-<rev8>-<what>         # letters, digits, '.', '_', '-'; it becomes a filename
```

Check once that the partition is reachable and what it says about itself:

```sh
sinfo -h -p perf -o '%P %a %l %D %N'
```

Expected: one line naming `perf`, its availability, its `MaxTime`, node count and node list. If
`sinfo` fails or the partition is absent: **STOP**, report the command's output verbatim. Note the
`MaxTime` and the node list for the report; the first real job fills them into this page.

## Step 1. Record the binary and its hash (on the worker)

```sh
test -x "$BIN" || echo "STOP: not executable"
sha256sum "$BIN"
git -C "$REPO" rev-parse HEAD
```

Keep the hash and the revision for step 6 and the report. The row carries the hash, not the
revision; you report the revision beside it. If the binary is not executable: **STOP**.

## Step 2. Copy the binary to the evo2-visible path

```sh
EVO2_ROOT=<evo2-visible-dir>
EVO2_BIN=$EVO2_ROOT/bin/$LABEL
EVO2_RECORD=$EVO2_ROOT/bin/record.py
EVO2_RESULTS=$EVO2_ROOT/results/$LABEL
mkdir -p "$(dirname "$EVO2_BIN")" "$EVO2_RESULTS"
cp "$BIN" "$EVO2_BIN"
cp "$SKILL/record.py" "$EVO2_RECORD"          # the job runs this copy, not one from the checkout
sha256sum "$EVO2_BIN"
```

The second hash must equal the first, and the recorder must be readable on the evo2 side. If not,
or the directory is not writable/readable on the evo2 side: **STOP**. Do not "fix" it by changing
the path in the rendered script only. The renderer accepts `--label` only as
`[A-Za-z0-9._-]{1,64}` (it becomes `$LABEL.sbatch`) and `--result-dir` only as
`/[A-Za-z0-9._/+@:=-]+`: keep `$EVO2_ROOT` free of spaces and other punctuation, or step 3 refuses
it with exit 2.

## Step 3. Render the job script (no cluster needed)

Look first, then write:

```sh
python3 "$SKILL/perf-job.py" --dry-run \
    --binary "$EVO2_BIN" --record "$EVO2_RECORD" --result-dir "$EVO2_RESULTS" --label "$LABEL" \
    -- "${BINARGS[@]}"

python3 "$SKILL/perf-job.py" render --out "$EVO2_RESULTS/$LABEL.sbatch" \
    --binary "$EVO2_BIN" --record "$EVO2_RECORD" --result-dir "$EVO2_RESULTS" --label "$LABEL" \
    -- "${BINARGS[@]}"
```

Expected: exit 0, `perf-job: wrote ...`, and a script whose `#SBATCH --partition=perf`,
`--time=00:30:00`, `--cpus-per-task=8` and rendered-assumption comment are the values this job
uses; `cat` the file once and read them. If the renderer exits 2, or the printed script contains
`@@`: **STOP** and paste the message. If the cluster's facts differ (for example a lower
`MaxTime`), the correction goes into the template and the `## Assumptions` list — a change to the
repository — not into this rendered copy; report the mismatch instead of submitting.

## Step 4. Submit

On the machine that holds the evo2 Slurm client (the worker, per the owner policy):

```sh
sbatch "$EVO2_RESULTS/$LABEL.sbatch"
# Submitted batch job 12345
```

Read the job id from that line. If the output is not exactly `Submitted batch job <N>`, or
`sbatch` printed an error: **STOP**; do not guess a job id and do not resubmit.

## Step 5. Wait, and read the accounting line

```sh
JOB=<N>
for _ in $(seq 1 150); do
    state=$(squeue -h -j "$JOB" -o '%T') || { echo "STOP: squeue failed" >&2; break; }
    [ -n "$state" ] || break
    sleep 15
done
sacct -j "$JOB" --format=JobID,JobName,State,ExitCode,Elapsed,NNodes,NodeList
```

The loop is bounded at about 37 minutes, past the 30-minute `--time`. `scontrol show job "$JOB"`
is the one-shot alternative if you only want a single check. Wait in this foreground call; do not
read the job log or the result file while it runs.

Apply the state:

- `COMPLETED`: continue to step 6.
- `FAILED`: continue **only** to read the row; a non-zero exit makes Slurm say `FAILED` while the
  row is still the measurement. The row's `exit_code` is the verdict on the program; the job's
  failure state is not a reason to rerun.
- `TIMEOUT`, `OUT_OF_MEMORY`, `NODE_FAIL`, `PREEMPTED`, `BOOT_FAIL`, `DEADLINE`, `CANCELLED`:
  **STOP**, report the `sacct` line verbatim; the lead decides whether a rerun is worth it.
- The loop ends while the job is still `PENDING`/`RUNNING`, or `squeue`/`sacct` errors: **STOP**,
  quote the output.

## Step 6. Read the one row

```sh
cat "$EVO2_RESULTS/$JOB.json"
```

Expected: one line of JSON, `job_id` equal to `$JOB`, `label` equal to `$LABEL`,
`binary_sha256` equal to the hash from step 1, and `cpuset_source` naming a cgroup file, not
`sched_getaffinity` (that would mean the row has no allocation; see the cgroup assumption). If any
of these differs — two binaries with one label is a measurement of something the lead did not
name — **STOP** and say which. If the file is missing: **STOP**, paste
`"$EVO2_RESULTS/slurm-$JOB.out"` and `.err`.

Do not edit the row, reformat it into columns, average it with another row, or rerun to get a
"better" one. It is one observation, and its `warnings` are part of it.

## Step 7. Report

Reply to the lead with, in this order:

1. the revision, the label, and the binary's sha256;
2. the exact `sbatch` line and the job id;
3. the `sacct` line verbatim;
4. the JSON row verbatim, on one line (do not pretty-print, do not drop fields);
5. `Not verified:` followed by whatever you could not check — at minimum, whether governor and
   boost were what the operator intends (you only read them), whether the node was quiet, and
   whether the partition facts match the assumptions.

No interpretation: no comparison with another row, no speedup, no conclusion.

## What a `perf` row is, and what it is not

It **is** one short job on one node of evo2's `perf` partition: the binary's hash, the allocation
the job actually got, the governor/boost and the frequency the CPUs actually ran at, the wall
time and the exit code, all read from inside that job. It is a screening data point for the
caller's own revisions under the same assumptions, and it is comparable to another row only when
label, arguments and assumptions are the same.

It **is not** a publication run: it has no pin, no suite, no repetitions or acceptable-age set, no
idle-gate guard set, no profile and no page; nothing is rendered from it and no `result/` or site
is touched. It is **not** a bench cell: the long periodic measurement (one cell = one job) belongs
to the bench lead, not here. It does not survive a change of node, allocation, governor or boost,
and a wide frequency spread, an unexpected governor, or a shared node weakens it. The row reports
those facts; the executor does not normalize them away or judge the number.

## Reference

- Issue: tensor4all-meta#187 (owner policy 2026-12-11: kernels are written on the evo/minisforum
  workers and measured only by a short job on evo2's `perf` partition; `bench` stays with the
  bench lead).
- Self-test, on any Linux host, no cluster: `python3 skills/evo2-perf-job/selftest.py`.
- Renderer help: `python3 skills/evo2-perf-job/perf-job.py --help`; recorder help:
  `python3 skills/evo2-perf-job/record.py run --help`.
- The recorder's row schema is `evo2-perf-job/1`: `label`, `job_id`, `node`, `partition`,
  `cgroup`, `cpus`, `cpus_count`, `cpuset_source`, `cpus_requested`, `cpu_max`, `governor`,
  `cpufreq_boost`, `freq_khz` (`min`, `median`, `max`, `samples`, `interval_s`, `cpus_sampled`),
  `wall_s`, `started`, `ended`, `binary_sha256`, `binary_bytes`, `exit_code`, `signal`, `error`,
  `warnings`.
