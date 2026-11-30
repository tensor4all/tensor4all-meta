# Why pure Rust

**Status:** position paper (2026-11, updated 2026-11-30). Numbers are quoted
from the benchmark and design documents linked next to them, with the hardware and the commit
they were measured at. Re-check them before quoting them elsewhere.

The tenferro stack (strided-rs, threadteam, colmat, tcontract, tlinalg,
tenferro-rs, tenferro-sci-rs) keeps its numerical kernels in Rust instead of
calling C, C++ or Fortran libraries such as MKL, OpenBLAS, AOCL or LAPACK.
This note explains why. It does not argue for Rust over Julia, C++ or Python;
for that, see [why_rusty_julia.md](why_rusty_julia.md) and
[why_rusty_openmx.md](why_rusty_openmx.md).

**In short:** at many threads, performance depends on precise control of the
threads, and the BLAS and LAPACK interfaces give a caller no way to hand over
its threads. Rust had no counterpart to OpenMP either. So we built the stack as
one piece, from threads (threadteam) to dense linear algebra (colmat) to
tensors (tenferro), with one owner of the threads throughout. The price is the
work of writing and validating the kernels. That work has been done for dense
linear algebra, and colmat measures on par with vendor libraries on the
hardware we have tested.

## 1. What "pure Rust" means here

- **Build time:** `cargo` alone. No C, C++ or Fortran is compiled, and there is
  no `build.rs` that compiles native code, no CMake and no pkg-config.
- **Run time exceptions:** vendor libraries that only a vendor can provide are
  loaded at run time, not linked at build time: CUDA, Metal, HDF5 and MPI
  (for example [hdf5-rt](https://github.com/tensor4all/hdf5-rt) and
  [rsmpi-rt](https://github.com/tensor4all/rsmpi-rt)). GPU kernel source
  compiled at run time (NVRTC) may include upstream C++ headers, such as
  SciPy's xsf.
- **Vendor CPU libraries stay optional:** they are benchmark baselines and
  migration targets, not dependencies.

## 2. What we do not lose

The usual objection is that hand-written kernels cannot match decades of
vendor tuning, and cannot be trusted as much as LAPACK. colmat, the stack's
dense linear algebra (derived from [faer](https://codeberg.org/sarah-quinones/faer)),
is the test of that objection.

**Speed.** From [colmat-benchmark](https://tensor4all.org/colmat-benchmark/) at
colmat `93da621` (0.34.0), f64/c64, sizes from 32 up to 768, 1 to 8 threads, on
a Zen 5 host (Ryzen AI 9 HX 470, 12 cores; marked provisional), 720 cells per
vendor:

| against | colmat faster | median vendor time / colmat time |
| --- | --- | --- |
| Intel MKL 2026.2 | 615 / 720 (85%) | 1.32 |
| AMD AOCL 6.0.0 | 392 / 720 (54%) | 1.01 |
| OpenBLAS 0.3.32 | 620 / 720 (86%) | 1.23 |

On Zen 2 (EPYC 7702P, 64 cores, MKL only, 16 to 60 threads) colmat wins
141 of 180 cells. Where it loses is recorded as well:

- small `eigh`, `qr` and multi-threaded small `gemm` against MKL;
- small and tall `gemm` against AOCL;
- Intel Cascade Lake (Xeon Platinum 8280), where MKL wins most cells and `lu` and
  `qr_factor` are the gap (a short run, below the timing baseline).

colmat's own goal is parity plus control, not to beat vendor libraries
everywhere.

**Correctness.** colmat runs a Rust adaptation of the LAPACK 3.12.0 test suite
over 16 routine families every night
([lapack-validation.md](https://github.com/tensor4all/colmat-rs/blob/main/docs/lapack-validation.md)).
Results are bitwise reproducible on the same machine and build at a fixed
thread count
([reproducibility.md](https://github.com/tensor4all/colmat-rs/blob/main/docs/reproducibility.md)).
Per-routine tests check that steady-state calls do not allocate.

## 3. What we gain

### 3.1 Precise thread control is part of performance

Optimizing colmat taught us that at many threads, who owns the threads, where
they run and how they wait decide the time as much as the arithmetic does.
Each item below was found while tuning colmat and is now built into
threadteam:

- **Pinning removes slow runs.** On EPYC 7702P, colmat `qr_factor` f64 n=512 at
  16 threads had slow processes in 11 of 20 runs unpinned and 0 of 20 pinned
  ([threadteam placement.md](https://github.com/tensor4all/threadteam-rs/blob/main/docs/design/placement.md)).
- **The leader's placement counts.** On a Ryzen AI MAX+ 395, LU n=512 took
  231 ms when only the members were pinned, against 0.9 ms when the leader was
  placed too (same record).
- **NUMA placement is visible.** On a 2-socket Xeon Platinum 9242 (4 NUMA
  nodes), reported in threadteam#57, packed placement was 1.57x slower than
  unpinned on fresh memory and 1.33x faster on warm memory.
- **A team has to be held, not rebuilt.** On a 64-CPU host, a GEMM of
  n=128 with a new pool per call cost a fixed 16 ms, against 0.02 ms with the
  team held (tensor4all/faer#107, summarized in
  [threadteam waiting.md](https://github.com/tensor4all/threadteam-rs/blob/main/docs/design/waiting.md)).
  A bidiagonalization at n=512 on eight threads took 25.5 ms with the members
  woken for each parallel region and 19.2 ms with the team held.
- **How idle threads wait matters on a shared node.** Threads that only spin
  stay stacked on CPUs that other processes also use, and every parallel region
  then waits for a descheduled member. threadteam now waits as the OpenMP
  runtimes do (a bounded spin, a short yield, then a sleep). On a 64-CPU host
  saturated by other users, 200 sections of 5 µs went from 776 ms to 14.5 ms
  per call (a first reading, not an acceptance run; same record).
- **Whether to go parallel depends on the dispatch cost.** A region runs in
  parallel only when its estimated serial time exceeds a fixed multiple of the
  measured cost of dispatching to the team
  ([threadteam thresholds.md](https://github.com/tensor4all/threadteam-rs/blob/main/docs/design/thresholds.md)).

None of these can be set from outside a library that keeps its own threads.

### 3.2 Why colmat does not sit on BLAS and LAPACK

LAPACK is the most widely used dense linear algebra interface, and its
reference implementation is the correctness reference for colmat (section 2).
We do not call it, because its interface dates from Fortran before threads.

- A BLAS or LAPACK routine takes arrays, sizes and leading dimensions. No
  argument says which threads to use. The thread count comes from process-wide
  state: environment variables and global setters
  (`openblas_set_num_threads`, `mkl_set_num_threads`). oneMKL's thread-local
  count is the finest control on offer, and it is a count, not a set of
  threads.
- A caller cannot pass its own thread pool or team, cannot say which cores to
  use, and cannot keep the library's threads from competing with its own. FFTW's
  thread callback is the one widely used library where the host can run the
  library's jobs on its own threads.
- Nested parallelism therefore breaks at the library boundary. OpenBLAS inside
  an OpenMP region runs on one thread and may deadlock without its OpenMP
  build; two spinning pools "hog the CPU" at every hand-off; parallel tasks that
  each enter a parallel library oversubscribe the machine quadratically.
  [threadteam-roadmap.md](design/threadteam-roadmap.md), section 3, surveys
  these failure modes in BLIS, OpenBLAS, oneMKL, PLASMA, FFTW, PyTorch, LAMMPS
  and GROMACS.

The stack needs nesting: a contraction in tcontract runs GEMMs inside its own
parallel loop, and a batch of small factorizations wants one group of threads
per factorization. So colmat's kernels take the caller's threads, and the
dense linear algebra is written in Rust. Speed was not the reason; matching it
was the condition (section 2).

### 3.3 Rust had no counterpart to OpenMP

C and Fortran codes get teams, barriers, places, binding policies and wait
policies from OpenMP. We looked for the same in Rust (crates.io, 2026-11-30):

- **Rayon**, the standard choice, is work-stealing parallelism over a global
  pool or an explicitly installed one. It has no teams whose threads meet at a
  barrier and no places or binding policies; topology-aware scheduling
  ([rayon#319](https://github.com/rayon-rs/rayon/issues/319), opened 2017) and
  thread affinity ([rayon#630](https://github.com/rayon-rs/rayon/issues/630),
  2019) are open requests.
- **chili** and **forte** lower the cost of fork-join; **orx-parallel** offers a
  parallel iterator API. None of them places threads.
- **paralight** can pin each worker to one CPU, without placement policies,
  NUMA awareness or nested teams.
- **core_affinity** and **hwlocality** are building blocks for pinning and
  topology, not runtimes. **openmp-sys** links libgomp, a C runtime.

threadteam fills this gap: OpenMP-style teams and barriers, placement with
OpenMP's places and binding semantics, staged waits, teams that are held across
calls, and one splittable token (`Exec`) that carries all of it. Its workers
run on a private Rayon pool per `Pool`, never on Rayon's global pool, and no
Rayon type is public. threadteam does not depend on the rest of the stack and
can be used by any Rust code.

### 3.4 One owner of the threads

In the tenferro stack, threadteam is the one crate that starts CPU threads.
Every kernel above it takes the caller's execution token: strided, tcontract,
tlinalg, colmat and tenferro. A contraction in tcontract that calls GEMM in
colmat runs on the same team, with the same placement. This holds for every
routine because the kernels are ours. An outside crate that takes its threads
from threadteam shares the same owner.

**Not measured yet:** an end-to-end case where nesting (tcontract calling GEMM
on one team), or a run on a multi-socket node, beats the same work on a vendor
library with its own pool. The tcontract campaigns so far are single-socket, at
1 and 4 threads. A multi-socket comparison at 1, 2 sockets and several thread
counts is the next measurement this note needs.

### 3.5 Reproducibility and no hidden state

Bitwise reproducibility at a fixed thread count, no allocation in steady state
and no implicit global pool are properties of the code we own, and are tested
there. With a vendor library, they hold only as far as its documentation says.
For example, MKL needs its CNR mode for reproducibility and charges up to 2x
in its strict mode.

### 3.6 Distribution

A pure Rust crate builds with `cargo` alone on every target Rust supports. The
same code runs on x86 Linux servers and on Apple Silicon, where t4a-gemm has
SME kernels. It goes into Python wheels
and Julia JLL artifacts without a system BLAS, and two installed copies do not
fight over `libgomp` and `libiomp`.

Such a binary is built once and runs on CPUs with different SIMD sets, so the
kernels choose their SIMD path at run time (the shared rule in
tensor4all-agent-rules, `rules/rust/performance.md`, "SIMD Dispatch"). Where a
level is still reachable only through a build feature, it is tracked as a bug:
AVX-512 in colmat and t4a-gemm
([colmat-rs#39](https://github.com/tensor4all/colmat-rs/issues/39)).

There is no garbage collector and no language runtime to start, so the stack can
be loaded into a Julia or Python process as an ordinary library. MPI and HDF5
are loaded at run time for the same reason: the library can use the copies that
MPI.jl or mpi4py and HDF5.jl or h5py already loaded
([tenferro-rs#2735](https://github.com/tensor4all/tenferro-rs/issues/2735)).

### 3.7 Verification at every layer

Because every layer is Rust in one workspace graph, the same checks apply at
every level:

- reference values from LAPACK, mpmath and SciPy, with a stated tolerance;
- autodiff checked against finite differences;
- allocation counts;
- loom models for the threading core.

A bug can be followed from a tenferro operation down to a colmat kernel
without crossing a language or a binary boundary.

### 3.8 Maintenance by people and agents

The C and Fortran boundary was the expensive part of earlier two-language
stacks: build systems, ABI details and knowledge held by one maintainer (the
bus factor; see [why_rusty_julia.md](why_rusty_julia.md)). Without it, a
contributor or a coding agent can read, change and test the whole path from the
user-facing operation to the kernel with one toolchain. The compiler and the
test suites check that work.

A common view is that a strict type system matters less once an AI writes the
code: the model reasons well, and types only add refactoring work. Our
experience points the other way. An agent's mistakes are rare but certain over
thousands of changes, and the ones that tests miss (aliasing, lifetimes, which
thread owns what) are the ones Rust rejects before the code runs. The
refactoring that types demand is paid by the agent, which is cheap; the errors
they rule out would be paid by people reviewing numerical results, which is
not.

## 4. What it costs, and how the cost is paid

- **Porting effort.** LAPACK-level algorithms, special functions (SciPy's xsf)
  and quadrature rules have to be written or ported. We start from proven code
  (faer, xsf, LAPACK's own tests) and port the upstream tests before the
  implementation.
- **Risk of porting errors.** New code has not been run by many users. This is
  answered by validation against references (section 2) and by public
  benchmarks keyed to commits and hardware. Defects found in upstream libraries
  are recorded with their evidence.
- **Gaps that remain.** Some shapes and hosts still lose (section 2). These are
  tracked as issues in colmat-rs and colmat-benchmark, not hidden.

## 5. Where the stack stands

| layer | crate | pure Rust | notes |
| --- | --- | --- | --- |
| strided views and kernels | strided-rs | yes | |
| threads | threadteam | yes | one owner of CPU threads; usable on its own |
| dense linear algebra | colmat (t4a-gemm for GEMM) | yes | vendor libraries only as benchmark baselines |
| contraction | tcontract | yes | TAPP C ABI offered for other languages |
| factorizations for tensors | tlinalg | yes | on colmat |
| tensors, autodiff | tenferro-rs | yes on CPU | CUDA and Metal loaded at run time; XLA through a PJRT plugin loaded at run time |
| numerical algorithms | tenferro-sci-rs (planned) | yes | independent pure Rust cores; xsf headers only in GPU kernels |
