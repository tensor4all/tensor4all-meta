#set document(
  title: "tensor4all Ecosystem Overview (December 2026)",
  author: "tensor4all",
)

#set page(
  paper: "a4",
  margin: (top: 11mm, bottom: 12mm, left: 13mm, right: 13mm),
  footer: context [
    #set text(size: 7.8pt, fill: rgb("#64748b"))
    #line(length: 100%, stroke: 0.5pt + rgb("#e2e8f0"))
    #v(2.5pt)
    #grid(
      columns: (1fr, auto),
      [tensor4all Ecosystem Overview · December 2026 · Click any navy label to open repository, docs, or benchmarks],
      [#counter(page).display("1 / 1", both: true)],
    )
  ],
)

#set text(
  font: ("Helvetica Neue", "Arial", "Hiragino Sans"),
  size: 8.8pt,
  fill: rgb("#1e293b"),
  lang: "en",
)

#set par(leading: 0.56em, justify: false)

// Restrained Corporate Office Palette
#let navy = rgb("#1e3a5f")
#let link_col = rgb("#1e4b85")
#let steel = rgb("#3b5978")
#let teal = rgb("#2c5f63")
#let bronze = rgb("#7c5e3b")
#let charcoal = rgb("#334155")

#show link: it => text(fill: link_col, weight: "medium")[#it]

#let pill(label, url) = {
  box(
    fill: rgb("#f2f6fa"),
    stroke: 0.65pt + rgb("#b8c7d9"),
    radius: 3pt,
    inset: (x: 6.5pt, y: 2.5pt),
    link(url, text(size: 7.8pt, weight: "bold", fill: navy)[#label ↗]),
  )
}

#let tag_link(label, url) = {
  box(
    fill: rgb("#f4f6f8"),
    stroke: 0.5pt + rgb("#cbd5e1"),
    radius: 2.5pt,
    inset: (x: 4pt, y: 1.4pt),
    link(url, text(size: 7.2pt, weight: "bold", fill: link_col)[#label]),
  )
}

#let sec_head(num, title, accent: rgb("#1e3a5f")) = {
  v(4pt, weak: true)
  block(
    width: 100%,
    below: 3.5pt,
    breakable: false,
    [
      #grid(
        columns: (auto, 1fr),
        gutter: 6pt,
        align: horizon,
        box(
          fill: accent,
          radius: 2.5pt,
          inset: (x: 5pt, y: 1.5pt),
          text(size: 8pt, weight: "bold", fill: white)[#num],
        ),
        text(size: 10.6pt, weight: "bold", fill: rgb("#0f172a"))[#title],
      )
      #v(1.5pt)
      #line(length: 100%, stroke: 0.8pt + rgb("#cbd5e1"))
    ],
  )
}

#let mini_card(title, url, badge, accent, bg, bd, bullets, links_row) = {
  block(
    width: 100%,
    fill: bg,
    stroke: (top: 2pt + accent, left: 0.6pt + bd, right: 0.6pt + bd, bottom: 0.6pt + bd),
    radius: (bottom: 4pt),
    inset: (x: 8pt, y: 6pt),
    breakable: false,
    [
      #grid(
        columns: (1fr, auto),
        align: horizon,
        link(url, text(size: 9.6pt, weight: "bold", fill: accent)[#title]),
        box(fill: rgb("#f1f5f9"), stroke: 0.4pt + rgb("#cbd5e1"), radius: 2.5pt, inset: (x: 4pt, y: 1.3pt), text(size: 6.8pt, weight: "bold", fill: charcoal)[#badge]),
      )
      #v(3pt)
      #set text(size: 7.9pt, fill: rgb("#334155"))
      #bullets
      #v(4pt)
      #links_row
    ],
  )
}

// ============================================================================
// PAGE 1 (MAIN BRIEF): VELOCITY, STACK MAP & THREE FLAGSHIPS
// ============================================================================

#block(width: 100%, below: 5pt)[
  #grid(
    columns: (1fr, auto),
    align: bottom,
    [
      #text(size: 7.8pt, weight: "bold", fill: steel)[ECOSYSTEM BRIEF · DECEMBER 2026 (PAGES 1–2 MAIN · PAGE 3 APPENDIX)]
      #v(2pt)
      #text(size: 17pt, weight: "bold", fill: rgb("#0f172a"))[tensor4all: Pure-Rust Scientific & HPC Stack]
    ],
    [
      #pill("GitHub Org", "https://github.com/tensor4all")
      #h(3pt)
      #pill("Stack Guide", "https://tensor4all.org/tensor4all-meta/stack/")
      #h(3pt)
      #pill("Website", "https://tensor4all.org/")
    ],
  )
  #v(3.5pt)
  #text(size: 8.5pt, fill: rgb("#475569"))[
    Evolved from Tensor Cross Interpolation (TCI) and Quantics Tensor Trains (QTT) into a *25+ repository, strictly layered Rust ecosystem* for tensor networks, differentiable dense tensors, high-performance linear algebra, and MPI-distributed arrays. Every layer is usable standalone—including from C, Fortran, and Julia.
  ]
]

#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  gutter: 6pt,
  ..((
    ("Zero Global State", "Caller lends threadteam & GPU engines; safe inside MPI/Julia", navy),
    ("Column-Major & C ABIs", "Fortran/LAPACK/Julia layout; TAPP & DLPack C interfaces", teal),
    ("Pure-Rust Build", "Cargo-only build; dlopen for CUDA, Metal, ROCm, MPI, HDF5", bronze),
    ("Oracle & Bench Gated", "LAPACK 3.12, SciPy/mpmath, ISA disassembly & 8 bench repos", steel),
  ).map(((t, s, c)) => block(
    width: 100%,
    fill: rgb("#f8fafc"),
    stroke: (top: 2pt + c, left: 0.5pt + rgb("#e2e8f0"), right: 0.5pt + rgb("#e2e8f0"), bottom: 0.5pt + rgb("#e2e8f0")),
    radius: (bottom: 3pt),
    inset: (x: 6.5pt, y: 4.5pt),
    [
      #text(size: 8.1pt, weight: "bold", fill: c)[#t] \
      #v(1.2pt)
      #text(size: 7.2pt, fill: rgb("#475569"))[#s]
    ],
  )))
)

#sec_head("1", "Development Velocity: Monthly Merged PRs Across github.com/tensor4all")

#figure(
  image("figures/20261222/fig0_prs.svg", width: 96%),
)

#sec_head("2", "Full Stack Map (Each Layer Depends Strictly Downward)")

#figure(
  image("figures/20261222/fig1_stack.svg", width: 80%),
)

#sec_head("3", "The Three Flagships")

#grid(
  columns: (1fr, 1fr, 1fr),
  gutter: 7pt,
  mini_card(
    "★ tensor4all-rs",
    "https://github.com/tensor4all/tensor4all-rs",
    "Algorithms",
    teal,
    rgb("#f8fafc"),
    rgb("#cbd5e1"),
    [
      • TCI2, QTT operators (Fourier/shift), arbitrary-topology `TreeTN` (DMRG/TDVP)\
      • Adaptive patching, TreeACI/RSI, HDF5\
      • C API powering #link("https://github.com/tensor4all/Tensor4all.jl")[Tensor4all.jl] & Python
    ],
    [#tag_link("GitHub", "https://github.com/tensor4all/tensor4all-rs") #h(2pt) #tag_link("Guide", "https://tensor4all.org/tensor4all-rs/") #h(2pt) #tag_link("Bench", "https://github.com/tensor4all/tensor4all-benchmark")],
  ),
  mini_card(
    "★ tenferro-rs",
    "https://github.com/tensor4all/tenferro-rs",
    "v0.12+ · Runtime",
    navy,
    rgb("#f8fafc"),
    rgb("#cbd5e1"),
    [
      • Typed/dynamic tensors, einsum, linalg, FFT\
      • Eager (`backward`) & Traced AD (VJP/JVP/HVP, complex Wirtinger)\
      • CPU, native CUDA, landing Apple Metal
    ],
    [#tag_link("GitHub", "https://github.com/tensor4all/tenferro-rs") #h(2pt) #tag_link("Docs", "https://tensor4all.org/tenferro-rs/") #h(2pt) #tag_link("Bench", "https://tensor4all.org/tenferro-benchmark/")],
  ),
  mini_card(
    "★ colmat-rs",
    "https://github.com/tensor4all/colmat-rs",
    "v0.34+ · Linalg",
    steel,
    rgb("#f8fafc"),
    rgb("#cbd5e1"),
    [
      • Pure-Rust dense/sparse linalg (ex `t4a-faer`)\
      • Nested `Par::Team` control, 0 steady allocs\
      • LAPACK 3.12 nightly checks; beats MKL on 85% of Zen 5 cells
    ],
    [#tag_link("GitHub", "https://github.com/tensor4all/colmat-rs") #h(2pt) #tag_link("docs.rs", "https://docs.rs/colmat") #h(2pt) #tag_link("Bench", "https://tensor4all.org/colmat-benchmark/")],
  ),
)

// ============================================================================
// PAGE 2 (MAIN BRIEF): DIRECTORY, ADOPTION & 2027 ROADMAP
// ============================================================================
#pagebreak()

#sec_head("4", "Clickable Component Directory")

#set table(
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: (x: 5pt, y: 3.6pt),
)

#table(
  columns: (16%, 24%, 45%, 15%),
  fill: (x, y) => if y == 0 { navy } else if calc.odd(y) { rgb("#f8fafc") } else { white },
  table.header(
    text(fill: white, weight: "bold", size: 8pt)[Layer],
    text(fill: white, weight: "bold", size: 8pt)[Repository],
    text(fill: white, weight: "bold", size: 8pt)[What It Provides],
    text(fill: white, weight: "bold", size: 8pt)[Links],
  ),
  [*SciPy Layer*],
  link("https://github.com/tensor4all/tenferro-sci-rs")[*tenferro-sci-rs*],
  [Pure-Rust cores (`krylov`, `xsf` specials + `Df64`, L-BFGS-B, AAA/splines, quadrature) + differentiable `tenferro-*` wrappers],
  [#tag_link("Design", "https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/tenferro-sci.md") #tag_link("Bench", "https://github.com/tensor4all/tenferro-sci-benchmark")],

  [*Distributed*],
  link("https://github.com/tensor4all/pencil-rs")[*pencil-rs*] + [ (Appendix A)],
  [MPI column-major `PencilArray`, checked transposes, unified `MpiFftPlan` (C2C/R2C/R2R/DHT), parallel HDF5],
  [#tag_link("Design", "https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/pencil-rs-adoption.md") #tag_link("Bench", "https://github.com/tensor4all/pencil-benchmark")],

  [*Contraction*],
  [#link("https://github.com/tensor4all/tcontract-rs")[*tcontract-rs*] / #link("https://github.com/tensor4all/cpueinsum-rs")[*cpueinsum-rs*]],
  [Strided binary contraction (no pre-transpose, TAPP & DLPack C ABI); N-ary einsum & irregular `GroupedPlan`],
  [#tag_link("tcontract", "https://tensor4all.org/tcontract-benchmark/") #tag_link("einsum", "https://tensor4all.org/cpueinsum-benchmark/")],

  [*Batched Linalg*],
  link("https://github.com/tensor4all/tlinalg-rs")[*tlinalg-rs*],
  [Tensor-free batched SVD, QR, LU, Cholesky, `eigh`, `eig` (auto lane-vs-inner thread split) + C API],
  [#tag_link("Bench", "https://tensor4all.org/tlinalg-benchmark/")],

  [*GPU & SIMD*],
  [#link("https://github.com/tensor4all/t4a-gpu-backend")[*t4a-gpu-backend*], #link("https://github.com/tensor4all/elem-simd-math-rs")[*elem-simd*]],
  [Standalone `dlopen` CUDA & Apple Metal runtimes, NVRTC/MSL kernels; SLEEF stable-SIMD math],
  [#tag_link("Metal", "https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/metal-backend.md") #tag_link("ROCm", "https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/rocm-backend.md")],

  [*Foundation*],
  [#link("https://github.com/tensor4all/strided-rs")[*strided-rs*], #link("https://github.com/tensor4all/threadteam-rs")[*threadteam-rs*], #link("https://github.com/tensor4all/hostbuf-rs")[*hostbuf-rs*]],
  [Shared `StridedView` & fused elementwise DAG; sole CPU thread-pool owner with pinning/NUMA; reusable scratch],
  [#tag_link("NUMA", "https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/numa-workspace-v1.md") #tag_link("Threads", "https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/threadteam-roadmap.md")],

  [*Host & MPI*],
  [#link("https://github.com/tensor4all/hataori-rs")[*hataori-rs*], #link("https://github.com/tensor4all/rsmpi-rt")[*rsmpi-rt*], #link("https://github.com/tensor4all/hdf5-rt")[*hdf5-rt*]],
  [Outer Rayon/MPI `map` & `pmap`; runtime-loaded (`dlopen`) MPI & HDF5 sharing host libraries with Julia/Python],
  [#tag_link("hataori", "https://tensor4all.org/hataori-rs/")],

  [*Verification*],
  [#link("https://github.com/tensor4all/campaign-toolkit")[*campaign-toolkit*], #link("https://github.com/tensor4all/tensor-ad-oracles")[*ad-oracles*], #link("https://github.com/tensor4all/tensor4all-meta")[*meta*]],
  [Unified benchmark schema (8 campaigns); PyTorch/SciPy/Arb derivative oracles; single-version & ISA audit gates],
  [#tag_link("Rules", "https://github.com/tensor4all/tensor4all-agent-rules") #tag_link("Design", "https://github.com/tensor4all/tensor4all-meta/tree/main/docs/design")],

  [*Classic (Stable)*],
  [#link("https://github.com/tensor4all/xfac")[*xfac*], #link("https://github.com/tensor4all/TensorCrossInterpolation.jl")[*TCI.jl*], #link("https://github.com/tensor4all/QuanticsTCI.jl")[*QuanticsTCI.jl*]],
  [Established C++/Python & Julia TCI/QTT packages widely used in published computational physics papers],
  [#tag_link("Software", "https://tensor4all.org/software/") #tag_link("Tutorials", "https://tensor4all.org/juliatutorials/")],
)

#sec_head("5", "Measured Performance & Active Research Adoption")

#grid(
  columns: (1fr, 1fr),
  gutter: 7pt,
  block(width: 100%, fill: rgb("#f8fafc"), stroke: 0.8pt + rgb("#cbd5e1"), radius: 4pt, inset: (x: 8pt, y: 6pt))[
    #text(size: 8.8pt, weight: "bold", fill: navy)[Open Verification & Public Benchmarks]
    #v(2.5pt)
    #set text(size: 7.9pt, fill: rgb("#334155"))
    • *Dense Linalg (#link("https://tensor4all.org/colmat-benchmark/")[colmat-benchmark])*: Faster than MKL 2026.2 on *85%* of Zen 5 cells (median 1.32×) & OpenBLAS on *86%* (1.23×); small-matrix gaps openly listed.\
    • *Tensor Stack (#link("https://tensor4all.org/tenferro-benchmark/")[tenferro-benchmark])*: CPU & CUDA comparisons vs. PyTorch and JAX, keyed by commit × host.\
    • *ISA & Stack Gates*: CI disassembly blocks leaked AVX-512 (`zmm`) in AVX2 kernels; #link("https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/single-version-check.md")[single-version-check] prevents split view/exec types.\
    • *Oracle Testing*: Shape/finiteness-only asserts banned; verified vs. LAPACK 3.12, SciPy 1.16.3, `mpmath`, Arb/MPFR, and Julia FFTW.
  ],
  block(width: 100%, fill: rgb("#f8fafc"), stroke: 0.8pt + rgb("#cbd5e1"), radius: 4pt, inset: (x: 8pt, y: 6pt))[
    #text(size: 8.8pt, weight: "bold", fill: teal)[Active Downstream Consumers]
    #v(2.5pt)
    #set text(size: 7.9pt, fill: rgb("#334155"))
    • *Tensor Networks*: #link("https://github.com/tensor4all/tensor4all-rs")[tensor4all-rs] & #link("https://github.com/tensor4all/Tensor4all.jl")[Tensor4all.jl] dogfood `tenferro-rs`; #link("https://github.com/Ryo-wtnb11/symtn-rs")[symtn-rs] builds symmetric (QN) tensor networks on `tenferro` & `cpueinsum`.\
    • *Variational Monte Carlo*: #link("https://github.com/AtelierArith/mvmc-rs")[mvmc-rs] uses `tenferro-rs` for SR contractions, Cholesky, & batched measurements (1.1–2.6× faster 1T than C `mVMC`, matching to `1e-8`).\
    • *Ab-Initio Electronic Structure*: `sphaira-rs` drives `rsmpi-rt`, `pencil-rs`, and the MPI Hermitian eigensolver.\
    • *Quantum Circuits & Prototypes*: External Rust quantum circuit simulators depend on `tenferro-rs`; an earlier Lattice QCD prototype (`latticeqcd-rs`, now dormant) validated `ExtensionOp` AD.
  ],
)

#sec_head("6", "2027 Strategic Roadmap (See Appendix B on Page 3 for Diagram)")

#grid(
  columns: (1fr, 1fr),
  gutter: 7pt,
  block(width: 100%, fill: rgb("#f2f6fa"), stroke: 0.8pt + rgb("#b8c7d9"), radius: 4pt, inset: (x: 8pt, y: 6pt))[
    #text(size: 8.8pt, weight: "bold", fill: navy)[H1 2027 — Releases & Multi-Vendor Hardware]
    #v(2.5pt)
    #set text(size: 7.9pt, fill: rgb("#334155"))
    • *Software Paper (Mar 2027)*: Submit #link("https://github.com/tensor4all/tenferro-paper")[tenferro-paper] and publish initial #link("https://github.com/tensor4all/tenferro-sci-rs")[tenferro-sci-rs] crates.\
    • *`pencil-rs 0.1.0`*: Finish `E1`–`E2` FFT deduplication, scalar narrowing (`S1`), and parallel `hdf5-rt` (`F2`).\
    • *Multi-Vendor GPU*: Complete #link("https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/metal-backend.md")[Apple Metal] (MPS + MSL), additive single-binary #link("https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/rocm-backend.md")[CUDA + ROCm], and zero-copy foreign CUDA DLPack borrowing (#link("https://github.com/tensor4all/tenferro-rs/issues/2815")[\#2815]).\
    • *NUMA & `colmat-next`*: Roll out #link("https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/numa-workspace-v1.md")[NUMA Workspace v1] and #link("https://github.com/tensor4all/colmat-next-rs")[colmat-next-rs] (`Df64` & probe calibration).
  ],
  block(width: 100%, fill: rgb("#f4f8f8"), stroke: 0.8pt + rgb("#b8d0d2"), radius: 4pt, inset: (x: 8pt, y: 6pt))[
    #text(size: 8.8pt, weight: "bold", fill: teal)[H2 2027+ — Scientific ML & Distributed Linalg]
    #v(2.5pt)
    #set text(size: 7.9pt, fill: rgb("#334155"))
    • *Coarse-Grained AD Seam*: Register handwritten CPU/CUDA physics kernels as Level 1 (`VJP`) / Level 2 (`linearize + transpose`) differentiable ops.\
    • *Physics Factorizations*: Three-layer (`colmat` → `tlinalg` → `tenferro-linalg`) *Pfaffian / skew-`LTL`* and non-standard (`QL`, `RQ`, `UL`, `polar`) decompositions.\
    • *Cross-Domain Pilots*: Exact phonon force constants (`fc2`/`fc3`) via `llmlip.rs` + `phonopy`; 3rd-order QMC local-energy AD (`jQMC`).\
    • *Distributed Eigensolver*: First BSD-clean, bitwise-reproducible #link("https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/distributed-eigensolver.md")[MPI Hermitian eigensolver] on `pencil-rs` + `colmat-rs`.
  ],
)

#v(4pt)
#block(width: 100%, fill: rgb("#f4f6f8"), stroke: 0.5pt + rgb("#e2e8f0"), radius: 3pt, inset: (x: 8pt, y: 5pt))[
  #set text(size: 7.8pt, fill: rgb("#475569"))
  *Quick Links:*
  #h(3pt)
  #link("https://tensor4all.org/tensor4all-meta/stack/users.html")[TN User Guide] ·
  #link("https://tensor4all.org/tensor4all-meta/stack/backend.html")[Backend Dev Guide] ·
  #link("https://github.com/tensor4all/tensor4all-meta/blob/main/docs/why_pure_rust.md")[Why Pure Rust] ·
  #link("https://github.com/tensor4all/tenferro-examples")[tenferro-examples] ·
  #link("https://matrix.to/#/#tensor4all:matrix.org")[Matrix Community]
  #h(6pt) | #h(4pt) *Appendix (Page 3):* `pencil-rs` & 2027 Convergence Diagrams
]

// ============================================================================
// PAGE 3 (APPENDIX / SUPPLEMENTARY): PENCIL-RS & 2027 CONVERGENCE
// ============================================================================
#pagebreak()

#block(width: 100%, below: 4pt)[
  #text(size: 7.9pt, weight: "bold", fill: rgb("#64748b"))[SUPPLEMENTARY APPENDIX · ARCHITECTURE DEEP DIVES]
]

#sec_head("A", "pencil-rs: MPI-Distributed Layer & Distributed colmat Roadmap", accent: teal)

#figure(
  image("figures/20261222/fig2_pencil.svg", width: 100%),
)
#v(2pt)

#grid(
  columns: (1fr, 1fr, 1fr),
  gutter: 7pt,
  block(width: 100%, fill: rgb("#f4f8f8"), stroke: 0.8pt + rgb("#b8d0d2"), radius: 4pt, inset: 6.5pt)[
    #text(size: 8.2pt, weight: "bold", fill: teal)[Role & Collective Contracts] \
    #v(1.5pt)
    #text(size: 7.7pt, fill: rgb("#334155"))[
      • Adopted Nov 2026; sits *above* `tenferro-rs`.\
      • Column-major v4 & `rsmpi-rt` 0.9 complete.\
      • Preflight rank checks prevent hangs; 6 required CI lanes (incl. OpenMPI 4).
    ]
  ],
  block(width: 100%, fill: rgb("#faf8f5"), stroke: 0.8pt + rgb("#d6cbbd"), radius: 4pt, inset: 6.5pt)[
    #text(size: 8.2pt, weight: "bold", fill: bronze)[Staged Consolidation (E0 → 0.1.0)] \
    #v(1.5pt)
    #text(size: 7.7pt, fill: rgb("#334155"))[
      • `E0` landed unified `MpiFftPlan` on `tenferro-fft`.\
      • `E1`–`E2` retire \~17k LoC of duplicate FFTs.\
      • Gated at `0` steady local allocs & `≤1.05×` `T0` time via #link("https://github.com/tensor4all/pencil-benchmark")[pencil-benchmark].
    ]
  ],
  block(width: 100%, fill: rgb("#f2f6fa"), stroke: 0.8pt + rgb("#b8c7d9"), radius: 4pt, inset: 6.5pt)[
    #text(size: 8.2pt, weight: "bold", fill: navy)[Next: Distributed colmat] \
    #v(1.5pt)
    #text(size: 7.7pt, fill: rgb("#334155"))[
      • Generalize pencils → block-cyclic tiles.\
      • First target: Rust's first *MPI Hermitian eigensolver* (#link("https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/distributed-eigensolver.md")[design]) for `sphaira-rs`.\
      • Bitwise rank-fixed determinism.
    ]
  ],
)

#v(4pt)
#sec_head("B", "2027 Platform Convergence: Scientific ML & HPC Substrate", accent: navy)

#figure(
  image("figures/20261222/fig3_roadmap.svg", width: 100%),
)
