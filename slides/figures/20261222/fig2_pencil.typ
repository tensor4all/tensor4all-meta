#import "@preview/cetz:0.3.4"

#set page(width: auto, height: auto, margin: 6pt, fill: white)
#set text(font: ("Helvetica Neue", "Arial", "Hiragino Sans"), fill: rgb("#1e293b"))

#cetz.canvas(length: 1cm, {
  import cetz.draw: *

  let navy = rgb("#1e3a5f")
  let teal = rgb("#2c5f63")
  let bronze = rgb("#7c5e3b")
  let charcoal = rgb("#334155")
  let gap = 0.10

  let lx = 0.0
  let lw = 12.8
  let rx = 13.7
  let rw = 8.9
  let total_h = 9.8

  // Left outer frame
  rect((lx, 0.0), (lx + lw, total_h), radius: 5pt, fill: rgb("#f4f8f8"), stroke: 1.2pt + teal)
  content((lx + lw / 2, total_h - 0.48), align(center, box(width: (lw - 0.4) * 1cm, text(size: 9.6pt, weight: "bold", fill: teal)[pencil-rs: Distributed Memory Layer (Adopted Nov 2026)])))
  content((lx + lw / 2, total_h - 0.96), align(center, box(width: (lw - 0.4) * 1cm, text(size: 7.6pt, fill: rgb("#475569"))[Column-Major v4 Contract · Collective Preflight · Staged Consolidation onto tenferro])))

  let card(x, y, w, h, title, l1, l2, accent: rgb("#1e3a5f"), bd: rgb("#cbd5e1"), bg: white) = {
    rect((x, y), (x + w, y + h), radius: 3.5pt, fill: bg, stroke: 0.95pt + bd)
    content((x + w / 2, y + h * 0.75), align(center, box(width: (w - 0.22) * 1cm, text(size: 8.8pt, weight: "bold", fill: accent)[#title])))
    content((x + w / 2, y + h * 0.45), align(center, box(width: (w - 0.22) * 1cm, text(size: 7.4pt, fill: rgb("#334155"))[#l1])))
    content((x + w / 2, y + h * 0.19), align(center, box(width: (w - 0.22) * 1cm, text(size: 7.2pt, fill: rgb("#64748b"))[#l2])))
  }

  let cy_top = 5.95
  let ch = 2.35
  card(0.32, cy_top, 3.88, ch, "pencil-array", "Pencil & ManyPencil views", "Alltoallv & P2P transposes", accent: teal, bd: rgb("#b8d0d2"))
  card(4.46, cy_top, 3.88, ch, "pencil-fft", "Unified MpiFftPlan (C2C/R2C)", "C2R, R2R (DCT/DST) & DHT", accent: teal, bd: rgb("#b8d0d2"))
  card(8.60, cy_top, 3.88, ch, "pencil-io", "MPI-IO & v4 Parallel HDF5", "Collective preflight checks", accent: teal, bd: rgb("#b8d0d2"))

  let by = 4.00
  let bh_mid = 1.25
  rect((0.32, by), (12.48, by + bh_mid), radius: 3.5pt, fill: rgb("#faf8f5"), stroke: 0.95pt + rgb("#d6cbbd"))
  content((6.40, by + 0.85), align(center, box(width: 11.8cm, text(size: 8.3pt, weight: "bold", fill: bronze)[Staged Deduplication Gate (T0 Baseline Tagged · Tracked by pencil-benchmark)])))
  content((6.40, by + 0.36), align(center, box(width: 11.8cm, text(size: 7.4pt, fill: rgb("#475569"))[Retires \~17k LoC of legacy FFTs (E0 → E2) · 0 steady-state local allocs & ≤1.05× T0 wall time])))

  let cy_bot = 0.38
  let bh = 2.90
  card(0.32, cy_bot, 5.86, bh, "tenferro-rs (Local Node Engine)", "tenferro-fft: rank-3 folded 1-axis C2C & R2R", "tenferro-tensor · tenferro-cpu · tenferro-hdf5", accent: navy, bd: rgb("#b8c7d9"), bg: rgb("#f2f6fa"))
  card(6.62, cy_bot, 5.86, bh, "Runtime-Loaded Native Runtimes", "rsmpi-rt 0.9: dlopen MPI (OpenMPI / MPICH)", "hdf5-rt (parallel mpio) · tenferro-fft/fftw", accent: charcoal, bd: rgb("#cbd5e1"), bg: rgb("#f8fafc"))

  let a_teal = (stroke: 1.1pt + teal, mark: (end: ">", fill: teal, scale: 0.82))
  for cx in (2.26, 6.40, 10.54) {
    line((cx, cy_top - gap), (cx, by + bh_mid + gap), ..a_teal)
  }
  line((3.25, by - gap), (3.25, cy_bot + bh + gap), stroke: 1.1pt + navy, mark: (end: ">", fill: navy, scale: 0.82))
  line((9.55, by - gap), (9.55, cy_bot + bh + gap), stroke: 1.1pt + charcoal, mark: (end: ">", fill: charcoal, scale: 0.82))

  // Right outer frame
  rect((rx, 0.0), (rx + rw, total_h), radius: 5pt, fill: rgb("#f2f6fa"), stroke: 1.2pt + navy)
  content((rx + rw / 2, total_h - 0.48), align(center, box(width: (rw - 0.4) * 1cm, text(size: 9.6pt, weight: "bold", fill: navy)[Multi-Node Dense Linalg Roadmap])))
  content((rx + rw / 2, total_h - 0.96), align(center, box(width: (rw - 0.4) * 1cm, text(size: 7.6pt, fill: rgb("#475569"))[Beyond Pencils → Distributed colmat for Ab-Initio HPC])))

  let rcx = rx + 0.35
  let rcw = rw - 0.70

  card(rcx, 6.40, rcw, 1.90, "1. Generalized PartitionSpec Layouts", "Extend pencil-array to 2D block & block-cyclic tiles", "COSTA-style redistribution between arbitrary layouts", accent: navy, bd: rgb("#b8c7d9"))
  card(rcx, 3.92, rcw, 1.90, "2. Distributed Hermitian Eigensolver", "BSD-clean design (DLA-Future / ScaLAPACK reference)", "Ordered reductions for bitwise rank-fixed determinism", accent: navy, bd: rgb("#b8c7d9"))
  card(rcx, 1.44, rcw, 1.90, "3. Hybrid Intra-Rank Execution", "Each MPI rank runs colmat-rs on its own threadteam", "Zero global pool contention; tested via SimComm & MpiComm", accent: teal, bd: rgb("#b8d0d2"), bg: rgb("#f4f8f8"))

  rect((rcx, 0.38), (rcx + rcw, 0.98), radius: 3.5pt, fill: rgb("#f8fafc"), stroke: 0.95pt + rgb("#94a3b8"))
  content((rcx + rcw / 2, 0.68), text(size: 8.0pt, weight: "bold", fill: charcoal)[First Target User: sphaira-rs (Ab-Initio SCF)])

  let a_navy = (stroke: 1.1pt + navy, mark: (end: ">", fill: navy, scale: 0.82))
  line((rcx + rcw / 2, 6.40 - gap), (rcx + rcw / 2, 5.82 + gap), ..a_navy)
  line((rcx + rcw / 2, 3.92 - gap), (rcx + rcw / 2, 3.34 + gap), ..a_navy)
  line((rcx + rcw / 2, 1.44 - gap), (rcx + rcw / 2, 0.98 + gap), stroke: 1.1pt + charcoal, mark: (end: ">", fill: charcoal, scale: 0.8))

  line((lx + lw + gap, 7.35), (rx - gap, 7.35), stroke: (paint: navy, thickness: 1.3pt, dash: "dashed"), mark: (end: ">", fill: navy, scale: 0.95))
})
