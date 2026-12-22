#import "@preview/cetz:0.3.4"

#set page(width: auto, height: auto, margin: 6pt, fill: white)
#set text(font: ("Helvetica Neue", "Arial", "Hiragino Sans"), fill: rgb("#1e293b"))

#cetz.canvas(length: 1cm, {
  import cetz.draw: *

  let navy = rgb("#1e3a5f")
  let steel = rgb("#3b5978")
  let teal = rgb("#2c5f63")
  let bronze = rgb("#7c5e3b")
  let charcoal = rgb("#334155")

  let total_w = 21.6
  let gap = 0.09

  let dom_y = 6.65
  let dom_h = 2.40
  let dom_w = 5.16
  let dom_step = 5.48

  let draw_dom(i, title, sub1, sub2, col, bg, bd) = {
    let x = i * dom_step
    rect((x, dom_y), (x + dom_w, dom_y + dom_h), radius: 4pt, fill: bg, stroke: 1.05pt + bd)
    content((x + dom_w / 2, dom_y + 1.92), align(center, box(width: (dom_w - 0.22) * 1cm, text(size: 8.7pt, weight: "bold", fill: col)[#title])))
    content((x + dom_w / 2, dom_y + 1.22), align(center, box(width: (dom_w - 0.22) * 1cm, text(size: 7.4pt, fill: rgb("#334155"))[#sub1])))
    content((x + dom_w / 2, dom_y + 0.54), align(center, box(width: (dom_w - 0.22) * 1cm, text(size: 7.2pt, fill: rgb("#64748b"))[#sub2])))
  }

  draw_dom(0, "Tensor Networks & QTT", "tensor4all-rs · symtn-rs", "Differentiable SVD/QR & GPU TreeTN", teal, rgb("#f4f8f8"), rgb("#b8d0d2"))
  draw_dom(1, "Scientific ML & Potentials", "llmlip.rs · Neural Quantum States", "Nested JVP/VJP → exact fc2, fc3", navy, rgb("#f2f6fa"), rgb("#b8c7d9"))
  draw_dom(2, "Quantum Monte Carlo", "mvmc-rs · jQMC (VMC / DMC)", "Batched Pfaffians & 3rd-order QMC AD", bronze, rgb("#faf8f5"), rgb("#d6cbbd"))
  draw_dom(3, "Ab-Initio & Distributed HPC", "sphaira-rs · pencil-rs", "Distributed FFTs & MPI eigensolvers", steel, rgb("#f8fafc"), rgb("#cbd5e1"))

  let seam_y = 3.68
  let seam_h = 2.22
  rect((0.0, seam_y), (total_w, seam_y + seam_h), radius: 4pt, fill: rgb("#f2f6fa"), stroke: 1.2pt + navy)
  content((total_w / 2, seam_y + 1.80), text(size: 9.4pt, weight: "bold", fill: navy)[Coarse-Grained Differentiable Operation Seam (Amortizing Tape Dispatch ≥ 100 µs / op)])

  rect((0.35, seam_y + 0.22), (10.55, seam_y + 1.38), radius: 3.5pt, fill: white, stroke: 0.95pt + rgb("#b8c7d9"))
  content((5.45, seam_y + 0.98), align(center, box(width: 9.8cm, text(size: 8.4pt, weight: "bold", fill: navy)[Level 1 Registration: Opaque Forward + Custom VJP])))
  content((5.45, seam_y + 0.48), align(center, box(width: 9.8cm, text(size: 7.3pt, fill: rgb("#475569"))[Wraps handwritten CPU/CUDA kernels in lines for 1st-order forces & drifts])))

  rect((11.05, seam_y + 0.22), (21.25, seam_y + 1.38), radius: 3.5pt, fill: white, stroke: 0.95pt + rgb("#b8d0d2"))
  content((16.15, seam_y + 0.98), align(center, box(width: 9.8cm, text(size: 8.4pt, weight: "bold", fill: teal)[Level 2 Registration: Linearize (JVP) + Transpose Rules])))
  content((16.15, seam_y + 0.48), align(center, box(width: 9.8cm, text(size: 7.3pt, fill: rgb("#475569"))[Closes to arbitrary orders (HVP, fc2–fc4, QMC local energy, implicit solvers)])))

  let bot_y = 0.0
  let bot_h = 2.92
  rect((0.0, bot_y), (total_w, bot_y + bot_h), radius: 4pt, fill: rgb("#f8fafc"), stroke: 1.1pt + charcoal)
  content((total_w / 2, bot_y + 2.50), text(size: 9.4pt, weight: "bold", fill: rgb("#1e293b"))[2027 Core Engineering Pillars (fp64 & Complex64 First · Single-Node & MPI-Hybrid HPC)])

  let pw = 5.02
  let pstep = 5.30
  let pcard(i, title, sub1, sub2, accent) = {
    let x = 0.34 + i * pstep
    rect((x, bot_y + 0.24), (x + pw, bot_y + 2.10), radius: 3.5pt, fill: white, stroke: 0.9pt + rgb("#cbd5e1"))
    content((x + pw / 2, bot_y + 1.68), align(center, box(width: (pw - 0.22) * 1cm, text(size: 8.3pt, weight: "bold", fill: accent)[#title])))
    content((x + pw / 2, bot_y + 1.10), align(center, box(width: (pw - 0.22) * 1cm, text(size: 7.3pt, fill: rgb("#334155"))[#sub1])))
    content((x + pw / 2, bot_y + 0.54), align(center, box(width: (pw - 0.22) * 1cm, text(size: 7.1pt, fill: rgb("#64748b"))[#sub2])))
  }

  pcard(0, "New Factorizations & Df64", "Batched Pfaffian & skew-LTL", "QL, RQ, polar & colmat-next Df64", navy)
  pcard(1, "Multi-Vendor Runtime GPU", "Single-binary CUDA + ROCm", "Apple Metal shared domain & DLPack", bronze)
  pcard(2, "NUMA Workspace v1", "Per-node member scratch slots", "L3-domain shared GEMM B-panels", teal)
  pcard(3, "tenferro-sci & Paper (2027)", "Krylov, xsf specials, L-BFGS-B", "pencil-rs 0.1 & software paper", steel)

  let arr = (stroke: 1.1pt + rgb("#475569"), mark: (end: ">", fill: rgb("#475569"), scale: 0.85))
  for i in (0, 1, 2, 3) {
    let cx = i * dom_step + dom_w / 2
    line((cx, dom_y - gap), (cx, seam_y + seam_h + gap), ..arr)
    let bx = 0.34 + i * pstep + pw / 2
    line((bx, seam_y - gap), (bx, bot_y + bot_h + gap), ..arr)
  }
})
