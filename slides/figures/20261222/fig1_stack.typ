#import "@preview/cetz:0.3.4"

#set page(width: auto, height: auto, margin: 6pt, fill: white)
#set text(font: ("Helvetica Neue", "Arial", "Hiragino Sans"), fill: rgb("#1e293b"))

#cetz.canvas(length: 1cm, {
  import cetz.draw: *

  // Restrained Corporate Office Palette
  let navy = rgb("#1e3a5f")
  let steel = rgb("#3b5978")
  let teal = rgb("#2c5f63")
  let bronze = rgb("#7c5e3b")
  let charcoal = rgb("#334155")
  let border_soft = rgb("#cbd5e1")

  let left_x = 0.0
  let main_w = 16.6
  let side_x = 17.5
  let side_w = 5.3
  let gap_y = 0.58
  let arrow_gap = 0.09

  let y_found = 0.0
  let h_found = 2.45
  let y_prov = y_found + h_found + gap_y
  let h_prov = 2.45
  let y_rt = y_prov + h_prov + gap_y
  let h_rt = 2.45
  let y_algo = y_rt + h_rt + gap_y
  let h_algo = 2.52
  let y_app = y_algo + h_algo + gap_y
  let h_app = 2.38
  let top_y = y_app + h_app

  let draw_band(x, y, w, h, fill_col, stroke_col, badge_text) = {
    rect((x, y), (x + w, y + h), radius: 4pt, fill: fill_col, stroke: 1.1pt + stroke_col)
    content(
      (x + 0.30, y + h - 0.36),
      anchor: "west",
      text(size: 9.1pt, weight: "bold", fill: stroke_col)[#badge_text],
    )
  }

  let draw_card(x, y, w, h, title, sub, accent: rgb("#1e293b"), bg: white, bd: rgb("#cbd5e1"), star: false) = {
    rect((x, y), (x + w, y + h), radius: 3.5pt, fill: bg, stroke: 0.9pt + bd)
    let prefix = if star { "★ " } else { "" }
    content(
      (x + w / 2, y + h * 0.65),
      align(center, box(width: (w - 0.16) * 1cm, text(size: 8.8pt, weight: "bold", fill: accent)[#(prefix + title)])),
    )
    content(
      (x + w / 2, y + h * 0.27),
      align(center, box(width: (w - 0.16) * 1cm, text(size: 7.4pt, fill: rgb("#475569"))[#sub])),
    )
  }

  // 1. Foundation band (Cool Neutral)
  draw_band(left_x, y_found, main_w, h_found, rgb("#f4f6f8"), charcoal, "Foundation Substrate (Column-Major Views, Explicit Threading & Dense/Sparse Linalg)")
  draw_card(0.28, y_found + 0.20, 3.95, 1.50, "strided-rs", "StridedView, permute & fusion", accent: charcoal)
  draw_card(4.41, y_found + 0.20, 3.95, 1.50, "threadteam-rs", "Scoped CPU teams & pinning", accent: charcoal)
  draw_card(8.54, y_found + 0.20, 4.45, 1.50, "colmat-rs (v0.34+)", "Pure-Rust linalg (ex t4a-faer)", accent: navy, bg: rgb("#f0f4f8"), bd: navy, star: true)
  draw_card(13.17, y_found + 0.20, 3.15, 1.50, "hostbuf-rs", "Reusable CPU scratch", accent: charcoal)

  // 2. Kernel Providers band (Warm Taupe / Stone)
  draw_band(left_x, y_prov, main_w, h_prov, rgb("#faf8f5"), bronze, "Tensor-Free Kernel Providers (Borrowed Views + Exec Token, Standalone & C ABIs)")
  draw_card(0.28, y_prov + 0.20, 3.08, 1.50, "tcontract-rs", "Strided contraction · TAPP", accent: bronze, bd: rgb("#d6cbbd"))
  draw_card(3.52, y_prov + 0.20, 3.08, 1.50, "cpueinsum-rs", "N-ary einsum & Grouped", accent: bronze, bd: rgb("#d6cbbd"))
  draw_card(6.76, y_prov + 0.20, 3.08, 1.50, "tlinalg-rs", "Batched SVD/QR/LU/eigh", accent: bronze, bd: rgb("#d6cbbd"))
  draw_card(10.00, y_prov + 0.20, 3.08, 1.50, "elem-simd-math", "SLEEF stable-SIMD math", accent: bronze, bd: rgb("#d6cbbd"))
  draw_card(13.24, y_prov + 0.20, 3.08, 1.50, "t4a-gpu-backend", "CUDA/Metal dlopen", accent: bronze, bd: rgb("#d6cbbd"))

  // 3. Tensor Runtime band (Corporate Navy tint)
  draw_band(left_x, y_rt, main_w, h_rt, rgb("#f2f6fa"), navy, "Local Tensor & Autodiff Runtime (CPU / CUDA / Metal / Planned ROCm / Experimental XLA)")
  draw_card(0.28, y_rt + 0.20, 11.45, 1.50, "tenferro-rs (v0.12+)", "Typed & Dynamic Tensors, Eager & Traced AD (VJP/JVP/HVP), Linalg, FFT, Einsum", accent: navy, bd: navy, star: true)
  draw_card(11.95, y_rt + 0.20, 4.37, 1.50, "computegraph-rs", "Traced AD graph IR", accent: steel, bd: rgb("#b8c7d9"))

  // 4. Upper Algorithm & Distributed band (Muted Slate-Teal tint)
  draw_band(left_x, y_algo, main_w, h_algo, rgb("#f3f7f7"), teal, "Domain Algorithms, Scientific Modules & MPI-Distributed Array Layer")
  draw_card(0.28, y_algo + 0.20, 5.25, 1.55, "tensor4all-rs", "TCI2, QTT, TreeTN (DMRG/TDVP)", accent: navy, bd: navy, star: true)
  draw_card(5.73, y_algo + 0.20, 5.20, 1.55, "tenferro-sci-rs", "Krylov, Special (xsf), Optimize", accent: teal, bd: rgb("#b8d0d2"))
  draw_card(11.13, y_algo + 0.20, 5.19, 1.55, "pencil-rs", "MPI PencilArray, MpiFftPlan, I/O", accent: teal, bd: rgb("#b8d0d2"))

  // 5. Frontends & Downstream Research Codes band (Light Slate)
  draw_band(left_x, y_app, main_w, h_app, rgb("#f8fafc"), steel, "Language Frontends & Downstream Scientific Applications")
  draw_card(0.28, y_app + 0.20, 4.95, 1.44, "Tensor4all.jl & Python", "C-API bindings + classic Julia/xfac", accent: steel, bd: border_soft)
  draw_card(5.45, y_app + 0.20, 10.87, 1.44, "Active Research Codes (mvmc-rs, sphaira-rs, symtn-rs, QCS)", "Consume any layer directly (tenferro, pencil-rs, tcontract, or colmat)", accent: steel, bd: border_soft)

  // Side column: Execution & Verification
  rect((side_x, y_found), (side_x + side_w, top_y), radius: 4pt, fill: rgb("#f8fafc"), stroke: 1.1pt + rgb("#475569"))
  content((side_x + side_w / 2, top_y - 0.45), text(size: 9.1pt, weight: "bold", fill: charcoal)[Execution & Verification])
  content((side_x + side_w / 2, top_y - 0.88), text(size: 7.4pt, fill: rgb("#64748b"))[(Zero Global State · Stack Gates)])

  draw_card(side_x + 0.24, top_y - 2.95, side_w - 0.48, 1.62, "hataori-rs", "Serial / Rayon / MPI map & pmap", accent: charcoal)
  draw_card(side_x + 0.24, top_y - 5.05, side_w - 0.48, 1.62, "rsmpi-rt & hdf5-rt", "Runtime dlopen (shared w/ host)", accent: charcoal)
  draw_card(side_x + 0.24, top_y - 7.15, side_w - 0.48, 1.62, "tensor-ad-oracles", "Derivative & Arb/SciPy oracles", accent: charcoal)
  draw_card(side_x + 0.24, top_y - 9.25, side_w - 0.48, 1.62, "campaign-toolkit", "8 commit-keyed *-benchmark repos", accent: charcoal)
  draw_card(side_x + 0.24, y_found + 0.22, side_w - 0.48, 1.62, "tensor4all-meta", "Single-version & ISA audit gates", accent: charcoal)

  let arrow_style = (stroke: 1.1pt + rgb("#475569"), mark: (end: ">", fill: rgb("#475569"), scale: 0.85))
  for cx in (2.90, 8.33, 13.72) {
    line((cx, y_app - arrow_gap), (cx, y_algo + h_algo + arrow_gap), ..arrow_style)
    line((cx, y_algo - arrow_gap), (cx, y_rt + h_rt + arrow_gap), ..arrow_style)
    line((cx, y_rt - arrow_gap), (cx, y_prov + h_prov + arrow_gap), ..arrow_style)
    line((cx, y_prov - arrow_gap), (cx, y_found + h_found + arrow_gap), ..arrow_style)
  }

  let lend_style = (stroke: (paint: rgb("#64748b"), thickness: 1.05pt, dash: "dashed"), mark: (end: ">", fill: rgb("#64748b"), scale: 0.8))
  line((side_x - arrow_gap, y_algo + h_algo * 0.5), (left_x + main_w + arrow_gap, y_algo + h_algo * 0.5), ..lend_style)
  line((side_x - arrow_gap, y_rt + h_rt * 0.5), (left_x + main_w + arrow_gap, y_rt + h_rt * 0.5), ..lend_style)
  line((side_x - arrow_gap, y_prov + h_prov * 0.5), (left_x + main_w + arrow_gap, y_prov + h_prov * 0.5), ..lend_style)
  line((side_x - arrow_gap, y_found + h_found * 0.5), (left_x + main_w + arrow_gap, y_found + h_found * 0.5), ..lend_style)
})
