#import "@preview/cetz:0.3.4"

#set page(width: auto, height: auto, margin: 5pt, fill: white)
#set text(font: ("Helvetica Neue", "Arial", "Hiragino Sans"), fill: rgb("#1e293b"))

#cetz.canvas(length: 1cm, {
  import cetz.draw: *

  // Restrained Office Palette
  let navy = rgb("#1e3a5f")
  let steel = rgb("#4a6fa5")
  let teal = rgb("#2c5f63")
  let bronze = rgb("#8c6d46")
  let slate = rgb("#64748b")
  let light_slate = rgb("#cbd5e1")

  // LEFT PANEL: 24-Month Org-Wide Merged PRs
  let data = (
    ("25-01", 5), ("25-02", 3), ("25-03", 6), ("25-04", 13),
    ("25-05", 5), ("25-06", 10), ("25-07", 1), ("25-08", 3),
    ("25-09", 14), ("25-10", 2), ("25-11", 47), ("25-12", 18),
    ("26-01", 200), ("26-02", 281), ("26-03", 263), ("26-04", 201),
    ("26-05", 142), ("26-06", 120), ("26-07", 249), ("26-08", 199),
    ("26-09", 233), ("26-10", 1164), ("26-11", 1699), ("26-12", 1399),
  )

  let origin_x = 1.10
  let origin_y = 0.80
  let chart_w = 12.2
  let chart_h = 4.55
  let max_val = 1900.0
  let n = data.len()
  let slot_w = chart_w / n
  let bar_w = slot_w * 0.70

  content((origin_x, origin_y + chart_h + 0.35), anchor: "west", text(size: 8.4pt, weight: "bold", fill: navy)[Monthly Public Merged PRs (2025–2026)])

  for yv in (0, 500, 1000, 1500) {
    let yy = origin_y + (yv / max_val) * chart_h
    line((origin_x, yy), (origin_x + chart_w, yy), stroke: if yv == 0 { 0.85pt + rgb("#475569") } else { (paint: rgb("#e2e8f0"), thickness: 0.6pt, dash: "dashed") })
    let lbl = if yv == 1500 { "1.5k" } else if yv == 1000 { "1.0k" } else { str(yv) }
    content((origin_x - 0.14, yy), anchor: "east", text(size: 7.0pt, fill: slate)[#lbl])
  }

  let div_x = origin_x + 12 * slot_w
  line((div_x, origin_y), (div_x, origin_y + chart_h + 0.05), stroke: (paint: rgb("#94a3b8"), thickness: 0.8pt, dash: "dotted"))

  content((origin_x + 6 * slot_w, origin_y - 0.58), text(size: 7.3pt, weight: "bold", fill: slate)[2025 (127 PRs)])
  content((origin_x + 18 * slot_w, origin_y - 0.58), text(size: 7.3pt, weight: "bold", fill: navy)[2026 YTD: 6,150 PRs (48× YoY)])

  for (i, pair) in data.enumerate() {
    let (label, val) = pair
    let cx = origin_x + (i + 0.5) * slot_w
    let bh = calc.max((val / max_val) * chart_h, 0.05)

    let col = if i < 12 {
      rgb("#94a3b8")
    } else if i < 21 {
      steel
    } else if i < 23 {
      navy
    } else {
      teal
    }

    rect((cx - bar_w / 2, origin_y), (cx + bar_w / 2, origin_y + bh), radius: (north: 1.2pt), fill: col, stroke: none)

    let m_txt = label.slice(3)
    if calc.rem(i, 3) == 0 or i >= 21 {
      content((cx, origin_y - 0.22), text(size: 6.5pt, fill: slate)[#m_txt])
    }

    if i >= 21 {
      let v_txt = if val == 1699 { "1,699" } else if val == 1399 { "1,399*" } else { "1,164" }
      content((cx, origin_y + bh + 0.20), text(size: 6.4pt, weight: "bold", fill: col)[#v_txt])
    } else if i == 13 {
      content((cx, origin_y + bh + 0.18), text(size: 6.2pt, fill: rgb("#334155"))[281])
    } else if i == 18 {
      content((cx, origin_y + bh + 0.18), text(size: 6.2pt, fill: rgb("#334155"))[249])
    }
  }

  let bx = origin_x + 0.20
  let by = origin_y + 2.35
  rect((bx, by), (bx + 8.35, by + 1.98), radius: 3pt, fill: rgb("#f8fafc"), stroke: 0.75pt + light_slate)
  content((bx + 0.24, by + 1.62), anchor: "west", text(size: 7.4pt, weight: "bold", fill: navy)[• 2026 YTD: 6,150 public PRs (6,219 incl. private)])
  content((bx + 0.24, by + 1.12), anchor: "west", text(size: 7.4pt, fill: rgb("#334155"))[• Q4 Surge: 4,262 PRs in Oct–Dec (peak 1,699)])
  content((bx + 0.24, by + 0.66), anchor: "west", text(size: 7.1pt, fill: rgb("#475569"))[• Q1–Q3: 120–281 PRs/mo (Rust stack build-out)])
  content((bx + 0.24, by + 0.24), anchor: "west", text(size: 6.8pt, fill: teal)[\*Dec 2026 is partial (Dec 1–22; 22 of 31 days).])

  // RIGHT PANEL: Dec 2026 Merged PRs by Repository
  let rx = 14.15
  let r_label_w = 3.05
  let r_bar_x = rx + r_label_w
  let r_bar_max_w = 4.15
  let r_max_val = 290.0

  line((13.70, origin_y - 0.45), (13.70, origin_y + chart_h + 0.45), stroke: 0.6pt + light_slate)

  content((rx, origin_y + chart_h + 0.35), anchor: "west", text(size: 8.4pt, weight: "bold", fill: navy)[Dec 2026 by Repo (1,399\* total)])

  let repos = (
    ("tenferro-rs", 271, navy),
    ("tensor4all-rs", 164, steel),
    ("colmat-benchmark", 107, bronze),
    ("pencil-rs", 94, teal),
    ("tenferro-sci-rs", 88, steel),
    ("tenferro-benchmark", 88, bronze),
    ("colmat-rs", 85, navy),
    ("rsmpi-rt", 69, teal),
    ("campaign-toolkit", 64, bronze),
    ("tcontract-rs", 37, slate),
    ("strided-rs", 34, slate),
    ("Other 25+ repos", 298, rgb("#94a3b8")),
  )

  let nr = repos.len()
  let row_step = chart_h / nr
  let hbar_h = row_step * 0.62

  for (idx, item) in repos.enumerate() {
    let (rname, rcnt, rcol) = item
    let cy = origin_y + chart_h - (idx + 0.5) * row_step
    let bw = calc.min((rcnt / r_max_val), 1.0) * r_bar_max_w

    let is_other = idx == nr - 1
    content((r_bar_x - 0.14, cy), anchor: "east", text(size: 6.9pt, weight: if idx < 2 { "bold" } else { "regular" }, fill: if is_other { slate } else { rgb("#1e293b") })[#rname])

    rect((r_bar_x, cy - hbar_h / 2), (r_bar_x + bw, cy + hbar_h / 2), radius: (east: 1.2pt), fill: rcol, stroke: none)
    content((r_bar_x + bw + 0.12, cy), anchor: "west", text(size: 6.8pt, weight: "bold", fill: rcol)[#str(rcnt)])
  }

  let leg_y = origin_y - 0.42
  let leg_item(lx, col, txt) = {
    rect((lx, leg_y - 0.09), (lx + 0.20, leg_y + 0.09), radius: 1pt, fill: col, stroke: none)
    content((lx + 0.28, leg_y), anchor: "west", text(size: 6.6pt, fill: slate)[#txt])
  }
  leg_item(rx, navy, "Core")
  leg_item(rx + 1.30, steel, "Algo/Sci")
  leg_item(rx + 3.05, teal, "MPI")
  leg_item(rx + 4.25, bronze, "Bench/Tools")
})
