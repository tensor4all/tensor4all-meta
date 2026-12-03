#!/usr/bin/env python3
"""Generate the SVG figures for numa-memory-explainer.md.

Usage (from the repository root):

    python3 docs/design/figures/make_numa_figures.py

Writes one SVG per figure next to this script. Standard library only; reuses
the drawing helpers of make_figures.py. Edit and rerun; commit the script and
the SVGs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import STYLES, Figure, raw  # noqa: E402

GREEN = STYLES["green"]
PURPLE = STYLES["purple"]
AMBER = STYLES["amber"]


def cores(f, x0, y, n, step, style, labels=None):
    fill, stroke, text = style
    for i in range(n):
        cx = x0 + i * step
        raw(f, f'<circle cx="{cx}" cy="{y}" r="14" fill="{stroke}" '
               f'fill-opacity="0.85"/>')
        if labels:
            f.text(cx, y + 4, labels[i], size=11, weight=600, color="#FFFFFF")


def scratch_marks(f, x0, y, n, step, style):
    fill, stroke, _ = style
    for i in range(n):
        cx = x0 + i * step
        raw(f, f'<rect x="{cx - 12}" y="{y}" width="24" height="14" rx="3" '
               f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')


def first_touch():
    f = Figure(900, 370)
    f.box(30, 20, 840, 62, lines=[
        "1. malloc(n) returns an address. No physical page exists yet.",
        "2. The first write to a page places it in the DRAM of the writing "
        "core's node. It stays there.",
    ], style="plain")

    f.box(30, 110, 380, 215, "NUMA node 0", style="green", title_at="top")
    f.box(490, 110, 380, 215, "NUMA node 1", style="purple", title_at="top")
    cores(f, 80, 165, 6, 50, GREEN)
    cores(f, 540, 165, 6, 50, PURPLE)
    f.box(50, 210, 340, 100, "DRAM", ["memory controller of node 0"],
          style="plain", title_at="top", r=8)
    f.box(510, 210, 340, 100, "DRAM", ["memory controller of node 1"],
          style="plain", title_at="top", r=8)

    raw(f, '<rect x="770" y="272" width="64" height="28" rx="4" '
           'fill="#FBEAE6" stroke="#C0563F" stroke-width="1.2"/>')
    f.text(802, 291, "page P", size=12, weight=600, color="#8A2E1C")

    f.arrow([(790, 180), (806, 270)], label="first write",
            label_at=(838, 196))
    f.arrow([(330, 180), (450, 180), (450, 286), (768, 286)], dashed=True,
            label="later read from node 0: remote", label_at=(610, 286))
    f.text(450, 352, "a remote access crosses the socket interconnect: "
           "lower bandwidth, higher latency", size=12.5, color="#4A4844")
    f.save("numa_first_touch.svg")


def owners():
    f = Figure(900, 345)
    f.box(30, 20, 270, 265, "Tensors", [
        "inputs and outputs", "",
        "owner: the caller or", "the engine (BufferPool)", "",
        "size: any", "lives across calls",
    ], style="neutral", title_at="top")
    f.box(315, 20, 270, 265, "Shared work memory", [
        "one per running invocation", "",
        "owner: the numerical driver", "(colmat-next driver,",
        "tcontract TeamLease)", "",
        "e.g. eigh work matrix,", "packed B panel", "",
        "size: up to O(n²)", "not in the Team budget",
    ], style="amber", title_at="top")
    f.box(600, 20, 270, 265, "Member scratch", [
        "one per participant", "",
        "owner: threadteam Team", "",
        "e.g. packed A, accumulator", "tile, row-major staging", "",
        "size: about L2 per member", "allocated by the member", "",
        "100 MiB cap per Team",
    ], style="green", title_at="top")
    f.box(30, 297, 840, 40, lines=[
        "All three are lent to the kernels for one call. "
        "Nothing is allocated inside the numerical loop.",
    ], style="plain")
    f.save("numa_owners.svg")


def member_scratch():
    f = Figure(900, 480)
    f.box(30, 20, 540, 380, "Team (threadteam)", style="green",
          title_at="top")
    for row, (y, node) in enumerate([(60, 0), (220, 1)]):
        f.box(50, y, 500, 140, f"node {node} arena", style="plain",
              title_at="top", r=8)
        for i in range(4):
            f.box(70 + i * 118, y + 42, 104, 80, f"slot {i}",
                  ["grow-only", "buffer"], style="plain", r=6)
    f.text(300, 385, "cap 100 MiB retained per Team  ·  clear()  ·  "
           "retained bytes", size=12.5, color="#1F5A3F")

    f.box(620, 60, 250, 140, "node 0 cores", style="neutral",
          title_at="top", r=8)
    cores(f, 665, 140, 4, 54, GREEN, ["m0", "m1", "m2", "m3"])
    f.box(620, 220, 250, 140, "node 1 cores", style="neutral",
          title_at="top", r=8)
    cores(f, 665, 300, 4, 54, PURPLE, ["m4", "m5", "m6", "m7"])

    f.arrow([(618, 140), (553, 140)])
    f.arrow([(618, 300), (553, 300)])

    f.box(30, 415, 840, 52, lines=[
        "Each member allocates and first-writes its own slot, on its own "
        "thread, after it is pinned.",
        "The leader never allocates for the workers: malloc may return "
        "pages already touched on the leader's node.",
    ], style="amber")
    f.save("numa_member_scratch.svg")


def call_timeline():
    f = Figure(900, 330)
    xs = [120, 315, 510, 705]
    w, h = 170, 90
    rows = [
        (30, "first call", [
            ("plan", ["sizes: shared", "and per_member"], "plain"),
            ("reserve", ["driver: shared", "Team: member cap"], "plain"),
            ("fork", ["members grow", "their slots, write"], "amber"),
            ("compute", ["numerical loop,", "no allocation"], "green"),
        ]),
        (150, "warm call", [
            ("plan", ["same sizes"], "plain"),
            ("entry check", ["against reservation", "metadata, no extra",
                             "dispatch"], "plain"),
            ("fork", ["slots reused,", "0 allocations"], "amber"),
            ("compute", ["numerical loop,", "no allocation"], "green"),
        ]),
    ]
    for y, label, steps in rows:
        f.text(20, y + h / 2 + 5, label, size=13, weight=600,
               anchor="start")
        for x, (title, lines, style) in zip(xs, steps):
            f.box(x, y, w, h, title, lines, style=style, r=8)
        for a, b in zip(xs, xs[1:]):
            f.arrow([(a + w + 2, y + h / 2), (b - 2, y + h / 2)])
    f.box(120, 268, 755, 44, lines=[
        "Not enough scratch, or placement differs from the reservation: "
        "error before any output is written.",
    ], style="red")
    f.save("numa_call_timeline.svg")


def shared_ab():
    f = Figure(900, 385)
    f.box(20, 20, 420, 350, "A: the team stays on one node",
          style="neutral", title_at="top")
    f.box(40, 60, 380, 290, "node 0", style="green", title_at="top", r=8)
    cores(f, 90, 120, 6, 56, GREEN)
    scratch_marks(f, 90, 145, 6, 56, GREEN)
    f.text(230, 185, "member scratch, one per member", size=12,
           color="#1F5A3F")
    f.box(70, 210, 320, 115, "shared work matrix",
          ["owned by the driver", "local by construction"],
          style="amber", r=8)

    f.box(460, 20, 420, 350, "B: one team spans nodes", style="neutral",
          title_at="top")
    f.box(475, 60, 190, 185, "node 0", style="green", title_at="top", r=8)
    f.box(675, 60, 190, 185, "node 1", style="purple", title_at="top",
          r=8)
    cores(f, 515, 120, 3, 55, GREEN)
    cores(f, 715, 120, 3, 55, PURPLE)
    scratch_marks(f, 515, 145, 3, 55, GREEN)
    scratch_marks(f, 715, 145, 3, 55, PURPLE)
    f.text(570, 195, "local scratch", size=12, color="#1F5A3F")
    f.text(770, 195, "local scratch", size=12, color="#3A2F9A")
    f.box(475, 262, 390, 95, "shared work matrix",
          ["no single right node:", "pages interleaved (initial recipe)"],
          style="amber", title_at="top", r=8)
    for i in range(12):
        fill, stroke, _ = GREEN if i % 2 == 0 else PURPLE
        raw(f, f'<rect x="{500 + i * 28}" y="336" width="26" height="12" '
               f'fill="{stroke}" fill-opacity="0.7"/>')
    f.save("numa_shared_ab.svg")


if __name__ == "__main__":
    first_touch()
    owners()
    member_scratch()
    call_timeline()
    shared_ab()
