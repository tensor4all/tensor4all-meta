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
    cols = [
        ("Tensors", "neutral", [
            "inputs and outputs", "",
            "owner: the caller or", "the engine (BufferPool)", "",
            "size: any", "lives across calls",
        ]),
        ("Shared work memory", "amber", [
            "one per invocation", "",
            "owner: the numerical", "driver", "",
            "e.g. eigh work matrix,", "LAPACK WORK", "",
            "size: up to O(n²)", "not in the Team budget",
        ]),
        ("Domain panel", "purple", [
            "one per L3 domain", "per invocation", "",
            "owner: threadteam Team", "",
            "e.g. GEMM packed B,", "packed by the domain's", "members together", "",
            "size: about one L3",
        ]),
        ("Member scratch", "green", [
            "one per participant", "",
            "owner: threadteam Team", "",
            "e.g. packed A block,", "accumulator tile,", "row-major staging", "",
            "size: about L2", "allocated by the member",
        ]),
    ]
    for i, (title, style, lines) in enumerate(cols):
        f.box(20 + i * 217, 20, 207, 265, title, lines, style=style,
              title_at="top")
    f.box(20, 297, 858, 40, lines=[
        "All are lent to the kernels for one call. Nothing is allocated "
        "inside the numerical loop. The Team's 100 MiB cap covers the "
        "panels and the slots.",
    ], style="plain")
    f.save("numa_owners.svg")


def member_scratch():
    f = Figure(900, 540)
    f.box(30, 20, 540, 440, "Team (threadteam)", style="green",
          title_at="top")
    for y, node in [(60, 0), (250, 1)]:
        f.box(50, y, 500, 175, f"node {node} arena", style="plain",
              title_at="top", r=8)
        for i in range(4):
            f.box(70 + i * 118, y + 40, 104, 74, f"slot {i}",
                  ["grow-only", "A block, tile"], style="plain", r=6)
        f.box(70, y + 124, 458, 40, lines=[
            "L3 domain panel: packed B, shared by the domain's members"],
            style="purple", r=6)
    f.text(300, 447, "cap 100 MiB per Team (slots + panels)  ·  clear()  ·  "
           "retained bytes", size=12.5, color="#1F5A3F")

    f.box(620, 60, 250, 175, "node 0 cores", style="neutral",
          title_at="top", r=8)
    cores(f, 665, 150, 4, 54, GREEN, ["m0", "m1", "m2", "m3"])
    f.box(620, 250, 250, 175, "node 1 cores", style="neutral",
          title_at="top", r=8)
    cores(f, 665, 340, 4, 54, PURPLE, ["m4", "m5", "m6", "m7"])

    f.arrow([(618, 140), (553, 140)])
    f.arrow([(618, 330), (553, 330)])

    f.box(30, 475, 840, 52, lines=[
        "Each member allocates and first-writes its own slot on its own "
        "thread, and first-writes its slice of the domain panel.",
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


def cache_hierarchy():
    f = Figure(900, 490)
    for x0, node, style in [(30, 0, "green"), (470, 1, "purple")]:
        f.box(x0, 20, 400, 365, f"socket {node} = NUMA node {node}",
              style=style, title_at="top")
        for i in range(3):
            f.box(x0 + 20 + i * 125, 60, 110, 100, f"core {i}",
                  ["L1, L2", "(private)"], style="plain", r=8)
        f.box(x0 + 20, 215, 360, 60, "L3",
              ["shared by the socket's cores"], style="plain", r=8)
        f.box(x0 + 20, 290, 360, 80, "DRAM",
              [f"memory controller + DRAM of node {node}"], style="plain",
              title_at="top", r=8)

    raw(f, '<rect x="755" y="338" width="90" height="26" rx="4" '
           'fill="#FBEAE6" stroke="#C0563F" stroke-width="1.2"/>')
    f.text(800, 356, "page P: home", size=11.5, weight=600, color="#8A2E1C")
    for x, y in [(335, 140), (340, 246)]:
        raw(f, f'<rect x="{x}" y="{y}" width="60" height="16" rx="3" '
               f'fill="#FFFFFF" stroke="#C0563F" stroke-width="1.2" '
               f'stroke-dasharray="4 3"/>')
        f.text(x + 30, y + 12, "copy", size=11, color="#8A2E1C")

    f.arrow([(753, 351), (450, 351), (450, 110), (422, 110)], dashed=True,
            label_lines=["miss: lines fetched", "over the interconnect"],
            label_at=(450, 188))

    f.box(30, 400, 840, 75, lines=[
        "First touch decides only the DRAM home of a page. "
        "Caches hold copies of lines, whatever their home.",
        "The home matters each time lines must come from DRAM: "
        "the first fill, after an eviction,",
        "and on every pass over data larger than the caches.",
    ], style="amber")
    f.save("numa_cache_hierarchy.svg")


def l3_domains():
    f = Figure(900, 330)
    f.box(20, 20, 420, 255, "Xeon-like: socket = node = one L3",
          style="green", title_at="top")
    cores(f, 75, 80, 8, 44, GREEN)
    cores(f, 75, 120, 8, 44, GREEN)
    f.box(45, 150, 370, 44, lines=["one L3, shared by every core"],
          style="plain", r=6)
    f.box(45, 210, 370, 44, lines=["DRAM of the node"], style="plain", r=6)

    f.box(460, 20, 420, 255, "EPYC-like (NPS1): one node, several L3",
          style="purple", title_at="top")
    for i in range(4):
        x = 478 + i * 99
        f.box(x, 60, 90, 135, style="plain", r=6)
        for j in range(4):
            cx, cy = x + 25 + (j % 2) * 40, 82 + (j // 2) * 34
            raw(f, f'<circle cx="{cx}" cy="{cy}" r="11" fill="#6A62D6" '
                   f'fill-opacity="0.85"/>')
        f.box(x + 8, 145, 74, 38, lines=["L3"], style="purple", r=4)
    f.box(478, 210, 387, 44, lines=["DRAM of the node (one home for all)"],
          style="plain", r=6)

    f.text(450, 300, "DRAM home is per node; cache sharing is per L3 domain. "
           "SNC or NPS2/4 split one socket into several nodes.",
           size=12.5, color="#4A4844")
    f.save("numa_l3_domains.svg")


if __name__ == "__main__":
    first_touch()
    cache_hierarchy()
    l3_domains()
    owners()
    member_scratch()
    call_timeline()
    shared_ab()
