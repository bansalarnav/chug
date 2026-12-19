"""Plain SVG version of the Rust TP2+PP2 vs vLLM chart used in the README.

usage: python3 plot_vs_vllm.py > qwen3-32b-tp2-pp2-vs-vllm.svg

Rust numbers come from results.csv and prefill_results.csv. vLLM numbers are
the medians from the matching vLLM sweep on the same machine.
"""

# decode, 128 in / 128 out, aggregate output tok/s
C = [1, 16, 32, 48, 64, 80, 96, 112]
RUST_DEC = [17.21, 238.56, 438.85, 595.81, 763.52, 901.60, 1015.14, 1123.45]
VLLM_DEC = [16.84, 226.39, 416.82, 576.89, 731.73, 862.03, 806.77]  # C=1..96
TP4_DEC = [28.14, 339.45, 530.61, 682.78, 670.65, 583.26, 585.33]   # C=1..96

# prefill, C=1, input tok/s through first token
LENS = ["128", "512", "1K", "2K", "4K", "8K"]
RUST_PRE = [1574.3, 2382.6, 2783.0, 2957.2, 3089.1, 2954.6]
VLLM_PRE = [1463.0, 1994.0, 2083.0, 2079.0, 2622.0, 2879.0]

RUST, VLLM, TP4 = "#257de0", "#f47230", "#00a888"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#ebebeb", "#bdbdbd"
W, H = 1000, 440
TOP, BOTTOM = 100, 360
out = []
add = out.append


def text(x, y, s, size=12, fill=MUTED, anchor="start", weight=400):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def frame(x0, w, title, sub, ymax, ystep, xlabel):
    sy = lambda v: BOTTOM - v / ymax * (BOTTOM - TOP)
    text(x0 - 44, 42, title, 15, INK, weight=600)
    text(x0 - 44, 60, sub, 12)
    for v in range(0, ymax + 1, ystep):
        color = AXIS if v == 0 else GRID
        add(f'<line x1="{x0}" x2="{x0 + w}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" '
            f'stroke="{color}" stroke-width="1"/>')
        text(x0 - 8, sy(v) + 4, f"{v:,}", 11, anchor="end")
    text(x0 + w / 2, BOTTOM + 38, xlabel, 11, anchor="middle")
    return sy


def legend(x, y, items):
    for name, color, dashed in items:
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        add(f'<line x1="{x}" x2="{x + 18}" y1="{y - 4}" y2="{y - 4}" stroke="{color}" '
            f'stroke-width="{2.5 if not dashed else 2}"{dash}/>')
        text(x + 24, y, name, 12, INK)
        x += 24 + 7.2 * len(name) + 22


add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">')
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# ---- decode panel ----
x0, w = 70, 390
sy = frame(x0, w, "Decode throughput", "128 in / 128 out, aggregate output tok/s",
           1200, 200, "concurrent requests")
sx = lambda c: x0 + (c - 1) / (C[-1] - 1) * w
for c in C:
    text(sx(c), BOTTOM + 18, str(c), 11, anchor="middle")
legend(x0, 84, [("Rust TP2+PP2", RUST, False), ("vLLM TP2+PP2", VLLM, False),
                ("vLLM TP4", TP4, True)])
for ys, color, width, dashed in [(TP4_DEC, TP4, 2, True), (VLLM_DEC, VLLM, 2, False),
                                 (RUST_DEC, RUST, 2.5, False)]:
    pts = " ".join(f"{sx(c):.1f},{sy(y):.1f}" for c, y in zip(C, ys))
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    add(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round"{dash}/>')
    for c, y in zip(C, ys):
        add(f'<circle cx="{sx(c):.1f}" cy="{sy(y):.1f}" r="3.5" fill="{color}" '
            f'stroke="#fff" stroke-width="1.5"/>')
text(sx(112) - 6, sy(1123.45) - 10, "1,123", 12, INK, "end", 600)
text(sx(96), sy(806.77) + 20, "24 preemptions", 11, anchor="middle")
text(sx(96), sy(585.33) + 20, "114 preemptions", 11, anchor="middle")

# ---- prefill panel ----
x0, w = 580, 390
sy = frame(x0, w, "Single-request prefill", "prompt tok/s, measured to first token",
           3500, 500, "prompt length (tokens)")
legend(x0, 84, [("vLLM TP2+PP2", VLLM, False), ("Rust TP2+PP2", RUST, False)])
slot = w / len(LENS)
bw = 22
for i, (lab, v, r) in enumerate(zip(LENS, VLLM_PRE, RUST_PRE)):
    cx = x0 + slot * (i + 0.5)
    for val, color, bx in [(v, VLLM, cx - bw - 1), (r, RUST, cx + 1)]:
        y = sy(val)
        rr = 3  # rounded top corners, square at the baseline
        add(f'<path d="M{bx:.1f},{BOTTOM} V{y + rr:.1f} Q{bx:.1f},{y:.1f} {bx + rr:.1f},{y:.1f} '
            f'H{bx + bw - rr:.1f} Q{bx + bw:.1f},{y:.1f} {bx + bw:.1f},{y + rr:.1f} V{BOTTOM} Z" '
            f'fill="{color}"/>')
    text(cx, BOTTOM + 18, lab, 11, anchor="middle")
    pct = (r / v - 1) * 100
    text(cx, sy(max(r, v)) - 7, f"+{pct:.0f}%", 11, INK, "middle")

text(26, 425, "Qwen3-32B BF16 on 4x RTX A4500. Rust TP2+PP2 runs in-process; vLLM serves over "
     "localhost HTTP. vLLM points shown up to C=96.", 11)
add("</svg>")
print("\n".join(out))
