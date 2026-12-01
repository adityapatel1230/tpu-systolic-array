#!/usr/bin/env python3
"""Render the tb_wave VCD as a GTKWave-style waveform and a PE space-time map.

    python3 scripts/plot_waveform.py sim_build/wave/tpu_wave.vcd docs/

Produces docs/waveform.png (bus-level waveform of one back-to-back run) and
docs/wavefront.png (which PEs hold a valid activation on each cycle - the
diagonal wavefront of a weight-stationary systolic array).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402


# ------------------------------------------------------------------ tiny VCD reader
def read_vcd(path: Path):
    ids, widths, changes = {}, {}, {}
    scope: list[str] = []
    t = 0
    in_defs = True
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if in_defs:
                tok = line.split()
                if tok[0] == "$scope":
                    scope.append(tok[2])
                elif tok[0] == "$upscope":
                    scope.pop()
                elif tok[0] == "$var":
                    width, code, name = int(tok[2]), tok[3], tok[4]
                    full = ".".join(scope + [name])
                    ids.setdefault(code, []).append(full)
                    widths[full] = width
                    changes[full] = []
                elif tok[0] == "$enddefinitions":
                    in_defs = False
                continue
            if line[0] == "#":
                t = int(line[1:])
            elif line[0] in "01xzXZ" and len(line) > 1 and line[1] not in " ":
                for name in ids.get(line[1:], []):
                    changes[name].append((t, line[0]))
            elif line[0] in "bB":
                val, code = line[1:].split()
                for name in ids.get(code, []):
                    changes[name].append((t, val))
    return widths, changes


def sample(changes, name, times):
    """Value of `name` just before each time in `times` (i.e. at the clock edge)."""
    ch = changes[name]
    out, j, cur = [], 0, "x"
    for t in times:
        while j < len(ch) and ch[j][0] < t:
            cur = ch[j][1]
            j += 1
        out.append(cur)
    return out


def to_int(v: str, width: int, signed=True):
    if any(c in "xXzZ" for c in v):
        return None
    x = int(v, 2)
    if signed and width > 1 and x >> (width - 1):
        x -= 1 << width
    return x


def find(changes, suffix):
    hits = [n for n in changes if n.endswith(suffix)]
    if not hits:
        raise KeyError(suffix)
    return min(hits, key=len)


# ------------------------------------------------------------------ plotting
def main():
    vcd = Path(sys.argv[1] if len(sys.argv) > 1 else "sim_build/wave/tpu_wave.vcd")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs")
    out.mkdir(parents=True, exist_ok=True)
    widths, ch = read_vcd(vcd)

    clk = find(ch, "tb_wave.clk")
    rises = [t for t, v in ch[clk] if v == "1"]
    period = rises[1] - rises[0]
    # sample at each rising edge, window = while the TPU is busy (+ margins)
    busy = find(ch, "dut.busy")
    busy_s = sample(ch, busy, rises)
    first = next(i for i, b in enumerate(busy_s) if b == "1")
    last = max(i for i, b in enumerate(busy_s) if b == "1")
    edges = rises[max(0, first - 2): last + 3]
    ncyc = len(edges)

    N = 4
    # ---------------- waveform figure ----------------
    rows = [
        ("cmd_valid", find(ch, "dut.cmd_valid"), "bit"),
        ("cmd_ready", find(ch, "dut.cmd_ready"), "bit"),
        ("FSM state", find(ch, "u_ctrl.state"), "state"),
        ("load_weight", find(ch, "u_ctrl.load_weight"), "bit"),
        ("load_bank", find(ch, "u_ctrl.load_bank"), "bit"),
    ]
    for r in range(N):
        rows.append((f"act row {r}", find(ch, f"g_row[{r}].g_col[0].u_pe.act_in"), "bus"))
    for c in range(N):
        rows.append((f"psum col {c}", find(ch, f"g_row[{N - 1}].g_col[{c}].u_pe.psum_out"), "bus"))
    rows.append(("bank tag r0", find(ch, "g_row[0].g_col[0].u_pe.act_bank_in"), "bit"))
    rows.append(("writeback", find(ch, "dut.wb_valid"), "bit"))

    states = {0: "IDLE", 1: "LOAD_W", 2: "STREAM", 3: "DRAIN"}
    fig_h = 0.42 * len(rows) + 1.0
    fig, ax = plt.subplots(figsize=(max(12, ncyc * 0.42), fig_h))
    ax.set_xlim(-0.5, ncyc)
    ax.set_ylim(-0.5, len(rows) + 0.3)
    ax.invert_yaxis()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=9, family="monospace")
    ax.set_xticks(range(0, ncyc, 2))
    ax.set_xlabel("clock cycle (rising edge)")
    for x in range(ncyc):
        ax.axvline(x, color="#e5e5e5", lw=0.6, zorder=0)
    green, blue = "#1a7f37", "#0b5cad"
    for y, (label, name, kind) in enumerate(rows):
        vals = sample(ch, name, [e + 1 for e in edges])  # value just after each edge
        w = widths[name]
        if kind == "bit":
            xs, ys = [], []
            for i, v in enumerate(vals):
                lvl = 1 if v == "1" else 0
                xs += [i, i + 1]
                ys += [y + 0.3 - 0.6 * lvl] * 2
            ax.plot(xs, ys, color=green, lw=1.4)
            continue
        i = 0
        while i < ncyc:
            j = i
            while j + 1 < ncyc and vals[j + 1] == vals[i]:
                j += 1
            iv = to_int(vals[i], w, signed=(kind == "bus"))
            x0, x1 = i + 0.08, j + 1 - 0.08
            poly = [(x0, y), (x0 + 0.12, y - 0.3), (x1 - 0.12, y - 0.3), (x1, y),
                    (x1 - 0.12, y + 0.3), (x0 + 0.12, y + 0.3)]
            zero = iv == 0 and kind == "bus"
            ax.add_patch(Polygon(poly, closed=True, fill=not zero,
                                 facecolor="#dbeafe" if not zero else "none",
                                 edgecolor=blue if not zero else "#9ca3af", lw=1.0))
            if kind == "state":
                txt = states.get(iv, "?")
            else:
                txt = "" if zero else str(iv)
            if txt and (x1 - x0) >= 0.6:
                ax.text((x0 + x1) / 2, y, txt, ha="center", va="center", fontsize=7,
                        family="monospace")
            i = j + 1
    ax.set_title("tpu_top (N=4): two back-to-back tiles, A@B0 then A@B1 - weights double-buffered, "
                 "activations skewed one cycle per row", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "waveform.png", dpi=130)
    plt.close(fig)

    # ---------------- space-time wavefront ----------------
    import numpy as np
    grid = np.zeros((N * N, ncyc))
    bank = np.zeros((N * N, ncyc))
    for r in range(N):
        for c in range(N):
            a = sample(ch, find(ch, f"g_row[{r}].g_col[{c}].u_pe.act_in"), [e + 1 for e in edges])
            b = sample(ch, find(ch, f"g_row[{r}].g_col[{c}].u_pe.act_bank_in"), [e + 1 for e in edges])
            for i in range(ncyc):
                v = to_int(a[i], 8)
                grid[r * N + c, i] = 1 if v not in (None, 0) else 0
                bank[r * N + c, i] = 1 if b[i] == "1" else 0
    img = np.where(grid > 0, 1 + bank, 0)
    fig, ax = plt.subplots(figsize=(max(10, ncyc * 0.32), 5.2))
    from matplotlib.colors import ListedColormap
    ax.imshow(img, aspect="auto", interpolation="nearest",
              cmap=ListedColormap(["#f8fafc", "#2563eb", "#f59e0b"]), vmin=0, vmax=2)
    ax.set_yticks(range(N * N))
    ax.set_yticklabels([f"PE({r},{c})" for r in range(N) for c in range(N)], fontsize=7,
                       family="monospace")
    ax.set_xlabel("clock cycle")
    ax.set_title("Activation wavefront through the 4x4 array  (blue: tile 0 / weight bank 0, "
                 "amber: tile 1 / weight bank 1)", fontsize=10)
    for k in range(1, N):
        ax.axhline(k * N - 0.5, color="#94a3b8", lw=0.6)
    fig.tight_layout()
    fig.savefig(out / "wavefront.png", dpi=130)
    plt.close(fig)
    print(f"wrote {out / 'waveform.png'} and {out / 'wavefront.png'} ({ncyc} cycles, period {period})")


if __name__ == "__main__":
    main()
