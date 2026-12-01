#!/usr/bin/env python3
"""Run Yosys synthesis (Xilinx 7-series mapping) and write docs/synthesis_report.md.

    python3 scripts/synth_report.py

This is a *pre-place-and-route* resource estimate from the open-source Yosys
flow. Yosys does not do timing, so Fmax is not reported here; that needs
Vivado (or nextpnr) on a real part.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RTL = ["pe.sv", "skew_buffer.sv", "systolic_array.sv", "post_proc.sv", "tpu_controller.sv", "tpu_top.sv"]

CONFIGS = [
    ("systolic_array", "N=4 array", {"N": 4}, ["pe.sv", "systolic_array.sv"]),
    ("systolic_array", "N=8 array", {"N": 8}, ["pe.sv", "systolic_array.sv"]),
    ("systolic_array", "N=16 array", {"N": 16}, ["pe.sv", "systolic_array.sv"]),
    ("tpu_top", "N=8 full subsystem*", {"N": 8, "W_DEPTH": 512, "A_DEPTH": 512, "O_DEPTH": 256}, RTL),
]


def run(top, params, files):
    srcs = " ".join(str(ROOT / "rtl" / f) for f in files)
    chp = " ".join(f"-set {k} {v}" for k, v in params.items())
    script = (f"read_verilog -sv {srcs}; chparam {chp} {top}; "
              f"synth_xilinx -family xc7 -top {top} -flatten; stat")
    res = subprocess.run(["yosys", "-q", "-p", script, "-l", "/dev/stdout"],
                         capture_output=True, text=True, check=True)
    log = res.stdout
    stat = log[log.rfind("Printing statistics"):]
    cells = dict(re.findall(r"^\s+(\w+)\s+(\d+)\s*$", stat, flags=re.M))
    return {k: int(v) for k, v in cells.items()}


def summarize(c):
    luts = sum(v for k, v in c.items() if re.fullmatch(r"LUT\d", k))
    ffs = sum(v for k, v in c.items() if k.startswith("FD"))
    lutram = sum(v for k, v in c.items() if k.startswith("RAM") and not k.startswith("RAMB"))
    return {
        "LUT": luts, "FF": ffs, "DSP48E1": c.get("DSP48E1", 0),
        "CARRY4": c.get("CARRY4", 0), "LUTRAM cells": lutram,
        "RAMB36E1": c.get("RAMB36E1", 0), "RAMB18E1": c.get("RAMB18E1", 0),
    }


def main():
    ver = subprocess.run(["yosys", "-V"], capture_output=True, text=True).stdout.strip()
    rows = []
    for top, label, params, files in CONFIGS:
        print(f"synthesizing {label} ...", file=sys.stderr)
        rows.append((label, summarize(run(top, params, files))))

    cols = ["LUT", "FF", "DSP48E1", "CARRY4", "LUTRAM cells", "RAMB36E1", "RAMB18E1"]
    lines = [
        "# Synthesis report",
        "",
        f"Tool: `{ver}`, `synth_xilinx -family xc7` (Xilinx 7-series primitives), flattened.",
        "Regenerate with `make synth`.",
        "",
        "| Configuration | " + " | ".join(cols) + " |",
        "|---|" + "---:|" * len(cols),
    ]
    for label, s in rows:
        lines.append(f"| {label} | " + " | ".join(str(s[c]) for c in cols) + " |")
    lines += [
        "",
        "\\* Full subsystem = array + skew buffers + controller + 8x post_proc + scratchpads, "
        "synthesized with small scratchpads (512-entry weight/activation, 256-entry "
        "accumulator/output) so it fits a small FPGA. The simulation configuration uses "
        "much deeper scratchpads.",
        "",
        "## Reading the numbers",
        "",
        "* **One DSP48E1 per PE.** Each INT8 x INT8 multiply-accumulate maps onto one DSP "
        "slice, so DSP count = N^2 (16 / 64 / 256).",
        "* The LUTs inside the array are mostly the 2:1 weight-bank multiplexers that "
        "implement double buffering (8 bits per PE).",
        "* In the full subsystem the INT32 accumulator buffer has an asynchronous read "
        "port (read-modify-write in one cycle), so Yosys maps it to distributed LUTRAM "
        "rather than block RAM; the weight and activation scratchpads use synchronous "
        "reads and map to RAMB36E1.",
        "",
        "## What this report does not contain",
        "",
        "Yosys performs logic synthesis and technology mapping only; it does not place, "
        "route, or run static timing analysis. **No Fmax is claimed.** Peak throughput "
        "scales as `2 * N^2 * f_clk` ops/s (128 ops/cycle for N=8), so at a clock "
        "frequency f MHz the 8x8 array delivers 0.128 * f GOPS peak. A real Fmax needs a "
        "Vivado (or nextpnr-xilinx) place-and-route run on a specific part.",
        "",
    ]
    out = ROOT / "docs" / "synthesis_report.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
