# TPU Systolic Array: INT8 Matrix-Multiply Unit (SystemVerilog)

[![RTL regression](https://github.com/adityapatel1230/tpu-systolic-array/actions/workflows/ci.yml/badge.svg)](https://github.com/adityapatel1230/tpu-systolic-array/actions/workflows/ci.yml)

A parameterized **weight-stationary systolic array** that computes quantized neural-network layers,
`C = requant(ReLU(A x B))`, with INT8 operands, INT32 accumulation and a fused ReLU + power-of-two
requantizer. It is written in synthesizable SystemVerilog, verified with **cocotb** against a
bit-exact NumPy golden model, and runs a real workload: a quantized 2-layer MLP classifying MNIST
digits **on the simulated hardware**.

> **Scope:** this is a **software-simulation** project (RTL simulation with Icarus Verilog,
> lint with Verilator, logic synthesis with Yosys). It has not been placed-and-routed or run on an
> FPGA board yet, so no Fmax or power figures are claimed.

## Results at a glance

| | |
|---|---|
| Array sizes verified | **4x4, 8x8, 16x16** (one `N` parameter) |
| Bit-exact random tests | **3,000** tiled 32x32x32 GEMMs (1,000 seeds per array size), plus directed, extreme-value and random-shape cases |
| MNIST on simulated 8x8 TPU | **96.80%** on 1,000 test images, bit-exact with the INT8 golden model (float32 model: 97.02% on all 10,000) |
| Array utilization | **99.3%** of peak MACs/cycle on a 64x64x64 GEMM (8x8 array); **63.5 / 64** MACs/cycle during MNIST inference |
| Speed-up vs. 1-MAC/cycle sequential datapath | **63.6x** (8x8), **243.9x** (16x16), in cycles |
| Weight double buffering | next tile's weights load while the current tile streams: **zero idle cycles between tiles** |
| Xilinx 7-series mapping (Yosys) | 8x8 array: **64 DSP48E1**, 962 LUT, 3,328 FF ([report](docs/synthesis_report.md)) |
| Testbench quality | 4 injected RTL bugs (mutation tests) all caught |

## Architecture

![architecture](docs/architecture.png)

**Dataflow (weight-stationary).** PE(k, n) holds weight `B[k][n]`. Row `k` of the array receives
column `k` of the activation matrix `A`, skewed by `k` cycles so the operands meet on a diagonal
wavefront. Activations move one PE east per cycle; partial sums move one PE south per cycle and
leave column `n` holding `C[m][n] = sum_k A[m][k] * B[k][n]`. A south-edge de-skew buffer re-aligns
the columns into one row vector, which is added into an INT32 accumulator buffer and passed
through `N` post-processing units.

| Module | Role |
|---|---|
| [`rtl/pe.sv`](rtl/pe.sv) | INT8 x INT8 -> INT32 MAC. Two weight banks; each activation carries a 1-bit bank tag |
| [`rtl/skew_buffer.sv`](rtl/skew_buffer.sv) | Per-lane delay lines: input skew (`i` cycles) and output de-skew (`N-1-i` cycles) |
| [`rtl/systolic_array.sv`](rtl/systolic_array.sv) | `N x N` PE mesh built with nested `generate` loops |
| [`rtl/post_proc.sv`](rtl/post_proc.sv) | ReLU -> arithmetic right shift -> saturate to INT8 [-128, 127] |
| [`rtl/tpu_controller.sv`](rtl/tpu_controller.sv) | Command queue + weight loader + streamer FSM `IDLE -> LOAD_WEIGHTS -> STREAM_COMPUTE -> DRAIN_OUTPUT` |
| [`rtl/tpu_top.sv`](rtl/tpu_top.sv) | Scratchpads, skew/de-skew, accumulator buffer, write-back, perf counters |

### Double-buffered weights without a global swap

Each PE keeps two weight registers. The weight loader shifts the next tile down the columns into
the **inactive** bank while the current tile is still streaming. Instead of a global "swap" signal,
which would corrupt the diagonal wavefront still in flight, every activation carries a **bank tag**
that travels east with it. The new weights take effect exactly on the wavefront of the first row
that uses them, so consecutive tiles run back to back with no bubble.

The loader must never overwrite a bank that an in-flight activation still needs. An activation
issued at cycle `t0` is last used by PE(N-1, N-1) in cycle `t0 + 2N - 1`, and each weight-shift
pulse moves *every* row of a bank, so the controller blocks writes to a bank for
**`2N - 3` cycles** after its last activation. This bound was derived analytically and then confirmed in
simulation: `2N-3` passes the full suite and `2N-4` fails it.

### Tiling and accumulation

A command multiplies `M` activation rows by one `N x N` weight tile. The host-side tiler
([`tb/tpu_driver.py`](tb/tpu_driver.py)) splits any `(M x K) @ (K x Nout)` problem into tiles,
zero-pads K and Nout to multiples of N, and issues the first K-tile with `accumulate=0` and the rest
with `accumulate=1`. The INT8 output buffer always holds `post_proc(current INT32 accumulator)`.

## Waveforms

`make wave` runs a plain-SystemVerilog self-checking testbench ([`tb/tb_wave.sv`](tb/tb_wave.sv)), dumps
a VCD, and renders it. Two back-to-back tiles (A x B0, then A x B1) on a 4x4 array:

![waveform](docs/waveform.png)

Tile 1's weights shift into bank 1 (`load_bank=1`) while tile 0 is still in `STREAM`, and tile 1's
first row enters the array on the cycle after tile 0's last row. The activation rows are staggered
one cycle per row, and the psum columns emerge staggered the same way.

![wavefront](docs/wavefront.png)

## Verification

All tests live in [`tb/`](tb/) and run through pytest + the cocotb runner on Icarus Verilog
([`tb/test_runner.py`](tb/test_runner.py)). Every result is compared bit-for-bit with
[`tb/golden_model.py`](tb/golden_model.py).

| # | Test | Stimulus | Pass criterion | Status |
|---|---|---|---|---|
| 1 | Identity & zero | random INT8 `A` x `I` and x `0`, ReLU on/off, 1 and 2 tiles | `A`, `ReLU(A)`, all zeros | pass |
| 2 | Signed extremes | (-128)x(-128), 127x127, 127x(-128), random {-128,0,127} over 8 accumulated K-tiles, shifts 0/8/16 | exact INT32 (no overflow), ReLU zeroes negatives, saturation at +127 / -128 | pass |
| 3 | Tiled matmul | 32x32 @ 32x32, random shift and ReLU, **1,000 seeds** per array size | 100% bit-exact INT32 and INT8 | pass (3,000 GEMMs) |
| 4 | Back-to-back stream | 10 matrices, each with its own weight tile, issued with no reset and no host waiting | handshake back-pressures the host, all results exact, **no bubbles** between tiles | pass |
| 5 | MNIST inference | quantized 784-64-10 MLP, 100 images (default) / 1,000 images | bit-exact hidden layer and logits; accuracy > 95% | pass: **96.80%** (1,000 images) |
| + | Random shapes | 25 GEMMs with M, K, Nout in 1..39 | bit-exact (exercises padding) | pass |
| + | Random issue gaps | 12 commands with random idle gaps, some arriving mid-drain | bit-exact | pass |
| + | Unit: PE | directed corners, bank isolation, 2,000 random MACs | exact | pass |
| + | Unit: post_proc | edge table x 6 shifts x ReLU, 5,000 random | exact | pass |
| + | Unit: skew buffers | unique value per (cycle, lane), both directions | delay = `i` / `N-1-i` | pass |

**Testing the tests.** Four bugs were injected into the RTL to make sure the suite notices
them: bank tag ignored in the PE, bank-busy guard removed, output latency off by one, and negative
saturation removed. Every mutant failed the regression.

## Performance

Cycle counts come from on-chip performance counters (`perf_busy_cycles`, `perf_rows_streamed`).

| Array | Peak MACs/cycle | 64x64x64 GEMM cycles | Achieved MACs/cycle | Utilization | Speed-up vs. 1 MAC/cycle |
|---|---:|---:|---:|---:|---:|
| 4x4 | 16 | 16,399 | 15.99 | 99.9% | 16.0x |
| 8x8 | 64 | 4,123 | 63.58 | 99.3% | 63.6x |
| 16x16 | 256 | 1,075 | 243.85 | 95.3% | 243.9x |

The speed-up is measured in clock cycles against an idealized sequential datapath that does one
MAC per cycle. It is an architectural comparison, not a wall-clock comparison against a CPU.
Peak throughput is `2 x N^2` ops/cycle (128 for 8x8), i.e. `0.128 x f_MHz` GOPS once a clock
frequency is known from place-and-route.

## MNIST workload

[`sw/train_mnist_int8.py`](sw/train_mnist_int8.py) trains a bias-free 784-64-10 MLP in NumPy,
quantizes it (symmetric per-tensor INT8 weights, `pixel >> 1` inputs, hidden layer requantized by a
calibrated right shift of 11), and exports `.hex` files to [`sw/export/`](sw/export/).
The hardware runs layer 1 with fused ReLU + shift, then reads layer 2's INT32 logits straight from
the accumulator buffer.

| Model | Images | Accuracy |
|---|---:|---:|
| float32 (NumPy) | 10,000 | 97.02% |
| INT8 golden model | 10,000 | 97.06% |
| INT8 on simulated 8x8 TPU | 1,000 | **96.80%** (identical predictions to golden) |

## Repository layout

```
rtl/        synthesizable SystemVerilog (pe, skew_buffer, systolic_array, post_proc, tpu_controller, tpu_top)
tb/         cocotb tests, host driver / tiler, NumPy golden model, plain-SV waveform testbench
sw/         MNIST training + INT8 export, exported weights and test images (.hex)
scripts/    VCD -> PNG waveform renderer, Yosys synthesis report generator
docs/       architecture diagram, waveforms, synthesis report
```

## Running it

Requirements: Icarus Verilog >= 12, Python >= 3.10 (`pip install -r requirements.txt`), and
optionally Verilator (lint), Yosys (synthesis) and GTKWave.

```bash
make sim        # lint + full regression (unit, 4x4/8x8/16x16 top, MNIST)
make quick      # same with 25 random seeds instead of 1,000
make mnist      # MNIST on the simulated TPU (MNIST_IMAGES=1000 make mnist for more)
make wave       # waveform testbench -> sim_build/wave/tpu_wave.vcd + docs/*.png
make synth      # Yosys Xilinx-7 synthesis -> docs/synthesis_report.md
make train      # retrain and re-export the INT8 model
```

## Next steps

- Place-and-route on a real FPGA (e.g. Artix-7 / PYNQ-Z2) in Vivado for Fmax, power, and a real GOPS figure.
- OpenLane / SkyWater 130 nm ASIC flow for area and timing.
- AXI-Lite command interface and DMA so a soft core or the PS can drive it.
- Per-channel scales and fixed-point (multiplier + shift) requantization.

## License

MIT
