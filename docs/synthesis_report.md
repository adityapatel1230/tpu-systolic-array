# Synthesis report

Tool: `Yosys 0.33 (git sha1 2584903a060)`, `synth_xilinx -family xc7` (Xilinx 7-series primitives), flattened.
Regenerate with `make synth`.

| Configuration | LUT | FF | DSP48E1 | CARRY4 | LUTRAM cells | RAMB36E1 | RAMB18E1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| N=4 array | 226 | 752 | 16 | 0 | 0 | 0 | 0 |
| N=8 array | 962 | 3328 | 64 | 0 | 0 | 0 | 0 |
| N=16 array | 3970 | 13952 | 256 | 0 | 0 | 0 | 0 |
| N=8 full subsystem* | 3522 | 4879 | 64 | 145 | 600 | 2 | 0 |

\* Full subsystem = array + skew buffers + controller + 8x post_proc + scratchpads, synthesized with small scratchpads (512-entry weight/activation, 256-entry accumulator/output) so it fits a small FPGA. The simulation configuration uses much deeper scratchpads.

## Reading the numbers

* **One DSP48E1 per PE.** Each INT8 x INT8 multiply-accumulate maps onto one DSP slice, so DSP count = N^2 (16 / 64 / 256).
* The LUTs inside the array are mostly the 2:1 weight-bank multiplexers that implement double buffering (8 bits per PE).
* In the full subsystem the INT32 accumulator buffer has an asynchronous read port (read-modify-write in one cycle), so Yosys maps it to distributed LUTRAM rather than block RAM; the weight and activation scratchpads use synchronous reads and map to RAMB36E1.

## What this report does not contain

Yosys performs logic synthesis and technology mapping only; it does not place, route, or run static timing analysis. **No Fmax is claimed.** Peak throughput scales as `2 * N^2 * f_clk` ops/s (128 ops/cycle for N=8), so at a clock frequency f MHz the 8x8 array delivers 0.128 * f GOPS peak. A real Fmax needs a Vivado (or nextpnr-xilinx) place-and-route run on a specific part.
