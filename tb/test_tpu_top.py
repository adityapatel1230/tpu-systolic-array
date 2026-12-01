"""End-to-end verification of tpu_top against the NumPy golden model.

Blueprint test plan:
  1. Identity & zero matrices
  2. Signed extremes (+127 / -128) across full accumulation depth
  3. Tiled 32x32 @ 32x32 on the physical array, bit-exact over many seeds
  4. Back-to-back stream of 10 matrices without reset (handshake / no drops)
  5. MNIST inference (see test_mnist.py)
plus random-shape matmuls and a throughput / double-buffering check.
"""
import os
import random

import cocotb
import numpy as np
from cocotb.triggers import ClockCycles

from golden_model import matmul_int32, post_proc, rand_int8, tpu_layer
from tpu_driver import Cmd, TpuDriver


def assert_equal(name, got, exp):
    if not np.array_equal(got, exp):
        idx = np.argwhere(got != exp)[0]
        raise AssertionError(
            f"{name}: mismatch at {tuple(idx)} got {got[tuple(idx)]} exp {exp[tuple(idx)]} "
            f"({int((got != exp).sum())} bad elements)")


async def env(dut) -> TpuDriver:
    tpu = TpuDriver(dut)
    await tpu.start()
    return tpu


# ----------------------------------------------------------------- 1. identity / zero
@cocotb.test()
async def test_identity_and_zero(dut):
    """A @ I == A (ReLU off) / ReLU(A) (ReLU on); A @ 0 == 0."""
    tpu = await env(dut)
    rng = np.random.default_rng(1)
    for size in (tpu.N, 2 * tpu.N):
        a = rand_int8(rng, (size, size))
        eye = np.eye(size, dtype=np.int64)
        q, acc = await tpu.matmul(a, eye, shift=0, relu=False)
        assert_equal("A@I acc", acc, a)
        assert_equal("A@I int8", q, a)
        q, acc = await tpu.matmul(a, eye, shift=0, relu=True)
        assert_equal("ReLU(A@I)", q, np.maximum(a, 0))
        q, acc = await tpu.matmul(a, np.zeros((size, size), dtype=np.int64), shift=0)
        assert_equal("A@0 acc", acc, np.zeros_like(a))
        assert_equal("A@0 int8", q, np.zeros_like(a))
    dut._log.info("identity / zero: PASS")


# ----------------------------------------------------------------- 2. signed extremes
@cocotb.test()
async def test_signed_extremes(dut):
    """(-128)x(-128) and (+127)x(-128) across the full K, no INT32 overflow,
    ReLU zeroes negative sums, saturation caps at +127 / -128."""
    tpu = await env(dut)
    N = tpu.N
    K = 8 * N  # 8 K-tiles accumulated in the INT32 buffer
    M = N
    cases = {
        "min*min": (np.full((M, K), -128), np.full((K, N), -128)),
        "max*max": (np.full((M, K), 127), np.full((K, N), 127)),
        "max*min": (np.full((M, K), 127), np.full((K, N), -128)),
    }
    rng = np.random.default_rng(2)
    cases["random extremes"] = (rng.choice([-128, 127, 0], size=(M, K)),
                                rng.choice([-128, 127, 0], size=(K, N)))
    for name, (a, b) in cases.items():
        for relu in (True, False):
            for shift in (0, 8, 16):
                q, acc = await tpu.matmul(a, b, shift=shift, relu=relu)
                exp_acc, exp_q = tpu_layer(a, b, shift, relu)
                assert_equal(f"{name} acc", acc, exp_acc)
                assert_equal(f"{name} int8 relu={relu} shift={shift}", q, exp_q)
    # the accumulator really holds the full-precision value (no wrap)
    a, b = cases["min*min"]
    _, acc = await tpu.matmul(a, b, shift=0)
    assert int(acc[0, 0]) == K * 16384
    dut._log.info("signed extremes: PASS (max |acc| = %d)", K * 16384)


# ----------------------------------------------------------------- 3. tiled matmul
@cocotb.test()
async def test_tiled_matmul_32x32(dut):
    """32x32 @ 32x32 tiled onto the N x N array; bit-exact across many seeds."""
    tpu = await env(dut)
    seeds = int(os.environ.get("TILED_SEEDS", "1000"))
    for seed in range(seeds):
        rng = np.random.default_rng(10_000 + seed)
        a = rand_int8(rng, (32, 32))
        b = rand_int8(rng, (32, 32))
        shift = int(rng.integers(0, 16))
        relu = bool(rng.integers(0, 2))
        q, acc = await tpu.matmul(a, b, shift=shift, relu=relu)
        exp_acc, exp_q = tpu_layer(a, b, shift, relu)
        assert_equal(f"seed {seed} acc", acc, exp_acc)
        assert_equal(f"seed {seed} int8", q, exp_q)
        if (seed + 1) % 100 == 0:
            dut._log.info("tiled 32x32: %d/%d seeds bit-exact", seed + 1, seeds)
    dut._log.info("tiled 32x32: PASS, %d seeds, %d output elements compared",
                  seeds, seeds * 32 * 32 * 2)


# ----------------------------------------------------------------- random shapes
@cocotb.test()
async def test_random_shapes(dut):
    """Non-multiple-of-N shapes exercise zero padding in the tiler."""
    tpu = await env(dut)
    rng = np.random.default_rng(3)
    for _ in range(25):
        M = int(rng.integers(1, 40))
        K = int(rng.integers(1, 40))
        Nout = int(rng.integers(1, 40))
        a = rand_int8(rng, (M, K))
        b = rand_int8(rng, (K, Nout))
        shift = int(rng.integers(0, 14))
        relu = bool(rng.integers(0, 2))
        q, acc = await tpu.matmul(a, b, shift=shift, relu=relu)
        exp_acc, exp_q = tpu_layer(a, b, shift, relu)
        assert_equal(f"{M}x{K}x{Nout} acc", acc, exp_acc)
        assert_equal(f"{M}x{K}x{Nout} int8", q, exp_q)


# ----------------------------------------------------------------- 4. back-to-back
@cocotb.test()
async def test_back_to_back_stream(dut):
    """10 independent matrices (each with its own weight tile) issued back to
    back with no reset and no host-side waiting. The valid/ready handshake must
    apply back-pressure, every result must be correct, and with double-buffered
    weights the array should never stall between tiles."""
    tpu = await env(dut)
    N = tpu.N
    rng = np.random.default_rng(4)
    M = 4 * N
    jobs = []
    for j in range(10):
        a = rand_int8(rng, (M, N))
        b = rand_int8(rng, (N, N))
        shift = int(rng.integers(4, 12))
        jobs.append((a, b, shift))
        await tpu.write_acts(j * M, list(a))
        await tpu.write_weights(j * N, list(b))

    busy0, rows0 = tpu.perf()
    stalls = 0
    for j, (a, b, shift) in enumerate(jobs):
        stalls += await tpu.issue(Cmd(w_addr=j * N, a_addr=j * M, o_addr=j * M, rows=M,
                            accumulate=False, shift=shift, relu=True))
    await tpu.wait_idle()
    busy1, rows1 = tpu.perf()

    for j, (a, b, shift) in enumerate(jobs):
        q, acc = await tpu.read_rows(j * M, M)
        exp_acc, exp_q = tpu_layer(a, b, shift, True)
        assert_equal(f"job {j} acc", acc, exp_acc)
        assert_equal(f"job {j} int8", q, exp_q)

    busy = busy1 - busy0
    rows = rows1 - rows0
    assert rows == 10 * M
    # ideal: first weight load (N+1) + all rows back to back + pipeline drain (2N)
    ideal = (N + 1) + 10 * M + 2 * N
    dut._log.info("back-to-back: %d rows in %d busy cycles (ideal %d), %d back-pressure events, "
                  "array utilisation %.1f%%", rows, busy, ideal, stalls, 100.0 * rows / busy)
    assert stalls > 0, "host was never back-pressured - handshake not exercised"
    assert busy <= ideal + 4, f"bubbles between tiles: {busy} cycles vs ideal {ideal}"


@cocotb.test()
async def test_random_issue_gaps(dut):
    """Commands arrive with random idle gaps between them (including while
    the previous tile is still draining); results must be unaffected."""
    tpu = await env(dut)
    N = tpu.N
    rng = np.random.default_rng(5)
    pyrng = random.Random(5)
    M = N + 3
    jobs = []
    for j in range(12):
        a = rand_int8(rng, (M, N))
        b = rand_int8(rng, (N, N))
        jobs.append((a, b))
        await tpu.write_acts(j * M, list(a))
        await tpu.write_weights(j * N, list(b))
    for j in range(12):
        await ClockCycles(dut.clk, pyrng.randint(0, 3 * N))
        await tpu.issue(Cmd(w_addr=j * N, a_addr=j * M, o_addr=j * M, rows=M,
                            shift=0, relu=False))
    await tpu.wait_idle()
    for j, (a, b) in enumerate(jobs):
        _, acc = await tpu.read_rows(j * M, M)
        assert_equal(f"gap job {j}", acc, matmul_int32(a, b))


# ----------------------------------------------------------------- performance
@cocotb.test()
async def test_throughput_vs_sequential(dut):
    """Cycle count for a 64x64x64 GEMM vs. a 1-MAC/cycle sequential datapath."""
    tpu = await env(dut)
    N = tpu.N
    rng = np.random.default_rng(6)
    S = 64
    a = rand_int8(rng, (S, S))
    b = rand_int8(rng, (S, S))
    busy0, _ = tpu.perf()
    q, acc = await tpu.matmul(a, b, shift=10, relu=True)
    busy1, _ = tpu.perf()
    exp_acc, exp_q = tpu_layer(a, b, 10, True)
    assert_equal("64^3 acc", acc, exp_acc)
    assert_equal("64^3 int8", q, exp_q)
    cycles = busy1 - busy0
    macs = S * S * S
    dut._log.info("PERF N=%d: %dx%dx%d GEMM = %d MACs in %d cycles -> %.1f MACs/cycle "
                  "(peak %d, %.1f%% utilisation); sequential 1-MAC/cycle baseline = %d cycles "
                  "-> %.1fx speedup",
                  N, S, S, S, macs, cycles, macs / cycles, N * N,
                  100.0 * macs / cycles / (N * N), macs, macs / cycles)
    out = os.environ.get("PERF_OUT")
    if out:
        with open(out, "a") as f:
            f.write(f"N={N} gemm={S} macs={macs} cycles={cycles} "
                    f"macs_per_cycle={macs / cycles:.2f} util={100.0 * macs / cycles / (N * N):.1f} "
                    f"speedup={macs / cycles:.1f}\n")
