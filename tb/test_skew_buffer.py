"""Unit test for the staggered delay lines (rtl/skew_buffer.sv).

Drives a unique value per (cycle, lane) and checks lane i comes out exactly
i cycles later (or LANES-1-i when REVERSE=1).
"""
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge


@cocotb.test()
async def test_lane_delays(dut):
    lanes = int(dut.LANES.value)
    width = int(dut.WIDTH.value)
    reverse = int(dut.REVERSE.value)
    mask = (1 << width) - 1
    Clock(dut.clk, 10, unit="ns").start()
    dut.din.value = 0
    dut.rst_n.value = 0
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    def val(t, lane):  # unique, non-zero
        return ((t + 1) * 16 + lane + 1) & mask

    history = {}
    cycles = 40
    for t in range(cycles):
        word = 0
        for i in range(lanes):
            word |= val(t, i) << (i * width)
        dut.din.value = word
        await ReadOnly()
        out = int(dut.dout.value)
        for i in range(lanes):
            d = (lanes - 1 - i) if reverse else i
            got = (out >> (i * width)) & mask
            exp = val(t - d, i) if t - d >= 0 else 0
            assert got == exp, f"t={t} lane={i} delay={d}: got {got:#x} exp {exp:#x}"
        history[t] = out
        await RisingEdge(dut.clk)
