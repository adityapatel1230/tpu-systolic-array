"""Unit tests for a single Processing Element (rtl/pe.sv)."""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge


def s(v: int, w: int) -> int:
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


async def setup(dut):
    Clock(dut.clk, 10, unit="ns").start()
    for sig in (dut.load_weight, dut.load_bank, dut.weight_in, dut.act_in,
                dut.act_bank_in, dut.psum_in):
        sig.value = 0
    dut.rst_n.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def load(dut, bank: int, w: int):
    dut.load_weight.value = 1
    dut.load_bank.value = bank
    dut.weight_in.value = w & 0xFF
    await RisingEdge(dut.clk)
    dut.load_weight.value = 0


@cocotb.test()
async def test_reset_state(dut):
    """All registers clear on reset."""
    await setup(dut)
    await ReadOnly()
    assert int(dut.psum_out.value) == 0
    assert int(dut.act_out.value) == 0


@cocotb.test()
async def test_directed_mac(dut):
    """Directed signed corner cases: psum_out = psum_in + act * w, act forwarded."""
    await setup(dut)
    cases = [
        (3, 4, 10), (-3, 4, 10), (-128, -128, 0), (127, 127, 0),
        (-128, 127, 0), (127, -128, -5), (0, -128, 2**31 - 1 - 16384), (1, -1, -(2**31) + 1),
    ]
    for w, a, p in cases:
        await load(dut, 0, w)
        dut.act_in.value = a & 0xFF
        dut.act_bank_in.value = 0
        dut.psum_in.value = p & 0xFFFFFFFF
        await RisingEdge(dut.clk)
        await ReadOnly()
        exp = s(p + a * w, 32)
        got = s(int(dut.psum_out.value), 32)
        assert got == exp, f"w={w} a={a} p={p}: got {got} exp {exp}"
        assert s(int(dut.act_out.value), 8) == a
        await RisingEdge(dut.clk)


@cocotb.test()
async def test_double_buffer_banks(dut):
    """Each activation uses the weight bank named by its own bank tag, and
    loading one bank never disturbs the other."""
    await setup(dut)
    await load(dut, 0, 5)
    await load(dut, 1, -7)
    for a, bank in [(3, 0), (3, 1), (-2, 0), (-2, 1)]:
        dut.act_in.value = a & 0xFF
        dut.act_bank_in.value = bank
        dut.psum_in.value = 100
        # simultaneously load garbage into the *other* bank
        dut.load_weight.value = 1
        dut.load_bank.value = 1 - bank
        dut.weight_in.value = random.randint(0, 255)
        await RisingEdge(dut.clk)
        await ReadOnly()
        w = 5 if bank == 0 else -7
        assert s(int(dut.psum_out.value), 32) == 100 + a * w
        assert int(dut.act_bank_out.value) == bank
        await RisingEdge(dut.clk)
        # restore the bank we just overwrote
        dut.load_weight.value = 1
        dut.load_bank.value = 1 - bank
        dut.weight_in.value = (-7 if bank == 0 else 5) & 0xFF
        await RisingEdge(dut.clk)
        dut.load_weight.value = 0


@cocotb.test()
async def test_random_mac(dut):
    """2,000 random weight/activation/psum triples against the Python model."""
    await setup(dut)
    rng = random.Random(1234)
    for _ in range(2000):
        w = rng.randint(-128, 127)
        a = rng.randint(-128, 127)
        p = rng.randint(-(2**31), 2**31 - 1)
        bank = rng.randint(0, 1)
        dut.load_weight.value = 1
        dut.load_bank.value = bank
        dut.weight_in.value = w & 0xFF
        await RisingEdge(dut.clk)
        dut.load_weight.value = 0
        dut.act_in.value = a & 0xFF
        dut.act_bank_in.value = bank
        dut.psum_in.value = p & 0xFFFFFFFF
        await RisingEdge(dut.clk)
        await ReadOnly()
        assert s(int(dut.psum_out.value), 32) == s(p + a * w, 32)
        await RisingEdge(dut.clk)
