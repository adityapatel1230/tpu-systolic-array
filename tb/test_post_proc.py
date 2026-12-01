"""Unit tests for the ReLU + requantization unit (rtl/post_proc.sv)."""
import random

import cocotb
import numpy as np
from cocotb.triggers import Timer

from golden_model import post_proc


def s8(v: int) -> int:
    v &= 0xFF
    return v - 256 if v & 0x80 else v


async def check(dut, x: int, shift: int, relu: bool):
    dut.psum_in.value = x & 0xFFFFFFFF
    dut.shift_amt.value = shift
    dut.relu_en.value = int(relu)
    await Timer(1, unit="ns")
    got = s8(int(dut.act_out.value))
    exp = int(post_proc(np.array([x]), shift, relu)[0])
    assert got == exp, f"x={x} shift={shift} relu={relu}: got {got} exp {exp}"


@cocotb.test()
async def test_edges(dut):
    """ReLU zeroes negatives, saturation caps at +127 / -128, shifts round toward -inf."""
    edges = [0, 1, -1, 126, 127, 128, 255, 256, -127, -128, -129, -255,
             2**31 - 1, -(2**31), 16384, 131072, -131072, 1 << 20, -(1 << 20)]
    for x in edges:
        for shift in (0, 1, 7, 8, 15, 31):
            for relu in (True, False):
                await check(dut, x, shift, relu)


@cocotb.test()
async def test_random(dut):
    """5,000 random accumulators / shifts / ReLU modes vs. the golden model."""
    rng = random.Random(7)
    for _ in range(5000):
        await check(dut, rng.randint(-(2**31), 2**31 - 1), rng.randint(0, 31), rng.random() < 0.5)
