"""pytest entry point: builds each DUT with Icarus Verilog and runs its cocotb tests.

    pytest tb/test_runner.py            # everything
    pytest tb/test_runner.py -k pe      # one block
    TILED_SEEDS=50 pytest tb/test_runner.py -k top_n8
"""
import os
from pathlib import Path

import pytest
from cocotb_tools.runner import get_runner

ROOT = Path(__file__).resolve().parent.parent
RTL = ROOT / "rtl"
TB = ROOT / "tb"
SIM = os.environ.get("SIM", "icarus")
WAVES = os.environ.get("WAVES", "0") == "1"

SOURCES = [RTL / f for f in (
    "pe.sv", "skew_buffer.sv", "systolic_array.sv", "post_proc.sv",
    "tpu_controller.sv", "tpu_top.sv")]


def run(toplevel: str, module: str, params: dict, tag: str, testcase=None):
    build_dir = ROOT / "sim_build" / tag
    runner = get_runner(SIM)
    runner.build(
        sources=SOURCES,
        hdl_toplevel=toplevel,
        parameters=params,
        build_dir=build_dir,
        always=True,
        waves=WAVES,
        timescale=("1ns", "1ps"),
    )
    runner.test(
        hdl_toplevel=toplevel,
        test_module=module,
        test_dir=TB,
        build_dir=build_dir,
        testcase=testcase,
        waves=WAVES,
        extra_env={"PYTHONPATH": str(TB)},
    )


def test_pe():
    run("pe", "test_pe", {"DATA_W": 8, "ACC_W": 32}, "pe")


def test_post_proc():
    run("post_proc", "test_post_proc", {"DATA_W": 8, "ACC_W": 32}, "post_proc")


@pytest.mark.parametrize("reverse", [0, 1])
def test_skew_buffer(reverse):
    run("skew_buffer", "test_skew_buffer", {"LANES": 8, "WIDTH": 9, "REVERSE": reverse},
        f"skew_r{reverse}")


TOP_PARAMS = {"W_DEPTH": 8192, "A_DEPTH": 16384, "O_DEPTH": 2048}


def test_top_n4():
    """Baseline (debug) spec: 4x4 array."""
    run("tpu_top", "test_tpu_top", {"N": 4, **TOP_PARAMS}, "top_n4")


def test_top_n8():
    """Target (resume) spec: 8x8 array."""
    run("tpu_top", "test_tpu_top", {"N": 8, **TOP_PARAMS}, "top_n8")


def test_top_n16():
    """Scaled 16x16 array (256 MACs/cycle)."""
    run("tpu_top", "test_tpu_top", {"N": 16, **TOP_PARAMS}, "top_n16")


def test_mnist_n8():
    run("tpu_top", "test_mnist", {"N": 8, **TOP_PARAMS}, "mnist_n8")
