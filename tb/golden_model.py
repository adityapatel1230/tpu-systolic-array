"""Bit-exact NumPy reference model of the TPU datapath.

Everything here mirrors the RTL arithmetic exactly:
  * INT8 x INT8 products, summed in a 32-bit two's-complement accumulator
  * post_proc: optional ReLU -> arithmetic right shift -> saturate to INT8
"""
from __future__ import annotations

import numpy as np

INT8_MIN, INT8_MAX = -128, 127
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def wrap_int32(x: np.ndarray) -> np.ndarray:
    """Two's-complement wrap to 32 bits (what the hardware adder does)."""
    x = np.asarray(x, dtype=np.int64)
    return ((x + 2**31) % 2**32 - 2**31).astype(np.int64)


def matmul_int32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """C = A @ B with INT8 operands and INT32 accumulation."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    assert a.min(initial=0) >= INT8_MIN and a.max(initial=0) <= INT8_MAX
    assert b.min(initial=0) >= INT8_MIN and b.max(initial=0) <= INT8_MAX
    return wrap_int32(a @ b)


def post_proc(acc: np.ndarray, shift: int, relu: bool = True) -> np.ndarray:
    """ReLU (optional) + arithmetic right shift + INT8 saturation."""
    x = np.asarray(acc, dtype=np.int64)
    if relu:
        x = np.maximum(x, 0)
    x = x >> shift  # numpy >> on signed ints is arithmetic
    return np.clip(x, INT8_MIN, INT8_MAX).astype(np.int64)


def tpu_layer(a: np.ndarray, b: np.ndarray, shift: int = 0, relu: bool = True):
    """Reference for one full (tiled) layer: returns (INT32 acc, INT8 out)."""
    acc = matmul_int32(a, b)
    return acc, post_proc(acc, shift, relu)


def rand_int8(rng: np.random.Generator, shape) -> np.ndarray:
    return rng.integers(INT8_MIN, INT8_MAX + 1, size=shape, dtype=np.int64)
