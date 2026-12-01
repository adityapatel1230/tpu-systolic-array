"""cocotb host driver for tpu_top.

Provides scratchpad writes, command issue with valid/ready handshake, result
read-back, and a software tiler that maps an arbitrary (M x K) @ (K x Nout)
INT8 matrix multiply onto the N x N physical array.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer


def pack(vec, width: int) -> int:
    """Pack a list of signed ints into one little-endian bit vector."""
    mask = (1 << width) - 1
    word = 0
    for i, v in enumerate(vec):
        word |= (int(v) & mask) << (i * width)
    return word


def unpack(word: int, lanes: int, width: int) -> list[int]:
    """Unpack a bit vector into a list of signed ints."""
    mask = (1 << width) - 1
    sign = 1 << (width - 1)
    out = []
    for i in range(lanes):
        v = (word >> (i * width)) & mask
        out.append(v - (1 << width) if v & sign else v)
    return out


@dataclass
class Cmd:
    w_addr: int
    a_addr: int
    o_addr: int
    rows: int
    accumulate: bool = False
    shift: int = 0
    relu: bool = True


class TpuDriver:
    def __init__(self, dut, period_ns: int = 10):
        self.dut = dut
        self.N = int(dut.N.value)
        self.DATA_W = int(dut.DATA_W.value)
        self.ACC_W = int(dut.ACC_W.value)
        self.period_ns = period_ns

    # ------------------------------------------------------------------ setup
    async def start(self):
        d = self.dut
        Clock(d.clk, self.period_ns, unit="ns").start()
        for s in (d.wmem_we, d.amem_we, d.cmd_valid, d.cmd_accumulate, d.cmd_relu):
            s.value = 0
        d.wmem_waddr.value = 0
        d.wmem_wdata.value = 0
        d.amem_waddr.value = 0
        d.amem_wdata.value = 0
        d.out_raddr.value = 0
        d.cmd_w_addr.value = 0
        d.cmd_a_addr.value = 0
        d.cmd_o_addr.value = 0
        d.cmd_rows.value = 0
        d.cmd_shift.value = 0
        await self.reset()

    async def reset(self):
        d = self.dut
        d.rst_n.value = 0
        for _ in range(3):
            await RisingEdge(d.clk)
        d.rst_n.value = 1
        await RisingEdge(d.clk)

    # --------------------------------------------------------- scratchpads
    async def write_weights(self, base: int, rows):
        d = self.dut
        for i, r in enumerate(rows):
            d.wmem_we.value = 1
            d.wmem_waddr.value = base + i
            d.wmem_wdata.value = pack(r, self.DATA_W)
            await RisingEdge(d.clk)
        d.wmem_we.value = 0

    async def write_acts(self, base: int, rows):
        d = self.dut
        for i, r in enumerate(rows):
            d.amem_we.value = 1
            d.amem_waddr.value = base + i
            d.amem_wdata.value = pack(r, self.DATA_W)
            await RisingEdge(d.clk)
        d.amem_we.value = 0

    async def read_rows(self, base: int, count: int):
        """Returns (int8 rows, int32 rows) from the output/accumulator buffers."""
        d = self.dut
        q, acc = [], []
        for i in range(count):
            d.out_raddr.value = base + i
            await Timer(1, unit="ns")
            q.append(unpack(int(d.out_rdata.value), self.N, self.DATA_W))
            acc.append(unpack(int(d.acc_rdata.value), self.N, self.ACC_W))
        return np.array(q, dtype=np.int64), np.array(acc, dtype=np.int64)

    # ------------------------------------------------------------- commands
    async def issue(self, cmd: Cmd):
        """Drive one command; returns once accepted. Returns the number of
        cycles the host was back-pressured (cmd_ready low)."""
        d = self.dut
        d.cmd_valid.value = 1
        d.cmd_w_addr.value = cmd.w_addr
        d.cmd_a_addr.value = cmd.a_addr
        d.cmd_o_addr.value = cmd.o_addr
        d.cmd_rows.value = cmd.rows
        d.cmd_accumulate.value = int(cmd.accumulate)
        d.cmd_shift.value = cmd.shift
        d.cmd_relu.value = int(cmd.relu)
        waited = 0
        while True:
            await ReadOnly()
            accepted = bool(d.cmd_ready.value)
            await RisingEdge(d.clk)
            if accepted:
                break
            waited += 1
        d.cmd_valid.value = 0
        return waited

    async def wait_idle(self, timeout_cycles: int = 1_000_000) -> int:
        d = self.dut
        for n in range(timeout_cycles):
            await ReadOnly()
            if not bool(d.busy.value):
                await RisingEdge(d.clk)
                return n
            await RisingEdge(d.clk)
        raise TimeoutError("TPU did not return to idle")

    def perf(self):
        return int(self.dut.perf_busy_cycles.value), int(self.dut.perf_rows_streamed.value)

    # --------------------------------------------------------------- tiler
    async def matmul(self, a, b, shift: int = 0, relu: bool = True,
                     w_base: int = 0, a_base: int = 0, o_base: int = 0,
                     write_weights: bool = True):
        """Tiled C = post_proc(A @ B) on the N x N array.

        A: (M, K) int8, B: (K, Nout) int8. K and Nout are zero-padded up to a
        multiple of N. Returns (int8 result (M, Nout), int32 acc (M, Nout)).
        """
        N = self.N
        a = np.asarray(a, dtype=np.int64)
        b = np.asarray(b, dtype=np.int64)
        M, K = a.shape
        K2, Nout = b.shape
        assert K == K2
        kt_n = math.ceil(K / N)
        nt_n = math.ceil(Nout / N)
        ap = np.zeros((M, kt_n * N), dtype=np.int64)
        ap[:, :K] = a
        bp = np.zeros((kt_n * N, nt_n * N), dtype=np.int64)
        bp[:K, :Nout] = b

        # activation scratchpad: K-tile kt occupies rows [a_base + kt*M, +M)
        a_rows = [ap[m, kt * N:(kt + 1) * N] for kt in range(kt_n) for m in range(M)]
        await self.write_acts(a_base, a_rows)
        # weight scratchpad: tile (kt, nt) occupies N rows at w_base + (kt*nt_n + nt)*N
        w_rows = [bp[kt * N + r, nt * N:(nt + 1) * N]
                  for kt in range(kt_n) for nt in range(nt_n) for r in range(N)]
        if write_weights:  # skip when the same weights are already resident
            await self.write_weights(w_base, w_rows)

        for nt in range(nt_n):
            for kt in range(kt_n):
                await self.issue(Cmd(
                    w_addr=w_base + (kt * nt_n + nt) * N,
                    a_addr=a_base + kt * M,
                    o_addr=o_base + nt * M,
                    rows=M,
                    accumulate=kt > 0,
                    shift=shift,
                    relu=relu,
                ))
        await self.wait_idle()

        q_all, acc_all = [], []
        for nt in range(nt_n):
            q, acc = await self.read_rows(o_base + nt * M, M)
            q_all.append(q)
            acc_all.append(acc)
        q = np.concatenate(q_all, axis=1)[:, :Nout]
        acc = np.concatenate(acc_all, axis=1)[:, :Nout]
        return q, acc
