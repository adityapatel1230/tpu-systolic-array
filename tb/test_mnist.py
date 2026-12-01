"""Test 5: quantized 2-layer MLP inference on MNIST, run on the simulated TPU.

Layer 1: 784 -> 64, INT8 x INT8 -> INT32, fused ReLU + >>shift -> INT8
Layer 2:  64 -> 10, INT8 x INT8 -> INT32 logits (read from the accumulator buffer)

Pass criteria:
  * every hidden activation and every logit is bit-exact with the NumPy golden model
  * hardware predictions == golden INT8 predictions
  * hardware classification accuracy > 95%
"""
import json
import os
from pathlib import Path

import cocotb
import numpy as np

from golden_model import matmul_int32, post_proc
from tpu_driver import TpuDriver

EXPORT = Path(__file__).resolve().parent.parent / "sw" / "export"


def read_hex(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text().split():
        b = np.frombuffer(bytes.fromhex(line), dtype=np.int8).astype(np.int64)
        rows.append(b)
    return np.array(rows)


@cocotb.test()
async def test_mnist_inference(dut):
    meta = json.loads((EXPORT / "model.json").read_text())
    w1 = read_hex(EXPORT / "w1.hex")
    w2 = read_hex(EXPORT / "w2.hex")
    images = read_hex(EXPORT / "test_images.hex")
    labels = np.array([int(v) for v in (EXPORT / "test_labels.txt").read_text().split()])
    shift1 = int(meta["hidden_shift"])

    n_images = min(int(os.environ.get("MNIST_IMAGES", "100")), len(images))
    batch = 100
    tpu = TpuDriver(dut)
    await tpu.start()

    hidden = w1.shape[1]
    W2_BASE = 8192 - 256     # layer-2 tiles live above layer-1 tiles
    A2_BASE = 12288          # layer-2 activations
    O2_BASE = 1024           # layer-2 results

    hw_pred, gold_pred = [], []
    busy0, rows0 = tpu.perf()
    for start in range(0, n_images, batch):
        x = images[start:start + batch]
        first = start == 0
        # ---------------- layer 1 on hardware ----------------
        h_hw, _ = await tpu.matmul(x, w1, shift=shift1, relu=True,
                                   w_base=0, a_base=0, o_base=0, write_weights=first)
        h_gold = post_proc(matmul_int32(x, w1), shift1, relu=True)
        assert np.array_equal(h_hw, h_gold), f"hidden layer mismatch in batch @ {start}"
        # ---------------- layer 2 on hardware ----------------
        _, logits_hw = await tpu.matmul(h_hw, w2, shift=0, relu=False,
                                        w_base=W2_BASE, a_base=A2_BASE, o_base=O2_BASE,
                                        write_weights=first)
        logits_gold = matmul_int32(h_gold, w2)
        assert np.array_equal(logits_hw, logits_gold), f"logit mismatch in batch @ {start}"
        hw_pred.append(np.argmax(logits_hw, axis=1))
        gold_pred.append(np.argmax(logits_gold, axis=1))
        dut._log.info("images %d-%d: bit-exact, running hw accuracy %.2f%%", start,
                      start + len(x) - 1,
                      100 * (np.concatenate(hw_pred) == labels[:start + len(x)]).mean())
    busy1, rows1 = tpu.perf()

    hw_pred = np.concatenate(hw_pred)
    gold_pred = np.concatenate(gold_pred)
    acc = float((hw_pred == labels[:n_images]).mean())
    macs = n_images * (784 * hidden + hidden * 10)
    cycles = busy1 - busy0
    assert np.array_equal(hw_pred, gold_pred)
    dut._log.info("MNIST: %d images, hardware accuracy %.2f%% (golden INT8 %.2f%%, float32 on full "
                  "test set %.2f%%), %d useful MACs in %d array-busy cycles (%.1f MACs/cycle)",
                  n_images, 100 * acc, 100 * float((gold_pred == labels[:n_images]).mean()),
                  100 * meta["float32_test_accuracy"], macs, cycles, macs / cycles)
    out = os.environ.get("PERF_OUT")
    if out:
        with open(out, "a") as f:
            f.write(f"mnist images={n_images} hw_acc={100 * acc:.2f} macs={macs} cycles={cycles}\n")
    assert acc > 0.95, f"accuracy {acc:.3f} below 95%"
