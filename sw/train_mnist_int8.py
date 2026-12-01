#!/usr/bin/env python3
"""Train a 2-layer MLP on MNIST, quantize it to INT8, and export .hex files
that the TPU testbench runs on the simulated hardware.

    784 --(W1, INT8)--> ReLU + >>shift1 --> 64 (INT8) --(W2, INT8)--> 10 logits (INT32)

Hardware-friendly choices:
  * no biases (the array computes pure A @ B),
  * symmetric per-tensor INT8 weights,
  * input pixels quantized as pixel >> 1  (0..127, fits signed INT8),
  * hidden requantization is a power-of-two right shift (what post_proc does),
  * final layer is read back as raw INT32 accumulators and arg-maxed.

Only NumPy is needed. The MNIST files are fetched from a GitHub mirror and
checked against the official SHA-256 digests.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tb"))
from golden_model import matmul_int32, post_proc  # noqa: E402

MIRROR = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


# ------------------------------------------------------------------ data
def fetch(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = data_dir / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(MIRROR + name, path)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != digest:
            raise RuntimeError(f"checksum mismatch for {name}")


def load_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(data_dir: Path):
    fetch(data_dir)
    xtr = load_idx(data_dir / "train-images-idx3-ubyte.gz").reshape(-1, 784)
    ytr = load_idx(data_dir / "train-labels-idx1-ubyte.gz").astype(np.int64)
    xte = load_idx(data_dir / "t10k-images-idx3-ubyte.gz").reshape(-1, 784)
    yte = load_idx(data_dir / "t10k-labels-idx1-ubyte.gz").astype(np.int64)
    return xtr, ytr, xte, yte


def quantize_input(pixels: np.ndarray) -> np.ndarray:
    """uint8 pixel -> signed INT8 in [0, 127]."""
    return (pixels.astype(np.int64) >> 1)


# ------------------------------------------------------------------ float model
def train(x: np.ndarray, y: np.ndarray, hidden: int, epochs: int, seed: int):
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, np.sqrt(2 / 784), (784, hidden)).astype(np.float32)
    w2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 10)).astype(np.float32)
    params = [w1, w2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, b1, b2, eps, t = 1e-3, 0.9, 0.999, 1e-8, 0
    onehot = np.eye(10, dtype=np.float32)[y]
    n = len(x)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            xb, yb = x[idx], onehot[idx]
            h_pre = xb @ w1
            h = np.maximum(h_pre, 0)
            logits = h @ w2
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=1, keepdims=True)
            d_logits = (p - yb) / len(idx)
            g2 = h.T @ d_logits
            d_h = (d_logits @ w2.T) * (h_pre > 0)
            g1 = xb.T @ d_h
            t += 1
            for j, g in enumerate((g1, g2)):
                m[j] = b1 * m[j] + (1 - b1) * g
                v[j] = b2 * v[j] + (1 - b2) * g * g
                mh = m[j] / (1 - b1 ** t)
                vh = v[j] / (1 - b2 ** t)
                params[j] -= lr * mh / (np.sqrt(vh) + eps)
        acc = (np.argmax(np.maximum(x[:10000] @ w1, 0) @ w2, axis=1) == y[:10000]).mean()
        print(f"epoch {ep + 1}/{epochs}  train-subset acc {acc:.4f}")
    return w1, w2


# ------------------------------------------------------------------ quantization
def quantize_weights(w: np.ndarray):
    scale = np.abs(w).max() / 127.0
    q = np.clip(np.round(w / scale), -128, 127).astype(np.int64)
    return q, float(scale)


def int8_forward(x_q, w1_q, w2_q, shift1):
    """Bit-exact INT8 inference using the same golden model as the RTL tests."""
    h_q = post_proc(matmul_int32(x_q, w1_q), shift1, relu=True)
    logits = matmul_int32(h_q, w2_q)
    return h_q, logits


# ------------------------------------------------------------------ export
def write_hex(path: Path, mat: np.ndarray) -> None:
    """One matrix row per line, two hex digits (two's complement) per INT8."""
    with open(path, "w") as f:
        for row in np.asarray(mat, dtype=np.int64):
            f.write("".join(f"{int(v) & 0xFF:02x}" for v in row) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "mnist")
    ap.add_argument("--out", type=Path, default=ROOT / "sw" / "export")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export-images", type=int, default=1000)
    args = ap.parse_args()

    xtr_u8, ytr, xte_u8, yte = load_mnist(args.data)
    s_x = 1.0 / 127.0
    xtr = quantize_input(xtr_u8).astype(np.float32) * s_x
    xte_q = quantize_input(xte_u8)
    xte = xte_q.astype(np.float32) * s_x

    w1, w2 = train(xtr, ytr, args.hidden, args.epochs, args.seed)
    float_acc = float((np.argmax(np.maximum(xte @ w1, 0) @ w2, axis=1) == yte).mean())

    w1_q, s_w1 = quantize_weights(w1)
    w2_q, s_w2 = quantize_weights(w2)

    # choose the hidden-layer shift from training-set statistics (calibration)
    calib = quantize_input(xtr_u8[:5000])
    acc1 = np.maximum(matmul_int32(calib, w1_q), 0)
    p999 = float(np.percentile(acc1[acc1 > 0], 99.9))
    shift1 = max(0, int(np.ceil(np.log2(p999 / 127.0))))

    _, logits = int8_forward(xte_q, w1_q, w2_q, shift1)
    int8_acc = float((np.argmax(logits, axis=1) == yte).mean())

    print(f"float32 test accuracy : {float_acc * 100:.2f}%")
    print(f"INT8    test accuracy : {int8_acc * 100:.2f}%  (hidden shift = {shift1})")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_hex(out / "w1.hex", w1_q)                    # 784 x hidden
    write_hex(out / "w2.hex", w2_q)                    # hidden x 10
    n = args.export_images
    write_hex(out / "test_images.hex", xte_q[:n])      # n x 784
    (out / "test_labels.txt").write_text("\n".join(str(int(v)) for v in yte[:n]) + "\n")
    meta = {
        "layers": [[784, args.hidden], [args.hidden, 10]],
        "input_quant": "int8 = uint8_pixel >> 1",
        "w1_scale": s_w1, "w2_scale": s_w2, "x_scale": s_x,
        "hidden_shift": shift1,
        "float32_test_accuracy": float_acc,
        "int8_test_accuracy": int8_acc,
        "int8_test_accuracy_first_n": float((np.argmax(logits[:n], axis=1) == yte[:n]).mean()),
        "exported_images": n,
        "seed": args.seed, "epochs": args.epochs,
    }
    (out / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"exported to {out}")


if __name__ == "__main__":
    main()
