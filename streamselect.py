"""
StreamSelectNet: a streaming conv + GRU classifier for nanopore selective sequencing.

Design goals (vs. SquiggleNet / DeepSelectNet, which are fixed-window 1-D CNNs):
  * Causal and streaming: the model consumes raw signal chunk by chunk and keeps
    a small state per channel, so it can be run as data arrives from the pore.
  * Early exit: it emits a class prediction after every time step; inference
    stops as soon as confidence crosses a threshold.
  * Same results streamed or all at once: feeding the read in chunks gives
    exactly the same outputs as one full forward pass (tested below).

Architecture
  raw pA (5 kHz) -> streaming normalisation (median/MAD from a calibration window,
  clipped) -> causal conv stem (total stride 10 -> 500 steps/s) -> 2-layer GRU
  -> linear head at every step -> softmax -> early-exit rule.

Requires: torch, numpy. Optional: pod5 (to load real reads).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 5000  # Hz, R10.4.1. Use 4000 for R9.4.1 data.


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

@dataclass
class PreprocConfig:
    trim: int = 1500        # samples skipped at read start (adapter / stall region)
    calib_len: int = 1000   # samples used to estimate median/MAD (0.2 s at 5 kHz)
    clip: float = 3.5       # clip normalised signal to +/- clip (outlier removal)


def normalise(signal: np.ndarray, cfg: PreprocConfig) -> np.ndarray:
    """Median/MAD normalisation using only the first `calib_len` samples.

    Only the calibration window is used for the statistics, so the
    same function works in real time (stats are fixed once the first
    calib_len samples have arrived), and training matches inference.
    """
    x = signal.astype(np.float32)
    calib = x[: cfg.calib_len]
    med = np.median(calib)
    mad = np.median(np.abs(calib - med)) * 1.4826 + 1e-6
    x = (x - med) / mad
    return np.clip(x, -cfg.clip, cfg.clip)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    """Causal strided conv that can run on chunks with a cached left context.

    With left padding p = k - s, output t covers inputs [t*s - p, t*s + s), so
    T input samples (T divisible by s) give exactly T/s outputs, and chunked
    processing gives the same result as processing the full sequence.
    """

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1):
        super().__init__()
        assert k >= stride
        self.k, self.stride, self.pad = k, stride, k - stride
        self.cin = cin
        self.conv = nn.Conv1d(cin, cout, k, stride=stride)

    def forward(self, x: torch.Tensor, cache: torch.Tensor | None = None):
        # x: (B, C, T)
        if cache is None:
            cache = x.new_zeros(x.shape[0], self.cin, self.pad)
        x = torch.cat([cache, x], dim=-1)
        new_cache = x[..., x.shape[-1] - self.pad:] if self.pad > 0 else x[..., :0]
        return self.conv(x), new_cache


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.conv = CausalConv1d(cin, cout, k, stride)
        self.bn = nn.BatchNorm1d(cout)  # per-channel affine at inference -> stream-safe

    def forward(self, x, cache=None):
        y, cache = self.conv(x, cache)
        return F.silu(self.bn(y)), cache


class StreamSelectNet(nn.Module):
    RNN_TYPES = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}

    def __init__(self, n_classes: int = 2, hidden: int = 128, gru_layers: int = 2,
                 dropout: float = 0.1, rnn_type: str = "gru"):
        super().__init__()
        # Stem: local k-mer-scale features, downsample 5 kHz -> 500 steps/s.
        self.stem = nn.ModuleList([
            ConvBlock(1, 16, k=5, stride=1),
            ConvBlock(16, 32, k=5, stride=1),
            ConvBlock(32, 64, k=10, stride=5),
            ConvBlock(64, 64, k=4, stride=2),
        ])
        self.total_stride = 10
        # Recurrent layer: "gru" (default), "lstm", or "rnn" (vanilla tanh RNN).
        # All are RNNs; hidden state is carried across chunks for streaming.
        self.gru = self.RNN_TYPES[rnn_type](64, hidden, num_layers=gru_layers,
                                            batch_first=True,
                                            dropout=dropout if gru_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)
        self._init_recurrent(rnn_type, hidden)

    def _init_recurrent(self, rnn_type: str, hidden: int):
        """Standard recurrent initialisation, applied the same way to all types:
        orthogonal recurrent weights (per gate), Xavier input weights, zero
        biases, and forget-gate bias = 1 for LSTM. PyTorch's default uniform
        init often leaves LSTMs and plain RNNs stuck on long sequences
        (here 500 steps per second of signal)."""
        for name, p in self.gru.named_parameters():
            if "weight_hh" in name:
                for chunk in p.data.split(hidden, 0):
                    nn.init.orthogonal_(chunk)
            elif "weight_ih" in name:
                for chunk in p.data.split(hidden, 0):
                    nn.init.xavier_uniform_(chunk)
            elif "bias" in name:
                nn.init.zeros_(p)
                if rnn_type == "lstm" and "bias_ih" in name:
                    p.data[hidden:2 * hidden] = 1.0   # gate order i, f, g, o

    def forward(self, x: torch.Tensor, state: dict | None = None):
        """x: (B, T) normalised signal, T divisible by total_stride.

        Returns logits (B, T/stride, n_classes) - one prediction per step - and
        the new state for continuing on the next chunk.
        """
        assert x.shape[-1] % self.total_stride == 0, "chunk length must be divisible by 10"
        state = state or {}
        caches = state.get("conv", [None] * len(self.stem))
        h = state.get("h")

        y = x.unsqueeze(1)
        new_caches = []
        for block, c in zip(self.stem, caches):
            y, c = block(y, c)
            new_caches.append(c)
        y = y.transpose(1, 2)                      # (B, T', 64)
        y, h = self.gru(y, h)
        logits = self.head(self.drop(y))
        return logits, {"conv": new_caches, "h": h}


# ---------------------------------------------------------------------------
# Loss: train every time step so early predictions are usable
# ---------------------------------------------------------------------------

def early_exit_loss(logits: torch.Tensor, labels: torch.Tensor, min_steps: int = 20,
                    ramp: float = 1.0) -> torch.Tensor:
    """Cross-entropy at every step after `min_steps`.

    Step weights increase linearly from 1 to 1 + ramp, so the model is
    pushed to be right early but is judged mostly on later, better-informed steps.
    """
    B, T, C = logits.shape
    logits = logits[:, min_steps:]
    T2 = logits.shape[1]
    ce = F.cross_entropy(logits.reshape(-1, C), labels.repeat_interleave(T2),
                         reduction="none").view(B, T2)
    w = torch.linspace(1.0, 1.0 + ramp, T2, device=logits.device)
    return (ce * w).sum(1).div(w.sum()).mean()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class ReadDataset(torch.utils.data.Dataset):
    """Raw signals + integer labels -> normalised fixed-length crops.

    crop_len: samples per training example (5000 = 1 s at 5 kHz).
    jitter:   random start offset after the trim, as augmentation. Kept small,
              because in real use the model always sees the read start.
    """

    def __init__(self, signals: list[np.ndarray], labels: list[int],
                 crop_len: int = 5000, jitter: int = 500,
                 cfg: PreprocConfig = PreprocConfig(), train: bool = True):
        need = cfg.trim + jitter + crop_len
        keep = [i for i, s in enumerate(signals) if len(s) >= need]
        self.signals = [signals[i] for i in keep]
        self.labels = [labels[i] for i in keep]
        self.crop_len, self.jitter, self.cfg, self.train = crop_len, jitter, cfg, train

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, i):
        s = self.signals[i]
        off = self.cfg.trim + (np.random.randint(0, self.jitter + 1) if self.train else 0)
        x = normalise(s[off: off + self.crop_len], self.cfg)
        return torch.from_numpy(x), torch.tensor(self.labels[i])


def load_pod5_by_class(files_by_class: dict[str, list[str]], max_reads: int | None = None):
    """Load reads from POD5 files, one list of files per class label.

    Example: load_pod5_by_class({"human": ["h.pod5"], "bacteria": ["b.pod5"]})
    Returns signals (pA, float32), integer labels and the class-name list.
    """
    import pod5  # pip install pod5

    names = list(files_by_class)
    signals, labels = [], []
    for li, name in enumerate(names):
        n = 0
        for path in files_by_class[name]:
            with pod5.Reader(path) as reader:
                for read in reader.reads():
                    signals.append(read.signal_pa.astype(np.float32))
                    labels.append(li)
                    n += 1
                    if max_reads and n >= max_reads:
                        break
            if max_reads and n >= max_reads:
                break
    return signals, labels, names


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train(model, train_ds, val_ds=None, epochs=10, batch_size=64, lr=2e-3, device="cpu"):
    model.to(device)
    dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                     drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                total_steps=epochs * len(dl))
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = early_exit_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        msg = f"epoch {ep + 1}: loss {tot / len(dl):.4f}"
        if val_ds is not None:
            curve = accuracy_vs_signal(model, val_ds, device=device)
            msg += "  acc@" + " ".join(f"{t:.1f}s={a:.3f}" for t, a in curve[::2])
        print(msg)
    return model


@torch.no_grad()
def accuracy_vs_signal(model, ds, budgets_s=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0),
                       device="cpu"):
    """Accuracy when forced to decide after a given amount of signal (seconds)."""
    model.eval().to(device)
    dl = torch.utils.data.DataLoader(ds, batch_size=256)
    correct = np.zeros(len(budgets_s))
    n = 0
    for x, y in dl:
        logits, _ = model(x.to(device))
        for j, b in enumerate(budgets_s):
            step = min(int(b * SAMPLE_RATE) // model.total_stride, logits.shape[1]) - 1
            correct[j] += (logits[:, step].argmax(-1).cpu() == y).sum().item()
        n += len(y)
    return list(zip(budgets_s, correct / n))


@torch.no_grad()
def classify_stream(model, signal: np.ndarray, cfg: PreprocConfig = PreprocConfig(),
                    chunk: int = 500, threshold: float = 0.95,
                    min_samples: int = 1000, max_samples: int = 5000):
    """Real-time style decision for one read.

    Feeds the read chunk by chunk (500 samples = 0.1 s, like a Read Until
    chunk). Normalisation stats are fixed from the first calib_len samples
    after the trim. Returns (class, confidence, samples_used).
    """
    model.eval()
    x = signal[cfg.trim: cfg.trim + max_samples]
    x = normalise(x, cfg)
    state, used = None, 0
    probs = None
    for start in range(0, len(x) - chunk + 1, chunk):
        logits, state = model(torch.from_numpy(x[start:start + chunk])[None], state)
        probs = logits[0, -1].softmax(-1)
        used = start + chunk
        if used >= min_samples and probs.max() >= threshold:
            break
    if probs is None:
        return None, 0.0, 0
    return int(probs.argmax()), float(probs.max()), used


# ---------------------------------------------------------------------------
# Self-test with synthetic squiggles
# ---------------------------------------------------------------------------

def synthetic_reads(n, n_classes=2, length=8000, seed=0):
    """Toy squiggles: piecewise-constant levels from one shared k-mer level
    table. Each class has its own short level *motifs* (orderings of shared
    levels), sprinkled into otherwise random sequence, so classes differ in
    temporal pattern, not in which levels occur. Plus noise and per-read
    scale/offset. They only check that the code runs and learns; this is
    not a benchmark."""
    rng = np.random.default_rng(seed)
    levels = rng.normal(90, 15, 64)
    motifs = [[rng.integers(64, size=6) for _ in range(8)] for _ in range(n_classes)]
    sigs, labels = [], []
    for _ in range(n):
        c = rng.integers(n_classes)
        out, t = [], 0
        while t < length:
            if rng.random() < 0.15:
                ks = motifs[c][rng.integers(8)]
            else:
                ks = [rng.integers(64)]
            for k in ks:
                dwell = rng.integers(8, 40)
                out.append(np.full(dwell, levels[k]))
                t += dwell
        s = np.concatenate(out)[:length] + rng.normal(0, 2.5, length)
        s = s * rng.uniform(0.9, 1.1) + rng.uniform(-5, 5)  # per-read scale/offset
        sigs.append(s.astype(np.float32))
        labels.append(int(c))
    return sigs, labels


if __name__ == "__main__":
    torch.manual_seed(0)
    model = StreamSelectNet(n_classes=2)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")

    # 1) Streaming gives the same output as a full forward pass.
    model.eval()
    x = torch.randn(3, 5000)
    full, _ = model(x)
    state, parts = None, []
    for i in range(0, 5000, 500):
        out, state = model(x[:, i:i + 500], state)
        parts.append(out)
    diff = (full - torch.cat(parts, 1)).abs().max().item()
    print(f"stream vs full max abs diff: {diff:.2e}")
    assert diff < 1e-4
    for kind in ("lstm", "rnn"):
        m = StreamSelectNet(rnn_type=kind).eval()
        full, _ = m(x)
        state, parts = None, []
        for i in range(0, 5000, 500):
            out, state = m(x[:, i:i + 500], state)
            parts.append(out)
        d = (full - torch.cat(parts, 1)).abs().max().item()
        print(f"{kind}: {sum(p.numel() for p in m.parameters()):,} params, "
              f"stream diff {d:.2e}")
        assert d < 1e-4

    # 2) Learns on toy data.
    sigs, labels = synthetic_reads(1200)
    tr = ReadDataset(sigs[:1000], labels[:1000])
    va = ReadDataset(sigs[1000:], labels[1000:], train=False)
    train(model, tr, va, epochs=6, batch_size=32)

    # 3) Early-exit decisions on held-out reads.
    used, ok = [], 0
    for s, y in zip(sigs[1000:], labels[1000:]):
        c, p, u = classify_stream(model, s, threshold=0.95)
        ok += c == y
        used.append(u)
    print(f"early-exit accuracy {ok / 200:.3f}, mean signal used "
          f"{np.mean(used) / SAMPLE_RATE:.2f} s")
