"""DeepSelectNet-style CNN baseline, ported from the authors' Keras code
(github.com/AnjanaSenanayake/DeepSelectNet, core/ResNet.py) to PyTorch.

Faithful to the original:
  * Conv1D(20, k=19, stride 3, causal) + BN + ReLU + MaxPool(2)
  * 4 stages with 20 / 30 / 45 / 67 filters, 2 blocks each, strides 1/2/2/2,
    including the original's extra strided 1x1 "downsample" conv on the main
    path (the Keras code has no residual addition despite the name "ResNet")
  * dropout 0.1 between stages, flatten (no global pooling) -> dense
  * Adam with default learning rate (1e-3), cross-entropy loss
Differences (stated so the comparison is clear):
  * same preprocessing as StreamSelectNet (median/MAD normalisation with
    clipping), so the comparison isolates the architecture
  * the original's Gaussian-noise batch augmentation is not reproduced
  * window length is a parameter: the paper used 3000 samples at 4 kHz
    (0.75 s); here 0.75 s at 5 kHz = 3750 samples
Because it flattens a fixed-size feature map, the CNN only works on its
training window length: each signal budget needs its own trained model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv(nn.Module):
    """Keras padding='causal': left-pad by k-1, then a normal strided conv."""

    def __init__(self, cin, cout, k, stride=1):
        super().__init__()
        self.pad = k - 1
        self.conv = nn.Conv1d(cin, cout, k, stride=stride)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


def cbr(cin, cout, k, stride=1, act=True):
    layers = [CausalConv(cin, cout, k, stride), nn.BatchNorm1d(cout)]
    if act:
        layers.append(nn.ReLU())
    return layers


class DSNStage(nn.Module):
    """One make_layer() call from the original code."""

    def __init__(self, cin, filters, blocks, stride):
        super().__init__()
        down = stride != 1 or filters != 20
        layers = cbr(cin, filters, 1) + cbr(filters, filters, 3, stride) + \
            cbr(filters, filters, 1, act=False)
        if down:   # 'valid' 1x1 strided conv applied to the main path
            layers += [nn.Conv1d(filters, filters, 1, stride=stride), nn.BatchNorm1d(filters)]
        layers.append(nn.ReLU())
        for _ in range(1, blocks):
            layers += cbr(filters, filters, 1) + cbr(filters, filters, 3) + cbr(filters, filters, 1)
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class DeepSelectNetCNN(nn.Module):
    def __init__(self, input_len: int, n_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_len = input_len
        self.features = nn.Sequential(
            *cbr(1, 20, 19, stride=3), nn.MaxPool1d(2, 2),
            nn.Dropout(dropout), DSNStage(20, 20, 2, 1),
            nn.Dropout(dropout), DSNStage(20, 30, 2, 2),
            nn.Dropout(dropout), DSNStage(30, 45, 2, 2),
            nn.Dropout(dropout), DSNStage(45, 67, 2, 2),
        )
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, input_len)).numel()
        self.head = nn.Linear(n_flat, n_classes)

    def forward(self, x):            # x: (B, input_len)
        return self.head(self.features(x.unsqueeze(1)).flatten(1))


def train_cnn(model, train_ds, val_ds=None, epochs=20, batch_size=64, lr=1e-3, device="cpu"):
    model.to(device)
    n = model.input_len
    dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x[:, :n].to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        msg = f"epoch {ep + 1}: loss {tot / len(dl):.4f}"
        if val_ds is not None:
            acc, _ = predict_cnn(model, val_ds, device)
            msg += f"  val acc {acc:.3f}"
        print(msg)
    return model


@torch.no_grad()
def predict_cnn(model, ds, device="cpu"):
    model.eval().to(device)
    preds, ys = [], []
    for x, y in torch.utils.data.DataLoader(ds, batch_size=256):
        preds.append(model(x[:, :model.input_len].to(device)).argmax(-1).cpu())
        ys.append(y)
    preds, ys = torch.cat(preds), torch.cat(ys)
    return (preds == ys).float().mean().item(), (preds, ys)
