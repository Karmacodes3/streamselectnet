"""Train and test StreamSelectNet (GRU / LSTM / plain RNN) on labelled public data.

Task: selective sequencing as "target species vs everything else", decided
from raw signal only. Expects the folder layout made by get_data.sh:

  data/pod5/train/*.pod5   data/train.labels.tsv
  data/pod5/test/*.pod5    data/test.labels.tsv     (ideally another flow cell)

Usage:
  python run_experiment.py --data data --target Escherichia_coli
  python run_experiment.py --synthetic            # quick check without real data

Writes results/<model>.pt and results/results.json, and prints for each model:
  * accuracy after 0.1 ... 1.0 s of signal (balanced test set)
  * precision / recall / F1 for the target at 0.75 s (DeepSelectNet's window
    was 3000 samples = 0.75 s at 4 kHz)
  * early-exit accuracy and mean signal used, at several confidence thresholds
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from collections import Counter

import numpy as np
import torch

import streamselect as ss
import cnn_baseline as cb


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def read_labels(tsv: str) -> dict[str, str]:
    with open(tsv) as f:
        return dict(line.rstrip("\n").split("\t")[:2] for line in f if line.strip())


def load_split(pod5_dir: str, labels: dict[str, str], keep_samples: int,
               cap_per_species: int | None = None):
    """Return (signals, species, sample_rate) for labelled reads in pod5_dir.
    Signals are cut to keep_samples, and at most cap_per_species reads are kept
    per species, to save memory (a 4 GB pod5 can hold hundreds of thousands of reads)."""
    import pod5

    sigs, species, rates = [], [], Counter()
    per_sp = Counter()
    files = sorted(glob.glob(os.path.join(pod5_dir, "*.pod5")))
    if not files:
        raise SystemExit(f"no pod5 files in {pod5_dir}")
    for path in files:
        with pod5.Reader(path) as reader:
            for read in reader.reads(selection=list(labels), missing_ok=True):
                rid = str(read.read_id)
                sp = labels[rid]
                if cap_per_species and per_sp[sp] >= cap_per_species:
                    continue
                if read.num_samples < keep_samples:
                    continue          # too short to use; skip before decoding signal
                per_sp[sp] += 1
                sigs.append(read.signal_pa[:keep_samples].astype(np.float32))
                species.append(sp)
                rates[int(read.run_info.sample_rate)] += 1
    if not sigs:
        raise SystemExit(f"none of the labelled read ids were found in {pod5_dir}")
    return sigs, species, rates.most_common(1)[0][0]


def balance(sigs, y, max_per_class, rng):
    """Downsample so both classes have the same number of reads."""
    idx = {c: [i for i, v in enumerate(y) if v == c] for c in (0, 1)}
    n = min(len(idx[0]), len(idx[1]), max_per_class)
    if n == 0:
        raise SystemExit("one class has no reads - check --target against the label names")
    pick = rng.sample(idx[0], n) + rng.sample(idx[1], n)
    rng.shuffle(pick)
    return [sigs[i] for i in pick], [y[i] for i in pick]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def all_step_probs(model, ds, device):
    model.eval().to(device)
    out, ys = [], []
    for x, y in torch.utils.data.DataLoader(ds, batch_size=256):
        logits, _ = model(x.to(device))
        out.append(logits.softmax(-1).cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def precision_recall(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def early_exit(probs, y, threshold, chunk_steps, min_steps):
    """Same rule as streamselect.classify_stream (decisions only at chunk ends;
    streaming and full-pass outputs are identical), computed in one batch."""
    T = probs.shape[1]
    checks = list(range(chunk_steps - 1, T, chunk_steps))
    conf, cls = probs.max(-1)
    decided_at = torch.full((len(y),), checks[-1], dtype=torch.long)
    done = torch.zeros(len(y), dtype=torch.bool)
    for t in checks:
        if t + 1 < min_steps:
            continue
        hit = (~done) & (conf[:, t] >= threshold)
        decided_at[hit] = t
        done |= hit
    pred = cls[torch.arange(len(y)), decided_at]
    acc = (pred == y).float().mean().item()
    return acc, (decided_at + 1).float().mean().item()


def evaluate(model, ds, sr, device):
    probs, y = all_step_probs(model, ds, device)
    stride = model.total_stride
    res = {"acc_vs_signal": {}}
    for b in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.8, 1.0):
        t = min(int(b * sr) // stride, probs.shape[1]) - 1
        pred = probs[:, t].argmax(-1)
        res["acc_vs_signal"][b] = (pred == y).float().mean().item()
        if b == 0.75:
            res["precision"], res["recall"], res["f1"] = precision_recall(pred, y)
    chunk_steps = int(0.1 * sr) // stride            # 0.1 s chunks, like Read Until
    min_steps = int(0.2 * sr) // stride
    res["early_exit"] = {}
    for thr in (0.8, 0.9, 0.95, 0.99):
        acc, steps = early_exit(probs, y, thr, chunk_steps, min_steps)
        res["early_exit"][thr] = {"acc": acc, "mean_signal_s": steps * stride / sr}
    return res


def print_result(name, r):
    a = r["acc_vs_signal"]
    print(f"\n[{name}] accuracy vs signal: " +
          "  ".join(f"{k:.2f}s={v:.3f}" for k, v in a.items()))
    print(f"[{name}] target @0.75 s: precision {r['precision']:.3f}  "
          f"recall {r['recall']:.3f}  F1 {r['f1']:.3f}")
    for thr, e in r["early_exit"].items():
        print(f"[{name}] early exit @{thr}: acc {e['acc']:.3f}, "
              f"mean signal {e['mean_signal_s']:.2f} s")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--target", help="species name used as the positive class")
    ap.add_argument("--models", nargs="+", default=["gru", "lstm", "rnn"],
                    help="any of: gru lstm rnn cnn  (cnn = DeepSelectNet-style baseline)")
    ap.add_argument("--cnn-windows", type=float, nargs="+", default=[0.3, 0.5, 0.75],
                    help="signal budgets (s) for the CNN; one CNN is trained per budget")
    ap.add_argument("--cnn-lr", type=float, default=1e-3, help="Adam lr for the CNN (paper default)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3, help="peak learning rate (OneCycle)")
    ap.add_argument("--hidden", type=int, default=128,
                    help="RNN hidden size (64 gives ~90K params, matching the CNN)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0],
                    help="train each model once per seed, e.g. --seeds 0 1 2")
    ap.add_argument("--max-per-class", type=int, default=5000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="smoke test, no real data")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ss.PreprocConfig()

    if args.synthetic:
        s, l = ss.synthetic_reads(1400)
        tr_sig, tr_sp = s[:1000], ["A" if v else "B" for v in l[:1000]]
        te_sig, te_sp = s[1000:], ["A" if v else "B" for v in l[1000:]]
        sr, target = 5000, "A"
        args.epochs = min(args.epochs, 3)
    else:
        if not args.target:
            raise SystemExit("--target is required (a species name from the label files)")
        target = args.target
        keep = cfg.trim + 500 + 5000 + 1000
        tr_sig, tr_sp, sr = load_split(os.path.join(args.data, "pod5", "train"),
                                       read_labels(os.path.join(args.data, "train.labels.tsv")),
                                       keep, args.max_per_class)
        te_sig, te_sp, sr_te = load_split(os.path.join(args.data, "pod5", "test"),
                                          read_labels(os.path.join(args.data, "test.labels.tsv")),
                                          keep, args.max_per_class)
        assert sr == sr_te, "train and test sample rates differ"
        print("train species:", dict(Counter(tr_sp)))
        print("test species: ", dict(Counter(te_sp)))
        if target not in tr_sp or target not in te_sp:
            raise SystemExit(f"--target {target!r} not found in both splits; "
                             f"choose one of: {sorted(set(tr_sp) & set(te_sp))}")

    ss.SAMPLE_RATE = sr
    crop = sr // ss.StreamSelectNet().total_stride * ss.StreamSelectNet().total_stride  # 1 s
    print(f"sample rate {sr} Hz, window {crop} samples, target = {target}")

    tr_y = [int(s == target) for s in tr_sp]
    te_y = [int(s == target) for s in te_sp]
    tr_sig, tr_y = balance(tr_sig, tr_y, args.max_per_class, rng)
    te_sig, te_y = balance(te_sig, te_y, args.max_per_class, rng)
    n_val = max(1, len(tr_sig) // 10)
    train_ds = ss.ReadDataset(tr_sig[n_val:], tr_y[n_val:], crop_len=crop, cfg=cfg)
    val_ds = ss.ReadDataset(tr_sig[:n_val], tr_y[:n_val], crop_len=crop, cfg=cfg, train=False)
    test_ds = ss.ReadDataset(te_sig, te_y, crop_len=crop, cfg=cfg, train=False)
    print(f"reads long enough to use - train {len(train_ds)}, val {len(val_ds)}, "
          f"test {len(test_ds)} (balanced, target vs rest)")

    os.makedirs(args.out, exist_ok=True)
    results = {"target": target, "sample_rate": sr, "n_test": len(test_ds), "models": {}}
    for kind in args.models:
        if kind == "cnn":
            for seed in args.seeds:
                for w in args.cnn_windows:
                    n = int(round(w * sr))
                    name = f"cnn_{w:g}s" + ("" if len(args.seeds) == 1 else f"_seed{seed}")
                    print(f"\n=== training {name.upper()} ({n} samples) ===")
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    model = cb.DeepSelectNetCNN(input_len=n)
                    cb.train_cnn(model, train_ds, val_ds, epochs=args.epochs,
                                 batch_size=args.batch_size, lr=args.cnn_lr, device=device)
                    torch.save(model.state_dict(), os.path.join(args.out, f"{name}.pt"))
                    acc, (pred, y) = cb.predict_cnn(model, test_ds, device)
                    p, r, f1 = precision_recall(pred, y)
                    res = {"window_s": w, "acc": acc, "precision": p, "recall": r, "f1": f1,
                           "params": sum(q.numel() for q in model.parameters()),
                           "seed": seed, "lr": args.cnn_lr, "epochs": args.epochs}
                    results["models"][name] = res
                    print(f"[{name.upper()}] accuracy {acc:.3f}  precision {p:.3f}  "
                          f"recall {r:.3f}  F1 {f1:.3f}  ({res['params']:,} params)")
                    with open(os.path.join(args.out, "results.json"), "w") as f:
                        json.dump(results, f, indent=2)
            continue
        for seed in args.seeds:
            name = (kind if args.hidden == 128 else f"{kind}_h{args.hidden}") + \
                ("" if len(args.seeds) == 1 else f"_seed{seed}")
            print(f"\n=== training {name.upper()} ===")
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ss.StreamSelectNet(n_classes=2, rnn_type=kind, hidden=args.hidden)
            ss.train(model, train_ds, val_ds, epochs=args.epochs,
                     batch_size=args.batch_size, lr=args.lr, device=device)
            torch.save(model.state_dict(), os.path.join(args.out, f"{name}.pt"))
            r = evaluate(model, test_ds, sr, device)
            r["params"] = sum(p.numel() for p in model.parameters())
            r["seed"], r["lr"], r["epochs"] = seed, args.lr, args.epochs
            results["models"][name] = r
            print_result(name.upper(), r)
            with open(os.path.join(args.out, "results.json"), "w") as f:
                json.dump(results, f, indent=2)   # save after every model

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {args.out}/results.json")


if __name__ == "__main__":
    main()
