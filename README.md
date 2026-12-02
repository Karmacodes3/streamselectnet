# StreamSelectNet

**Streaming recurrent networks for early-exit raw-signal classification in nanopore selective sequencing**

StreamSelectNet classifies Oxford Nanopore reads directly from their raw current signal, *while the read is still being sequenced*, so that unwanted reads can be ejected early (selective sequencing / adaptive sampling). Unlike fixed-window CNN classifiers such as SquiggleNet and DeepSelectNet, it is a **causal, streaming GRU** that produces a decision after every 2 ms of signal and stops as soon as it is confident (**early exit**). One model therefore serves every decision time.

![Accuracy vs signal used](figures/accuracy_vs_signal.png)

## Key results (single runs, see [REPORT.md](REPORT.md))

Task: *Limosilactobacillus fermentum* vs all other species, ZymoBIOMICS mock community, R10.4.1 (5 kHz), **trained on one flow cell, tested on another**.

| Model | Params | Acc @ 0.3 s | Acc @ 0.5 s | Acc @ 0.75 s | Early exit (threshold 0.95) |
|---|---|---|---|---|---|
| **GRU-64 (StreamSelectNet)** | 90K | **91.2%** | **94.3%** | **95.2%** | **95.2% using 0.41 s** |
| GRU-128 | 214K | 91.9% | 94.1% | 94.9% | 94.5% using 0.35 s |
| LSTM-128 | 272K | 88.1% | 92.5% | 94.2% | 94.2% using 0.48 s |
| Vanilla RNN-128 | 98K | 57.5% | 57.7% | 58.3% | fails to learn |
| DeepSelectNet-style CNN* | 88K | 85.8% | 91.5% | 92.5% | not possible (one model per window) |

\* PyTorch port of the DeepSelectNet architecture from the authors' code, trained 100 epochs per window.

## Repository contents

| File | Purpose |
|---|---|
| `streamselect.py` | Model (causal conv stem + GRU/LSTM/RNN), preprocessing, early-exit loss, training, streaming inference |
| `cnn_baseline.py` | DeepSelectNet-style CNN baseline (ported from the original Keras code) |
| `run_experiment.py` | Train + evaluate models on labelled POD5 data; writes `results.json` |
| `summarize_results.py` | Mean ± SD tables (`summary.md`) and accuracy-vs-signal chart from result folders |
| `get_data_16s.sh` | Downloads the public ONT `zymo_16s_2025.09` raw data + Emu labels |
| `emu_labels.py` | Per-read species labels from Emu read-assignment files |
| `make_labels.py` | Alternative: per-read labels from a Dorado BAM aligned to species references |
| `results/` | `results.json` from the runs reported in REPORT.md |

## Setup (Linux or Windows + WSL2/Ubuntu)

```bash
git clone https://github.com/<your-username>/streamselectnet.git
cd streamselectnet
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

An NVIDIA GPU is optional (the code uses it automatically); everything also runs on CPU, more slowly.

## Data (public, no account needed)

```bash
bash get_data_16s.sh          # ~8 GB: two POD5 files (train / test flow cells) + Emu labels
cut -f2 data/labels.tsv | sort | uniq -c | sort -rn   # species and read counts
```

Data source: ONT Open Data, `s3://ont-open-data/zymo_16s_2025.09` (MSplus community; train flow cell FBB32095, test flow cell FBC68936).

## Reproduce the experiments

```bash
T=Limosilactobacillus_fermentum

# Quick self-test (synthetic data, no download needed)
python run_experiment.py --synthetic

# GRU vs LSTM vs vanilla RNN (hidden 128)
python run_experiment.py --data data --target $T --epochs 20 --max-per-class 3000 --out results/compare_rnn

# Parameter-matched GRU (90K params)
python run_experiment.py --data data --target $T --models gru --hidden 64 --epochs 20 --max-per-class 3000 --out results/gru_h64

# DeepSelectNet-style CNN, one model per window (0.3 / 0.5 / 0.75 s)
python run_experiment.py --data data --target $T --models cnn --epochs 100 --max-per-class 3000 --out results/cnn_100ep

# Multiple seeds, then summary table + chart
python run_experiment.py --data data --target $T --models gru lstm --hidden 64 --seeds 0 1 2 --epochs 20 --max-per-class 3000 --out results/seeds_rnn
python summarize_results.py results/seeds_rnn results/cnn_100ep
```

Useful options: `--models gru lstm rnn cnn`, `--hidden`, `--epochs`, `--lr`, `--seeds`, `--max-per-class` (reads loaded per species; lower it if memory is short), `--cnn-windows`.

## How it works

1. **Preprocessing**: skip the first 0.3 s of each read (adapter region); normalise with median/MAD from a 0.2 s calibration window; clip outliers. Statistics are fixed after the calibration window, so training matches real-time use.
2. **Causal convolutional stem**: 4 causal conv layers, 5 kHz → 500 steps/s.
3. **Recurrent layer**: 2-layer GRU (or LSTM / vanilla RNN), state carried between 0.1 s chunks. Streaming and full-sequence outputs are identical (tested).
4. **Per-step head** trained with a weighted cross-entropy at every step, so early predictions are usable.
5. **Early exit**: stop at the first 0.1 s chunk boundary where confidence ≥ threshold.

## Status and limitations

Results are single runs on one dataset (16S amplicons) and one target; see the limitations section of [REPORT.md](REPORT.md). Planned: more datasets (whole-genome / metagenomic), multiple seeds, basecall-and-align (Readfish-style) baseline, CPU real-time benchmarks, enrichment simulation, and a spiking (neuromorphic) version of the GRU.

## Related work

- SquiggleNet: Bao et al., *Genome Biology* (2021)
- DeepSelectNet: Senanayake et al., *BMC Bioinformatics* 24 (2023), doi:10.1186/s12859-023-05151-0, code: github.com/AnjanaSenanayake/DeepSelectNet

## License

MIT, see [LICENSE](LICENSE).
