# StreamSelectNet: Streaming Recurrent Networks for Early-Exit Raw-Signal Classification in Nanopore Selective Sequencing

*Project report, December 2026*

---

## Abstract

Nanopore selective sequencing (adaptive sampling) rejects unwanted DNA molecules while they are being sequenced, which requires a fast decision from the first fraction of a second of raw current signal. Published deep-learning classifiers for this task, SquiggleNet and DeepSelectNet, are fixed-window convolutional networks (CNNs): each model sees one window length and must wait for it. We present **StreamSelectNet**, a causal convolutional stem followed by a gated recurrent unit (GRU) that processes the signal as it arrives, outputs a class probability every 2 ms, and stops as soon as it is confident (*early exit*). On public R10.4.1 data from a ZymoBIOMICS mock community (16S/ITS amplicons), trained on one flow cell and tested on another, a 90K-parameter StreamSelectNet reached **95.2 % accuracy at 0.75 s** of signal and, with early exit, **95.2 % using on average 0.41 s**. A parameter-matched port of the DeepSelectNet CNN reached 92.5 % at 0.75 s and 85.8 % at 0.3 s (vs 91.2 % for the GRU). Gated recurrence was essential: a vanilla RNN failed to learn, while GRU and LSTM both succeeded, the GRU learning faster and deciding earlier. All results are single runs on one dataset and one target species; limitations and a plan toward publication are discussed.

---

## 1. Introduction

### 1.1 Selective sequencing
Oxford Nanopore Technologies (ONT) sequencers measure the ionic current through a protein pore as a DNA strand passes through it, sampled at 5 kHz on current R10.4.1 flow cells. Because each pore can reverse its voltage to eject the molecule it is reading, the device can decide in real time to stop sequencing reads that are not of interest. This *selective sequencing* (also called *adaptive sampling* or *Read Until*) enriches targets such as a pathogen in a host-dominated sample, but only if each decision is made quickly and accurately: every extra fraction of a second spent on an unwanted read wastes sequencing capacity.

### 1.2 Current approaches
- **Basecall and align** (e.g. Readfish, ONT MinKNOW adaptive sampling): convert each signal chunk to bases with a neural basecaller on a GPU, then align to a reference. Accurate, but needs GPU compute and a reference.
- **Signal-level mapping** (e.g. UNCALLED, RawHash): match raw signal to a reference index without basecalling.
- **Direct deep-learning classification** of raw signal:
  - *SquiggleNet* (Bao et al., 2021): a 1-D ResNet-style CNN classifying reads from about 1 s of signal; faster and more memory-efficient than basecalling plus alignment.
  - *DeepSelectNet* (Senanayake et al., 2023): an improved CNN with better preprocessing and regularisation, 91–99 % accuracy on five R9.4.1 datasets, about 12 % more accurate than SquiggleNet at best.

### 1.3 Gap and motivation
Both CNN classifiers take a **fixed window** of signal (DeepSelectNet: 3000 samples, 0.75 s at 4 kHz) and produce one decision. They cannot decide earlier for easy reads, and a different decision time needs a different model. Raw nanopore signal is a stream, and recurrent networks are naturally streaming: they keep a small state per pore and update it with each new chunk. A streaming recurrent classifier could therefore (i) give a decision at any time from a single model, (ii) stop early when confident, and (iii) need only a small, constant amount of memory per channel. These properties also suit low-power and neuromorphic hardware, which is the long-term motivation of this project (on-device, GPU-free selective sequencing).

### 1.4 Contributions
1. **StreamSelectNet**, a causal conv + GRU raw-signal classifier trained to predict at every time step, with a confidence-based early-exit rule. Chunked streaming gives exactly the same outputs as processing the whole read (verified numerically).
2. A **cross-flow-cell evaluation** on public **R10.4.1** data (previous work used R9.4.1).
3. A **comparison of recurrent cell types** (GRU, LSTM, vanilla RNN) at equal training budget.
4. A **faithful PyTorch port of DeepSelectNet's CNN** from the authors' code, compared with StreamSelectNet on identical reads, including a **parameter-matched** comparison (88K vs 90K parameters).

---

## 2. Data

### 2.1 Source
Public ONT Open Data, dataset `zymo_16s_2025.09` (`s3://ont-open-data/zymo_16s_2025.09`): ZymoBIOMICS mock communities sequenced with 16S/ITS amplicon kits on R10.4.1 flow cells (5 kHz). We used the **MSplus** community:

| Split | Flow cell | File | Size |
|---|---|---|---|
| Train (+ validation) | FBB32095 (tech_rep2) | `FBB32095_15aa3986_bbffde72_0.pod5` | 3.9 GB |
| Test | FBC68936 (tech_rep1) | `FBC68936_20682a32_d5bbb6e8_0.pod5` | 4.1 GB |

Training and test reads come from **different flow cells**, so the test measures generalisation across runs, not just across reads.

### 2.2 Labels
Per-read species labels come from ONT's own **Emu** analysis published with the dataset (`analysis/emu/MSPlus/*/reads.fastq_read-assignment-distributions.tsv`). Each read was assigned its most probable taxon if that probability was ≥ 0.9; species names come from Emu's `rel-abundance.tsv`. This labelled about **937,000 reads across 40 taxa** (GTDB taxonomy). No basecalling was needed for this project.

Because 16S sequences cannot always separate closely related species, some labels are near-duplicates of one organism (e.g. *Escherichia*/*Shigella*, *Staphylococcus aureus*/*argenteus*, *Bacillus subtilis*/*spizizenii*). We therefore chose a target with a clean label.

### 2.3 Task
**Target vs rest:** *Limosilactobacillus fermentum* (≈127,000 labelled reads; the only member of its genus in the community) against all other taxa. Up to 3,000 reads per species were loaded per flow cell, and each split was balanced to equal target and non-target reads:

| Set | Reads | Source |
|---|---|---|
| Train | 5,400 | train flow cell |
| Validation | 600 | train flow cell |
| Test | 6,000 (3,000 / 3,000) | test flow cell |

---

## 3. Methods

### 3.1 Preprocessing (shared by all models)
1. Skip the first 1,500 samples (0.3 s) of each read: adapter/barcode region.
2. Normalise with the median and MAD (×1.4826) of a 0.2 s calibration window at the start of the crop, then clip to ±3.5. Statistics are fixed after the calibration window, so training matches real-time use.
3. Training crops of 1 s (5,000 samples) with a random start offset of up to 0.1 s (500 samples) as augmentation; no offset for validation/test.

### 3.2 StreamSelectNet architecture
| Stage | Details |
|---|---|
| Causal conv stem | 4 layers: channels 16/32/64/64, kernels 5/5/10/4, strides 1/1/5/2; BatchNorm + SiLU; left-padded so each output uses only past samples. Total stride 10 → **500 steps/s** (one step per 2 ms) |
| Recurrent layer | 2-layer GRU (hidden 64 or 128), dropout 0.1; LSTM and vanilla RNN variants for comparison |
| Head | Linear layer applied at every time step → class probabilities every 2 ms |

**Streaming.** Each causal conv keeps a small cache of its last inputs and the GRU keeps its hidden state, so the read can be fed in 0.1 s chunks. The maximum difference between chunked and whole-read outputs was 0.0 in tests, for GRU, LSTM and vanilla RNN.

**Initialisation.** Orthogonal recurrent weights (per gate), Xavier input weights, zero biases, and forget-gate bias 1 for the LSTM. This was needed for the LSTM to train (Section 4.3).

### 3.3 Training
- **Loss:** cross-entropy at every time step after the first 20 steps (0.04 s), with weights rising linearly from 1 to 2 over the window. This makes early predictions usable while weighting the better-informed later steps more.
- **Optimiser:** AdamW, weight decay 0.01, one-cycle learning-rate schedule with peak 2×10⁻³, batch 64, gradient clipping at 1.0, 20 epochs.

### 3.4 Early exit
Reads are processed in 0.1 s chunks (as in Read Until). After a minimum of 0.2 s, the model stops at the first chunk boundary where the top class probability is ≥ the threshold (0.8, 0.9, 0.95 or 0.99); otherwise it decides at 1 s.

### 3.5 CNN baseline (DeepSelectNet-style)
The architecture was ported line by line from the authors' Keras code (`core/ResNet.py`): Conv1D(20, kernel 19, stride 3, causal) + BatchNorm + ReLU + MaxPool(2), then four stages with 20/30/45/67 filters (2 blocks each, strides 1/2/2/2, including the original's extra strided 1×1 convolution and no residual addition), dropout 0.1, flatten and dense output. For a 3,000-sample input it gives the same 67 × 8 feature map as the original. Training used the paper's settings (Adam, learning rate 10⁻³, cross-entropy).

Differences from the original: the same preprocessing as StreamSelectNet (to isolate the architecture), no Gaussian-noise batch augmentation, and windows at 5 kHz. Because the CNN flattens a fixed-size feature map, **one model was trained per window**: 0.3 s (1,500 samples), 0.5 s (2,500) and 0.75 s (3,750, matching DeepSelectNet's 0.75 s). The CNN was trained for 100 epochs, by which time validation accuracy had levelled off (20 epochs was not enough, Section 4.4).

### 3.6 Evaluation
- Accuracy on the balanced test set after 0.1–1.0 s of signal (for the CNN, at its own window).
- Precision, recall and F1 for the target at 0.75 s.
- Early-exit accuracy and mean signal used.

### 3.7 Implementation
PyTorch 2.15; WSL2 (Ubuntu) on a Windows laptop with an NVIDIA RTX 3050 Laptop GPU (4 GB). The first exploratory runs used the CPU. Code and result files are in this repository.

---

## 4. Results

### 4.1 Main comparison

**Table 1. Test accuracy (%) on the unseen flow cell vs signal used.** Single runs.

| Model | Params | 0.1 s | 0.2 s | 0.3 s | 0.4 s | 0.5 s | 0.75 s | 1.0 s |
|---|---|---|---|---|---|---|---|---|
| **GRU-64 (StreamSelectNet)** | 90,082 | 73.0 | 86.7 | **91.2** | 93.2 | **94.3** | **95.2** | 95.5 |
| GRU-128 | 213,858 | 74.6 | 87.4 | 91.9 | 93.5 | 94.1 | 94.9 | 95.0 |
| LSTM-128 | 271,714 | 68.5 | 82.3 | 88.1 | 91.1 | 92.5 | 94.2 | 94.5 |
| Vanilla RNN-128 | 98,146 | 54.7 | 56.3 | 57.5 | 58.1 | 57.7 | 58.3 | 57.7 |
| CNN (DeepSelectNet-style), 100 epochs | 87–88K | – | – | 85.8 | – | 91.5 | 92.5 | – |

![Accuracy vs signal used](figures/accuracy_vs_signal.png)

**Table 2. Target detection at 0.75 s.**

| Model | Precision | Recall | F1 |
|---|---|---|---|
| GRU-64 | 0.972 | 0.930 | 0.951 |
| GRU-128 | 0.956 | 0.940 | 0.948 |
| LSTM-128 | 0.964 | 0.917 | 0.940 |
| CNN 0.75 s | 0.934 | 0.915 | 0.924 |

### 4.2 Early exit

**Table 3. Early-exit accuracy (%) and mean signal used (s).**

| Threshold | GRU-64 | GRU-128 | LSTM-128 |
|---|---|---|---|
| 0.80 | 93.0 @ 0.26 s | 92.2 @ 0.24 s | 90.7 @ 0.28 s |
| 0.90 | 94.5 @ 0.32 s | 93.9 @ 0.29 s | 93.6 @ 0.38 s |
| 0.95 | **95.2 @ 0.41 s** | 94.5 @ 0.35 s | 94.2 @ 0.48 s |
| 0.99 | 95.5 @ 0.68 s | 94.9 @ 0.50 s | 94.5 @ 0.74 s |

At threshold 0.95, GRU-64 matches its own best fixed-window accuracy at 0.75 s while using about 45 % less signal on average. It is also 2.7 points more accurate than the CNN at 0.75 s, while using 55 % of that signal on average. The vanilla RNN never reached any threshold and always used the full 1 s.

### 4.3 Recurrent cell type and initialisation
With PyTorch's default initialisation and 10 epochs (an earlier run), the GRU reached 94.4 % at 0.75 s, while the LSTM (63.5 %) and vanilla RNN (54.6 %) barely left chance level. With orthogonal/forget-gate initialisation and 20 epochs:

- **GRU** left the initial plateau (loss ≈ 0.69) at epoch 4.
- **LSTM** left it at about epoch 9–10 and reached 94.2 %.
- **Vanilla RNN** never left it (final training loss ≈ 0.68, 58.3 %).

This is consistent with vanishing gradients: the network must carry information across about 500 recurrent steps per second of signal, which requires gating.

The GRU was also more accurate on short signal than the LSTM (91.9 % vs 88.1 % at 0.3 s) and therefore exits earlier. Halving the GRU's hidden size (128 → 64, 58 % fewer parameters) did not reduce accuracy.

### 4.4 CNN baseline: training length and fair comparison
After 20 epochs the CNN reached only 62.0 / 78.5 / 87.2 % at 0.3 / 0.5 / 0.75 s and was still improving, so it was retrained for 100 epochs (Table 1), by which time validation accuracy had levelled off at about 0.84–0.90. Even then, at an equal parameter count (88K vs 90K), the GRU is ahead by:

| Window | GRU-64 − CNN |
|---|---|
| 0.3 s | +5.4 points |
| 0.5 s | +2.8 points |
| 0.75 s | +2.7 points |

The GRU also reached its result with one model trained for 20 epochs, compared with three CNNs trained for 100 epochs each.

---

## 5. Discussion

**Why the streaming GRU wins on short signal.** All reads in an amplicon library begin with the same primer, so the first fraction of a second carries little species information. The per-step loss trains the GRU to use every additional piece of evidence as it arrives. Each fixed-window CNN is trained only on its own window and has no such incentive at shorter lengths. The gap is largest for short windows (+5.4 points at 0.3 s) and narrows with more signal (+2.7 at 0.75 s), consistent with CNNs being strong fixed-window classifiers, as in the published work.

**Practical meaning.** A single small model (90K parameters, constant memory per pore) gives a usable decision at any time and lets confident reads be rejected early. The 0.3 s adapter trim is applied to all models, so the total time from read start to decision is about 0.3 s plus the signal used (≈ 0.71 s for GRU-64 at threshold 0.95, vs 1.05 s for the 0.75 s CNN).

**Relation to the neuromorphic goal.** A GRU with a few kilobytes of state per channel and sparse, step-wise updates is a good candidate for conversion to spiking or sigma-delta networks on neuromorphic hardware. The size-matched result shows that a small model suffices, which is the main requirement for on-chip deployment.

---

## 6. Limitations

1. **Single runs.** Each number comes from one training run. Seed-to-seed variation (typically about 0.5–1 point) is not yet measured, so the GRU vs LSTM (~0.7 points) and GRU-64 vs GRU-128 differences should be treated as ties. The GRU vs CNN gaps (2.7–5.4 points) are larger, but still need repeated runs to confirm.
2. **One dataset, one target, amplicon reads.** Selective sequencing is mostly used on whole-genome and metagenomic samples; amplicon reads were used here because they come with public per-read labels.
3. **Label noise.** Labels come from 16S-based Emu classification, which cannot separate some closely related species.
4. **Test set used for model choices.** The number of epochs and the hidden size were chosen after seeing test-flow-cell results. A final, untouched test set (e.g. the second POD5 file of the test flow cell) is needed.
5. **Balanced test set.** Real samples are imbalanced; precision-recall on natural class frequencies is still to be reported.
6. **Baselines.** Basecall-and-align (Readfish-style), signal mapping (UNCALLED/RawHash) and SquiggleNet were not yet compared. The CNN used its published training recipe (constant learning rate), not the GRU's one-cycle schedule, and DeepSelectNet's noise augmentation was not reproduced.
7. **No real-time or enrichment measurements yet.** Missing: computation time per chunk, throughput at 512 or 2,675 channels, energy, and simulated or live enrichment.

---

## 7. Future work

1. Repeat key runs with 3–5 seeds; add confidence intervals and paired significance tests (McNemar).
2. Add whole-genome / metagenomic datasets (e.g. ONT `zymo_fecal_2025.05` with assembled bins as references; human HG002 vs bacterial) and several targets, including closely related pairs.
3. Add baselines: Dorado (fast) + minimap2, UNCALLED4 / RawHash2, SquiggleNet.
4. Benchmark real-time performance on a laptop CPU for 512 MinION channels, and simulate enrichment (fold enrichment, time to coverage).
5. Convert GRU-64 to a spiking / sigma-delta network and estimate energy (synaptic operations), toward neuromorphic, GPU-free on-device selective sequencing.
6. Target venue after these additions: *BMC Bioinformatics* (Scimago 2025: Q1, SJR 1.111), where DeepSelectNet was published.

---

## 8. Reproducibility

All code is in this repository; see `README.md` for setup and exact commands. Data are public (ONT Open Data). Result files for every run in this report are in `results/`:

| Folder | Contents |
|---|---|
| `results/compare_rnn_h128/` | GRU/LSTM/RNN, hidden 128, 20 epochs (Tables 1–3) |
| `results/gru_h64/` | GRU-64 (Tables 1–3) |
| `results/cnn_100ep/` | CNN, 100 epochs (Tables 1–2) |
| `results/cnn_20ep/` | CNN, 20 epochs (Section 4.4) |
| `results/compare_rnn_default_init_10ep/` | Default initialisation, 10 epochs (Section 4.3) |
| `results/gru_first_run_5ep/` | First 5-epoch GRU run |

---

## References

Citation details below are from memory; check them against the original publications before formal use.

1. Bao Y, Wadden J, Erb-Downward JR, et al. SquiggleNet: real-time, direct classification of nanopore signals. *Genome Biology* 22, 298 (2021).
2. Senanayake A, Gamaarachchi H, Herath D, Ragel R. DeepSelectNet: deep neural network based selective sequencing for Oxford Nanopore sequencing. *BMC Bioinformatics* 24 (2023). doi:10.1186/s12859-023-05151-0. Code: github.com/AnjanaSenanayake/DeepSelectNet
3. Payne A, Holmes N, Clarke T, et al. Readfish enables targeted nanopore sequencing of gigabase-sized genomes. *Nature Biotechnology* 39, 442–450 (2021).
4. Kovaka S, Fan Y, Ni B, Timp W, Schatz MC. Targeted nanopore sequencing by real-time mapping of raw electrical signal with UNCALLED. *Nature Biotechnology* 39, 431–441 (2021).
5. Firtina C, et al. RawHash: enabling fast and accurate real-time analysis of raw nanopore signals for large genomes. *Bioinformatics* 39 (ISMB), i297–i307 (2023).
6. Curry KD, et al. Emu: species-level microbial community profiling of full-length 16S rRNA Oxford Nanopore sequencing data. *Nature Methods* 19, 845–853 (2022).
7. Cho K, et al. Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP* (2014). (GRU)
8. Hochreiter S, Schmidhuber J. Long short-term memory. *Neural Computation* 9, 1735–1780 (1997).
9. Oxford Nanopore Technologies. Open Data: `s3://ont-open-data`. Dorado basecaller: github.com/nanoporetech/dorado. POD5 format: github.com/nanoporetech/pod5-file-format.
