# Cross-site and laptop verification

The four submission directories now cover **all eight studies**. The three original independent verifiers used 24 GB GPUs. The laptop results add a 6 GB run by the repository author and a 4 GB run by treeirdxx1. The original OPT-6.7B agreement statistics apply only to the [24 GB comparisons](#original-opt-67b-comparisons).

## Matched evaluation dates (manuscript Table 3)

![Daily WER by study and participant on the online evaluation dates, with three verification configurations alongside the manuscript reference.](table2_wer.png)

The [matched-date protocol](../docs/20261126_fig2_reconciliation/README.md) sums word edits and reference words within each date, then gives each date equal weight. Entries show **mean daily WER (%) ± sample SD** across dates. A single day has no SD. Trials count offline sentences on those dates. The online sentence sets can differ. A dash indicates an unavailable result.

| Study | ID | Days | Trials | Manuscript 16 GB OPT-6.7B | 24 GB OPT-6.7B | 6 GB SmolLM2-1.7B | 4 GB GPT-2 medium |
|---|---|---:|---:|---:|---:|---:|---:|
| Willett 2021 | T5 | 5 | 33 | 1.88 ± 1.99 | — | 2.45 ± 1.73 | — |
| Willett 2023 | T12 | 5 | 200 | 19.26 ± 4.43 | 17.97 ± 3.21 | 18.92 ± 4.19 | — |
| Fan 2023 | T5 | 10 | 60 | 6.45 ± 4.04 | — | 8.23 ± 6.33 | 8.73 ± 6.19 |
| Card 2024 | T15 | 14 | 514 | 7.24 ± 6.45 | 7.33 ± 6.92 | 7.99 ± 6.38 | — |
| Wairagkar 2025 | T15 | n/a | n/a | n/a | n/a | n/a | n/a |
| Kunz 2025 | T12 | 1 | 100 | 81.57 | — | 91.40 | — |
| Kunz 2025 | T15 | 2 | 55 | 91.96 ± 2.71 | — | 97.10 ± 2.66 | — |
| Kunz 2025 | T16 | 1 | 35 | 95.79 | — | 98.13 | — |
| Jude 2026a | T17 | 6 | 104 | 11.40 ± 7.49 | 11.21 ± 8.24 | 12.22 ± 7.71 | 11.76 ± 10.96 |
| Jude 2026a | T18 | 7 | 140 | 3.10 ± 2.25 | 2.85 ± 2.01 | 3.43 ± 1.67 | 4.33 ± 2.04 |
| Jude 2026b | T17 | 4 | 131 | 44.81 ± 21.56 | 46.15 ± 22.98 | 48.23 ± 24.21 | — |

- **Reference.** The December 21 manuscript reproduction table (formerly Table 2) uses unified 5-gram KenLM with fixed-weight OPT-6.7B, except for validation-selected weights on Kunz. The [renderer](render_table2_wer.py) reads the [online dates](../figures/results/20261124_repository_migration/figure2cd_daily.csv), recomputes all ten text results from archived trials and checks submitted daily trial and word totals. Run `python -B verifications/render_table2_wer.py` to regenerate the figure and print the rows.
- **24 GB runs.** treeirdxx1 supplied Willett 2023 and Jude 2026b, changh999 supplied Jude typing, and xiaodongpo supplied Card GRU-120k. Other Card OPT results on the same 14 dates were 7.38 ± 6.77% (treeirdxx1 GRU), 7.42 ± 7.12% (xiaodongpo BiGRU-48k) and 7.61 ± 6.87% (xiaodongpo pretrained GRU).
- **Scope.** The 6 GB Card run used a pretrained GRU. Kunz T15 and T16 include only the 125k-word sessions. The 4 GB Jude typing run used the test split for checkpoint selection. The columns match evaluation dates but differ in training and decoding.
- **Fan and Wairagkar.** Fan uses six held-out CORP trials per day over ten days. Wairagkar reports a median listener WER of 43.8% for 90 online trials over eight days. Offline text WER is inapplicable (n/a). See the acoustic correlations below.

## Laptop results pooled over all offline trials

![Thirteen laptop WER comparisons. Both Fan runs were 2.20 percentage points above their respective archives. The largest difference was +2.23 points for Kunz T15.](laptop_wer.png)

## Laptop results

Each row compares pooled word error rates on the same trial keys. **KenLM** is the laptop first pass. **Laptop** and **Archive** use the indicated second-pass model. The archive comes from the fixed-weight TSVs in each study's unified KenLM results. Differences use unrounded counts, with positive values indicating more errors on the laptop. Training, model selection and decoding settings vary across runs, so these comparisons cannot isolate a hardware effect.

### RTX 3060 Laptop · 6 GB · SmolLM2-1.7B

[PR #5](https://github.com/Physics-Lee/communication-neuroprostheses-reproduction/pull/5) · [yixuanli_3060laptop report](20261219_yixuanli_3060laptop/verification_report.yaml) · WSL2 Ubuntu 22.04, 16 GB host RAM, 9.7 GB visible to WSL2.

| Study | ID | Trials | KenLM (%) | Laptop (%) | Archive (%) | Δ (pp) |
|---|---|---:|---:|---:|---:|---:|
| Willett 2021 | T5 | 63 | 3.64 | 2.88 | 3.19 | -0.30 |
| Willett 2023 | T12 | 880 | 24.15 | 23.80 | 23.44 | +0.36 |
| Fan 2023 | T5 | 60 | 8.60 | 8.00 | 5.80 | +2.20 |
| Card 2024 | T15 | 1,426 | 8.64 | 7.76 | 7.79 | -0.03 |
| Kunz 2025 | T12 | 100 | 95.33 | 91.40 | 90.42 | +0.98 |
| Kunz 2025 | T15 | 105 | 80.11 | 80.67 | 78.44 | +2.23 |
| Kunz 2025 | T16 | 85 | 77.67 | 76.18 | 76.18 | +0.00 |
| Jude 2026a | T17 | 134 | 13.94 | 14.51 | 13.23 | +1.28 |
| Jude 2026a | T18 | 141 | 3.73 | 3.39 | 3.50 | -0.11 |
| Jude 2026b | T17 | 417 | 48.64 | 47.00 | 47.61 | -0.60 |

Willett 2021 used released matrices. Card used a pretrained GRU against the archive's trained GRU. Kunz used validation-selected weights against fixed archive weights. Fan used 500 recalibration updates per day. Jude typing used four gradient accumulation steps for T17. Reported peak VRAM reached 5.8 GB for Willett 2023 and 3.6 GB for SmolLM2 rescoring in a separate process.

### RTX 3050 Ti Laptop · 4 GB · GPT-2 medium

[PR #6](https://github.com/Physics-Lee/communication-neuroprostheses-reproduction/pull/6) and [PR #7](https://github.com/Physics-Lee/communication-neuroprostheses-reproduction/pull/7) · [treeirdxx1 methods and controls](20261216_treeirdxx1/README.md) · Windows and WSL2 Ubuntu 26.04.1.

| Study | ID | Trials | KenLM (%) | Laptop (%) | Archive (%) | Δ (pp) |
|---|---|---:|---:|---:|---:|---:|
| Fan 2023 | T5 | 60 | 9.20 | 8.60 | 6.40 | +2.20 |
| Jude 2026a | T17 | 134 | 12.94 | 12.66 | 14.22 | -1.56 |
| Jude 2026a | T18 | 141 | 4.29 | 4.29 | 3.28 | +1.02 |

Fan used the PyTorch CUDA run with 500 updates per day. Both laptops recorded 11 more errors than their respective archives over 500 words. The GPT-2 runs used FP16 and different prefix and augmentation settings from the archive.

Jude typing used the released test split for checkpoint selection. These pooled results cover all eight sessions per participant. The [six- and seven-date online means](20261216_treeirdxx1/20260316_jude/summary.csv) answer a different question. T17 and T18 used batches of 16 and 4, respectively, with peak reserved training memory of 3,910 and 2,710 MiB.

Run `python verifications/render_laptop_wer.py` from the repository root in `bci-repro` to regenerate the chart and print both tables' rows. The [renderer](render_laptop_wer.py) sums word errors and reference words across trials, using [daily counts](20261216_treeirdxx1/20231201_fan/daily.csv) for the 4 GB Fan run.

### Wairagkar 2025 · T15 voice synthesis

Both laptops evaluated released encoders on days 179 and 195. The table reports Pearson correlations averaged equally over days. Higher values indicate closer agreement with the reference features or audio.

| Measure | Trials | RTX 3060 · 6 GB | RTX 3050 Ti · 4 GB |
|---|---:|---:|---:|
| Tier 1 feature correlation | 286 | [0.4732](20261219_yixuanli_3060laptop/20250612_wairagkar/tier1_official_model_inference.json) | [0.4732](20261216_treeirdxx1/20250612_wairagkar/summary.json) |
| Tier 2 Mel correlation, whole-trial script | 40 | [0.652](20261219_yixuanli_3060laptop/20250612_wairagkar/tier2_mel_full_trial.json) | [0.658](20261216_treeirdxx1/20250612_wairagkar/summary.json) |
| Tier 2 Mel correlation, verified frame alignment | 40 | Unreported | [0.6143](20261216_treeirdxx1/20250612_wairagkar/summary.json) |

The 4 GB direct run wrote 20 floats per frame to an LPCNet reader expecting 36. Use the aligned result for full-duration acoustics. The 6 GB report does not establish the same alignment. Neither measure estimates listener intelligibility.

## Original OPT-6.7B comparisons

Across **3 independent verifiers**, **4 studies**, **6 evaluation arms**, and **134 matched study-days** (spanning Windows + WSL2 on RTX 5060 Ti 16 GB vs. native Linux on RTX 4090 / 4090 D 24 GB), daily OPT-6.7B WER agrees tightly with the repository reference (**Pearson r = 0.9891**, **MAE = 1.51 pp**, **median |Δ| = 0.90 pp**, **mean Δ = −0.16 pp**).

---

## 1. Verifier Environments & Study Coverage

| Source | GPU (VRAM) | OS / Mode | Covered Studies | Scope & Verification Tier | Report |
|---|---|---|---|---|---|
| **Author Reference** | RTX 5060 Ti (16 GB) | Windows 11 + WSL2 | All 8 studies | Full from-scratch + unified KenLM-5g + OPT-6.7B | — |
| **treeirdxx1** | RTX 4090 D (24 GB) | Native Linux | `20230831_willett`, `20240815_card`, `20260428_jude` | Full from-scratch training + KenLM-5g + OPT-6.7B | [verification_report.yaml](20261216_treeirdxx1/verification_report.yaml) · [README.md](20261216_treeirdxx1/README.md) |
| **xiaodongpo** | RTX 4090 (24 GB) | Native Linux | `20240815_card` (3 arms + `G5.trie.bin` rebuild) | Full 120k GRU from scratch + Pretrained GRU & BiGRU-48k + HDF5 trace + `G.fst` rebuild | [verification_report.yaml](20261216_xiaodongpo/verification_report.yaml) |
| **changh999** | RTX 4090 D (24 GB) | Native Linux | `20260316_jude` (T17 + T18) | Full multi-session from-scratch training + KenLM-5g + OPT-6.7B | [verification_report.yaml](20261216_changh999/verification_report.yaml) · [README.md](20261216_changh999/README.md) |

---

## 2. Three-Stage Error-Rate Comparison (Pooled %, Δ = Verifier − Reference)

| Study / Arm | Eval Split | Source | Stage 1 Acoustic<br>(PER / CER) | Stage 2a<br>KenLM-5g WER | Stage 2b<br>OPT-6.7B WER | Final Δ (Stage 2b) |
|---|---|---|---:|---:|---:|---:|
| **Willett 2023** (T12) | 880 trials / 24 d | Author Reference | 23.42% (PER) | 24.47% | 23.07% | — |
| | | **treeirdxx1** | 22.93% (`-0.50`) | 24.44% (`-0.04`) | **23.13%** | **+0.05 pp** |
| **Card 2024 GRU-120k** (T15) | 1,426 trials / 41 d | Author Reference | 10.31% (PER) | 8.76% | 7.60% | — |
| | | **treeirdxx1** | 10.21% (`-0.10`) | 8.57% (`-0.19`) | **7.47%** | **-0.13 pp** |
| | | **xiaodongpo** | 10.23% (`-0.07`) | 8.76% (`0.00`) | **7.59%** | **-0.01 pp** |
| **Card 2024 BiGRU-48k** (T15) | 1,426 trials / 41 d | Author Reference | 10.03% (PER) | 7.72% | 6.70% | — |
| | | **xiaodongpo** | 10.03% (`0.00`) | 7.72% (`0.00`) | **6.70%** | **0.00 pp** |
| **Card 2024 Pretrained GRU** (T15) | 1,426 trials / 41 d | **xiaodongpo** | 10.18% (PER) | 8.64% | **7.38%** | — |
| **Jude 2026a Typing** (T17) | 134 trials / 8 d | Author Reference | 22.20% (CER) | 13.09% | 12.80% | — |
| | | **changh999** | 23.44% (`+1.24`) | 12.52% (`-0.57`) | **12.66%** | **-0.14 pp** |
| **Jude 2026a Typing** (T18) | 141 trials / 8 d | Author Reference | 9.13% (CER) | 3.39% | 3.05% | — |
| | | **changh999** | 9.36% (`+0.23`) | 3.16% (`-0.23`) | **2.82%** | **-0.23 pp** |
| **Jude 2026b LIS Speech** (T17) | 417 trials / 12 d | Author Reference | 39.97% (PER) | 47.99% | 46.57% | — |
| | | **treeirdxx1** | 38.20% (`-1.78`) | 46.44% (`-1.55`) | **44.67%** | **-1.90 pp** |

### Key Cross-Site Consistency Checks
- **3-Site Card 2024 (T15) GRU-120k Spread:** `7.60%` (Author) vs. `7.47%` (`treeirdxx1`) vs. `7.59%` (`xiaodongpo`) — total spread **0.13 pp** across 1,426 trials; day-by-day OPT WER correlation across all 41 sessions is **r = 0.969** (`treeirdxx1`) and **r = 0.966** (`xiaodongpo`).
- **Deterministic Checkpoint & LM Audit (`xiaodongpo`):** `BiGRU-48k` reproduced to **0.00 pp** (`6.70%` vs. `6.70%`), and rebuilding `G5.trie.bin` from Dryad's official `G.fst` (`131,643,163` n-grams via `build_binary -s trie`, 1.75 GB / 1.81 GB decode RSS) produced **100% byte-identical** `final.tsv` and `nbest.tsv` outputs (`cmp -s` PASS across all 1,426 trials) compared to the Hugging Face probing binary (3.10 GB / 3.06 GB decode RSS).

---

## 3. Measured Runtime & Resource Footprint

| Verifier | Study | Stage 1 Train Time | Stage 1 Peak VRAM | Stage 2a KenLM Peak RAM | Stage 2b OPT Time / VRAM | Notes |
|---|---|---:|---:|---:|---:|---|
| **treeirdxx1** | Willett 2023 (60k) | 3.0 h (181.8 min) | n/r | 3.02 GB | 2.6 min / n/r | Train host RSS peak: 3.70 GB |
| **treeirdxx1** | Card 2024 (120k) | 27.8 h (1,668.1 min) | n/r | 3.06 GB | n/r | Resumed from optimizer step 86k |
| **treeirdxx1** | Jude 2026b (25k) | 1.7 h (104.1 min) | n/r | 3.00 GB | 1.3 min / n/r | Train host RSS peak: 2.76 GB |
| **xiaodongpo** | Card 2024 (120k) | 19.5 h (1,170.1 min) | 10.13 GB | 3.06 GB / 1.81 GB* | 3.8 min / 12.98 GB | `*` Rebuilt `-s trie` binary (1.75 GB disk, 1.81 GB RSS) |
| **changh999** | Jude 2026a (T17+T18) | 4.7 h (282.7 min) | 23.51 GB | 3.02 GB | n/r | Original T18 batch 64 required `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

---

## 4. Actionable Documentation Feedback from Verifiers

- **`verifications/GUIDE_cn.md` (`changh999`):** Update `20260316_jude` participant split counts from `T17=118 / T18=157` to the actual released split `T17=134 / T18=141` (275 total), and note allocator/VRAM behavior for T18 batch 64.
- **`studies/20240815_card/README.md` & `README_cn.md` (`xiaodongpo`):** Add the `cp .../t15_copyTaskData_description.csv .../data/extracted/dryad_dncjsxm85/` step to Step 2; note `sudo apt-get install -y time` for minimal Linux/Docker images; clarify `-s trie` (1.75 GB) vs. default probing (3.10 GB) in the Optional Appendix.
- **`studies/20230831_willett/README.md` (`treeirdxx1`):** Show `--output-dir` alongside `--session` in the single-session conversion example.
