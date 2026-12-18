# Independent Cross-Site Verification Summary

This document aggregates independent, end-to-end reproductions of the repository's 3-stage BCI decoding pipeline (**Stage 1:** neural acoustic/character training & greedy eval → **Stage 2a:** unified 5-gram KenLM decoding → **Stage 2b:** fixed-weight `facebook/opt-6.7b` FP16 rescoring) submitted under [`verifications/`](./).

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
