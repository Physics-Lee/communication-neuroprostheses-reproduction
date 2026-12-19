# `studies/20260428_jude` — Jude et al., *Cell Reports* 2026b (Intended Speech in LIS, T17): zero → PER → WER

All commands run from the repository root. [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background and comparison rules: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

- **Paper**: Jude, J. et al. Decoding intended speech with an intracortical brain-computer interface in a person with long-standing anarthria and locked-in syndrome. *Cell Rep.* **45**, 117162 (2026-04-28). [doi:10.1016/j.celrep.2026.117162](https://doi.org/10.1016/j.celrep.2026.117162)
- **Dataset**: Dryad [`doi:10.5061/dryad.vq83bk481`](https://doi.org/10.5061/dryad.vq83bk481)
- **Upstream Code**: [`justin-jude/anarthria-speech-bci`](https://github.com/justin-jude/anarthria-speech-bci)

| Budget | Wall time |
|---|---|
| Steps 0–3 (download `Data.zip`, extract, convert 12 sentence days to 20 ms HDF5) | ≈ 15 min |
| Step 4 smoke run (1,000 batches) | ≈ 8 min |
| Full training (`run_25k`, 25,000 batches, 12 days) | ≈ 2–3 h on RTX 5060 Ti 16 GB |
| Step 6 (Phoneme → Word: unified 1.75 GB 5-gram KenLM + OPT-6.7B) | ≈ 20 s CPU (16T, 1.81 GB RAM) + ≈ 3.8 min GPU (FP16 OPT-6.7B, 13.0 GB VRAM) |

## Step 0 — Environment (once)

Requires an **NVIDIA CUDA GPU with ≥ 8 GB VRAM** (`16 GB` for FP16 OPT-6.7B rescoring) and **WSL (Ubuntu)** for the native C++ KenLM beam decoder.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20260428_jude
python shared/tools/setup_upstream.py --study 20240815_card
```

*(The PyTorch trainer reuses `GRUDecoder` from `studies/20240815_card/open_source_code_for_reference/nejm-brain-to-text/model_training`.)*

## Step 1 — Download → save as

| From [Dryad](https://doi.org/10.5061/dryad.vq83bk481) | Save as | Size |
|---|---|---|
| `Data.zip` | `studies/20260428_jude/data/raw/dryad_vq83bk481/dryad_vq83bk481__Data.zip` | 18.98 GB |

## Step 2 — Extract

```powershell
python -m zipfile -e "studies/20260428_jude/data/raw/dryad_vq83bk481/dryad_vq83bk481__Data.zip" "studies/20260428_jude/data/extracted/dryad_vq83bk481"
```

Expected: `data/extracted/dryad_vq83bk481/Data/t17/<session>/brainToText/RedisMat/` across the released T17 recording sessions.

## Step 3 — Convert RedisMat sentence blocks to 20 ms trainer HDF5

*Where the test set appears:* `convert_jude.py` extracts the 12 sentence-task days (`t17.2024.03.26` through `t17.2024.05.28`, excluding isolated-phoneme `03.25`, single-word blocks, and phased-task `05.23`), compresses 10 ms bins to 20 ms (`TX` summed, `SBP` averaged), zero-pads 256-channel days (`04.15–04.17`) to 768 features, z-scores per block, and holds out the **last sentence block of each day** as `data_val.hdf5` (417 trials total across 12 days).

```powershell
python studies/20260428_jude/code/prepare_data.py
```

Expected: 12 session folders under `studies/20260428_jude/data/processed/hdf5/` (each with `data_train.hdf5` and `data_val.hdf5`).

## Step 4 — Train the 5-layer GRU phoneme decoder

```powershell
# Smoke run (1,000 batches, validate every 500):
python studies/20260428_jude/code/train.py 1000 studies/20260428_jude/results/reader_smoke 500

# Full reproduction (25,000 batches, validate every 1,000):
python studies/20260428_jude/code/train.py 25000 studies/20260428_jude/results/reader_run_25k 1000
```

Expected at 25,000 batches (`checkpoint/best_checkpoint`): pooled greedy PER **39.97%** across all 12 days (417 held-out trials).

## Step 5 — Evaluate greedy PER and export CTC logits

Score greedy PER (with per-session, 50-word vs. 125k, and open- vs. closed-loop breakdowns):

```powershell
python studies/20260428_jude/code/evaluate.py studies/20260428_jude/results/reader_run_25k
```

Expected: pooled greedy PER **39.97%** (daily SD `9.15%`) vs. paper offline PER **34.0%** (which included closed-loop training blocks).

Export per-trial CTC log-probabilities (`jude_logits.hdf5`):

```powershell
python studies/20260428_jude/code/infer.py studies/20260428_jude/results/reader_run_25k studies/20260428_jude/results/reader_run_25k/jude_logits.hdf5
```

## Step 6 — Phoneme → Word decoding (unified 1.75 GB 5-gram KenLM + OPT-6.7B)

Uses the same native C++ binary (`~/bin/ctc_phoneme_kenlm`) and Hugging Face 5-gram KenLM bundle ([`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)) as [Card 2024 Step 6](../20240815_card/README.md#step-6--phoneme--word-unified-310-gb-5-gram-kenlm--opt-67b).

**One-time download (skip if already downloaded):**

```powershell
# Optional mirror for mainland China:
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**Step 6a — First-pass 5-gram KenLM beam search (WSL, 1.81 GB RAM):**

```bash
python3 shared/tools/decode_phonemes_kenlm.py \
  --binary ~/bin/ctc_phoneme_kenlm \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --lexicon studies/20240815_card/data/language_models/kenlm_5gram/lexicon_numbers.txt \
  --logits studies/20260428_jude/results/reader_run_25k/jude_logits.hdf5 \
  --out-dir studies/20260428_jude/results/reader_kenlm5 \
  --ac-scale 0.36 --blank-penalty 90.0 --word-bonus 0.5 \
  --beam 800 --beam-margin 22.0 --max-per-ctx 12 --nbest 100 --threads 16
```

Expected (12 days, 417 trials, 2,319 words; ≈ 20 s wall on 16 threads; peak host RSS **1.81 GB**):

```text
First-pass 1-best pooled WER : 47.99%  (equal-day 49.26 ± 15.45%, 100-best Oracle 31.26%)
Outputs: final.tsv, nbest.tsv, trials.csv, summary.json
```

**Step 6b — Second-pass OPT-6.7B rescoring (Windows GPU, FP16, 13.0 GB VRAM):**

Uses fixed zero-tuning weights (`--acs 0.30 --alpha 0.55`):

```powershell
python shared/tools/opt_rescore.py `
  studies/20260428_jude/results/reader_kenlm5/nbest.tsv `
  studies/20260428_jude/results/reader_kenlm5/opt_fixed_a055.tsv `
  --ref-tsv studies/20260428_jude/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.30 --alpha 0.55 --length-penalty 0.0 --augment 20 --batch 48
```

Expected (RTX 5060 Ti 16 GB ≈ 3.8 min, peak VRAM **12.98 GB**):
- **All 12 sentence days (417 trials, 2,319 words)**: pooled WER **46.57%** fixed (`45.84%` swept; equal-day **48.00 ± 15.67%**) vs. 19.6 GB WFST anchor `46.47%` vs. paper conversational benchmark **~50%**.
- **4 canonical online evaluation dates (131 trials, Table 2)**: equal-day mean **44.81 ± 21.56%**.

## Step 7 — (Optional) Unified session format (HDF5) + validation

```powershell
python studies/20260428_jude/code/export_sessions.py --session t17.2024.03.26
python shared/tools/validate_session.py studies/20260428_jude/data/processed/t17/dryad_vq83bk481_2024-03-26.h5 --source trials
```

## Notes

- Holding out the last sentence block per day avoids within-block trial leakage; that held-out validation split also selects `best_checkpoint` during training.
- For legacy 19.6 GB mmap WFST anchors or lower-VRAM Qwen3-4B / Qwen3.5-4B rescoring comparisons (`~45.2%`), see the [evaluation protocol](docs/20261124_evaluation_protocol/README.md).
