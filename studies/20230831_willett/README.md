# `studies/20230831_willett` — Willett et al., *Nature* 2023 (Speech, T12): zero → PER → WER

All commands run from the repository root. [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background and comparison rules: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

- **Paper**: Willett, F. R. et al. A high-performance speech neuroprosthesis. *Nature* **620**, 1031–1036 (2023-08-31). [doi:10.1038/s41586-023-06377-x](https://doi.org/10.1038/s41586-023-06377-x)
- **Dataset**: Dryad [`doi:10.5061/dryad.x69p8czpq`](https://doi.org/10.5061/dryad.x69p8czpq)
- **Upstream Code**: [`fwillett/speechBCI`](https://github.com/fwillett/speechBCI) (training backbone adapted from `nejm-brain-to-text` PyTorch 5-layer GRU)

| Budget | Wall time |
|---|---|
| Steps 0–3 (download, extract, convert all 24 days to HDF5) | ≈ 10 min |
| Step 4 smoke run (1,000 batches) | ≈ 10 min |
| Full training (`run_60k`, 60,000 batches, 24 days, 3.5 GB VRAM) | ≈ 4–5 h on RTX 5060 Ti 16 GB |
| Step 6 (Phoneme → Word: unified 1.75 GB 5-gram KenLM + OPT-6.7B) | ≈ 19 s CPU (16T, 1.81 GB RAM) + ≈ 8.6 min GPU (FP16 OPT-6.7B, 13.0 GB VRAM) |

## Step 0 — Environment (once)

Requires an **NVIDIA CUDA GPU with ≥ 8 GB VRAM** for training/inference (`16 GB` for FP16 OPT-6.7B rescoring) and **WSL (Ubuntu)** for the native C++ KenLM beam decoder.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20230831_willett
python shared/tools/setup_upstream.py --study 20240815_card
```

*(The PyTorch trainer reuses the `GRUDecoder` module from `studies/20240815_card/open_source_code_for_reference/nejm-brain-to-text/model_training`, which is why the second `setup_upstream.py` call is needed.)*

## Step 1 — Download → save as

You only need `competitionData.tar.gz` (~3.7 GB). Do **not** download the 38 GB `languageModel_5gram.tar.gz` or 14 GB `languageModel.tar.gz` — Step 6 uses our shared 1.75 GB 5-gram KenLM binary from Hugging Face instead.

| From [Dryad](https://doi.org/10.5061/dryad.x69p8czpq) | Save as | Size |
|---|---|---|
| `competitionData.tar.gz` | `studies/20230831_willett/data/raw/dryad_x69p8czpq/dryad_x69p8czpq__competitionData.tar.gz` | 3.67 GB |

## Step 2 — Extract

```powershell
mkdir -Force studies/20230831_willett/data/extracted/dryad_x69p8czpq | Out-Null
tar -xzf "studies/20230831_willett/data/raw/dryad_x69p8czpq/dryad_x69p8czpq__competitionData.tar.gz" -C "studies/20230831_willett/data/extracted/dryad_x69p8czpq"
```

Expected: `data/extracted/dryad_x69p8czpq/competitionData/` containing `train/` (24 `.mat` days, 8,800 trials), `test/` (24 `.mat` days, 880 labeled trials), and `competitionHoldOut/` (15 vocal days, 1,200 unlabeled blind trials for Brain-to-Text '24).

## Step 3 — Convert MAT sessions to trainer HDF5

*Where the test set appears:* the 880 scoreable held-out trials are the publisher's `test/` partition (the last block of each of the 24 days, written to `data_val.hdf5`; `competitionHoldOut/` has no labels). Features concatenate `[spikePow, tx1]` into 512 channels with per-block z-scoring; phoneme targets use `g2p_en`.

```powershell
python studies/20230831_willett/code/prepare_data.py
```

*(Smoke check a single session first with `--session t12.2022.05.19`.)*

Expected: 24 session folders under `studies/20230831_willett/data/processed/hdf5/` (each with `data_train.hdf5` and `data_val.hdf5`).

## Step 4 — Train the 5-layer GRU phoneme decoder

1,000-batch smoke test (~10 min) or full 60,000-batch run (`run_60k`, ≈ 4–5 h on RTX 5060 Ti, 3.5 GB VRAM):

```powershell
# Smoke run (1,000 batches, validate every 500):
python studies/20230831_willett/code/train.py 1000 studies/20230831_willett/results/reader_smoke 500

# Full reproduction (60,000 batches, validate every 1,000):
python studies/20230831_willett/code/train.py 60000 studies/20230831_willett/results/reader_run_60k 1000
```

Expected at 60,000 batches (`checkpoint/best_checkpoint`): pooled greedy PER **23.42%** across all 24 days (880 trials, 24,223 reference phonemes).

## Step 5 — Evaluate greedy PER and export CTC logits

Score greedy PER on the 24-day `test/` partition:

```powershell
python studies/20230831_willett/code/evaluate.py studies/20230831_willett/results/reader_run_60k
```

Expected: `per = 23.42%` (`5,674 / 24,223` phoneme edits across 880 trials) vs. paper Table 1 online vocal PER **19.7%**.

Export per-trial CTC log-probabilities (`test_logits.hdf5`) for word-level decoding:

```powershell
python studies/20230831_willett/code/infer.py studies/20230831_willett/results/reader_run_60k studies/20230831_willett/results/reader_run_60k/test_logits.hdf5
```

## Step 6 — Phoneme → Word decoding (unified 1.75 GB 5-gram KenLM + OPT-6.7B)

All four speech studies share the same native C++ KenLM beam decoder (`~/bin/ctc_phoneme_kenlm`) and the same 1.75 GB 5-gram KenLM package from Hugging Face ([`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)).

**One-time setup (skip if already done for Card 2024):**
- Build KenLM and compile `~/bin/ctc_phoneme_kenlm` in WSL — see [Card 2024 Step 6](../20240815_card/README.md#step-6--phoneme--word-unified-310-gb-5-gram-kenlm--opt-67b) (or rebuild `G5.trie.bin` from scratch via the [Card 2024 Optional Appendix](../20240815_card/README.md#optional-appendix--build-g5triebin-yourself-from-the-official-gfst)).
- Download the shared 1.75 GB `G5.trie.bin` + `lexicon_numbers.txt` + `words.txt`:

```powershell
# Optional mirror for fast download in mainland China:
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**Step 6a — First-pass 5-gram KenLM beam search (WSL, 1.81 GB RAM):**

```bash
python3 shared/tools/decode_phonemes_kenlm.py \
  --binary ~/bin/ctc_phoneme_kenlm \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --lexicon studies/20240815_card/data/language_models/kenlm_5gram/lexicon_numbers.txt \
  --logits studies/20230831_willett/results/reader_run_60k/test_logits.hdf5 \
  --out-dir studies/20230831_willett/results/reader_kenlm5 \
  --ac-scale 0.36 --blank-penalty 90.0 --word-bonus 0.5 \
  --beam 800 --beam-margin 22.0 --max-per-ctx 12 --nbest 100 --threads 16
```

Expected (24 days, 880 trials, 5,500 words; ≈ 19 s wall on 16 threads; peak host RSS **1.81 GB**):

```text
First-pass 1-best pooled WER : 24.47%  (equal-day 25.76 ± 11.42%, 100-best Oracle 14.11%, 0 empty)
Outputs: final.tsv, nbest.tsv, trials.csv, summary.json
```

**Step 6b — Second-pass OPT-6.7B rescoring (Windows GPU, FP16, 13.0 GB VRAM):**

Uses fixed zero-tuning weights (`--acs 0.30 --alpha 0.55`):

```powershell
python shared/tools/opt_rescore.py `
  studies/20230831_willett/results/reader_kenlm5/nbest.tsv `
  studies/20230831_willett/results/reader_kenlm5/opt_fixed_a055.tsv `
  --ref-tsv studies/20230831_willett/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.30 --alpha 0.55 --length-penalty 0.0 --augment 20 --batch 48
```

Expected (RTX 5060 Ti 16 GB ≈ 8.6 min, peak VRAM **12.98 GB**):
- **All 24 days (880 trials, 5,500 words)**: pooled WER **23.07%** fixed (`22.78%` swept; equal-day **24.44 ± 11.83%**) vs. 19.6 GB WFST anchor `23.22%` vs. paper 125k online **23.8%**.
- **5 canonical online evaluation dates (200 trials, Table 2)**: equal-day mean **19.26 ± 4.43%** (improving on the 19.6 GB WFST anchor `19.46 ± 3.82%`).
- *(Independent blind verification on EvalAI Brain-to-Text '24 `competitionHoldOut`, 1,200 unlabeled trials: **~17% WER** with this exact unidirectional `run_60k` + 1.75 GB KenLM + fixed OPT-6.7B stack.)*

## Step 7 — (Optional) Unified session format (HDF5) + validation

```powershell
python studies/20230831_willett/code/export_sessions.py --session t12.2022.05.19
python shared/tools/validate_session.py studies/20230831_willett/data/processed/t12/dryad_x69p8czpq_2022-05-19.h5 --source trials
```

## Notes

- `test/` (880 trials, last block per day) is also used for validation checkpoint selection (`best_checkpoint`), matching the published benchmark protocol.
- For legacy 19.6 GB mmap WFST anchors (`tlg_viterbi.cc`) or Qwen3-4B / Qwen3.5-4B lower-VRAM rescoring comparisons (`22.14–24.11%`), see the [evaluation protocol](docs/20261124_evaluation_protocol/README.md).
