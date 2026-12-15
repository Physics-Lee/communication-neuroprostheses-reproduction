# `studies/20250821_kunz` — Kunz et al., *Cell* 2025 (Inner Speech, T12 / T15 / T16): zero → PER → WER

All commands run from the repository root. [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background and comparison rules: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

- **Paper**: Kunz, E. M. et al. Inner speech in motor cortex and implications for speech neuroprostheses. *Cell* **188**, 4658–4673 (2025-08-21). [doi:10.1016/j.cell.2025.06.015](https://doi.org/10.1016/j.cell.2025.06.015)
- **Dataset**: Dryad [`doi:10.5061/dryad.gf1vhhn1j`](https://doi.org/10.5061/dryad.gf1vhhn1j)
- **Upstream Code**: [`nptl-stanford/inner_speech`](https://github.com/nptl-stanford/inner_speech)

| Budget | Wall time |
|---|---|
| Steps 0–3 (download `sentenceData.zip`, extract, convert to 20 ms HDF5) | ≈ 5 min |
| Step 4 (train `mixed` GRU per participant, e.g. 5,000–10,000 batches) | ≈ 15–30 min per participant on RTX 5060 Ti |
| Step 6 (Phoneme → Word: unified 3.10 GB 5-gram KenLM + OPT-6.7B) | ≈ 17 s CPU per participant (16T, 2.97 GB RAM) + ≈ 1 min GPU (FP16 OPT-6.7B, 13.0 GB VRAM) |

## Step 0 — Environment (once)

Requires an **NVIDIA CUDA GPU with ≥ 8 GB VRAM** (`16 GB` for FP16 OPT-6.7B rescoring) and **WSL (Ubuntu)** for the native C++ KenLM beam decoder.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20250821_kunz
python shared/tools/setup_upstream.py --study 20240815_card
```

*(The PyTorch trainer reuses `GRUDecoder` from `studies/20240815_card/open_source_code_for_reference/nejm-brain-to-text/model_training`.)*

## Step 1 — Download → save as

Only `sentenceData.zip` (3.93 GB) is required for the speech-decoding benchmark (the remaining Dryad ZIPs cover auxiliary verbal-memory / counting experiments).

| From [Dryad](https://doi.org/10.5061/dryad.gf1vhhn1j) | Save as | Size |
|---|---|---|
| `sentenceData.zip` | `studies/20250821_kunz/data/raw/dryad_gf1vhhn1j/dryad_gf1vhhn1j__sentenceData.zip` | 3.93 GB |

## Step 2 — Extract

```powershell
python -m zipfile -e "studies/20250821_kunz/data/raw/dryad_gf1vhhn1j/dryad_gf1vhhn1j__sentenceData.zip" "studies/20250821_kunz/data/extracted/dryad_gf1vhhn1j"
```

Expected: `data/extracted/dryad_gf1vhhn1j/sentenceData/` containing per-session open-loop (`.mat`) and closed-loop inner-speech evaluation (`_eval.mat`) files for T12 (1 eval day, 50-word), T15 (3 eval days: 1× 50-word + 2× 125k), and T16 (2 eval days: 1× 50-word + 1× 125k).

## Step 3 — Convert MAT sessions to 20 ms trainer HDF5

*Where the test set appears:* plain `.mat` open-loop blocks map to `data_train.hdf5`; closed-loop inner-speech `*_eval.mat` blocks map directly to `data_val.hdf5` (exact publisher eval trials: 100 for T12, 105 for T15, 85 for T16). Features are canonicalized to 20 ms bins (`10 ms` pair-compressed, `33 ms` linearly interpolated), reordered to `[spikePow, TX]`, and per-block z-scored.

```powershell
python studies/20250821_kunz/code/prepare_data.py
```

Expected: per-session HDF5 folders under `studies/20250821_kunz/data/processed/hdf5/`.

*(Optional: construct the 3-fold block-level holdout split on T16 attempted speech with `python studies/20250821_kunz/code/make_t16_holdout.py`.)*

## Step 4 — Train 5-layer GRU phoneme decoders (`mixed` condition)

`train.py` takes `PARTICIPANT (t12|t15|t16) ARM (mixed|imagined|attempted) BATCHES RUN_DIRECTORY [VALIDATION_INTERVAL]`:

```powershell
python studies/20250821_kunz/code/train.py t12 mixed 10000 studies/20250821_kunz/results/reader_t12_mixed 500
python studies/20250821_kunz/code/train.py t15 mixed 10000 studies/20250821_kunz/results/reader_t15_mixed 500
python studies/20250821_kunz/code/train.py t16 mixed 10000 studies/20250821_kunz/results/reader_t16_mixed 500
```

## Step 5 — Evaluate greedy PER and export CTC logits

Score greedy PER on each participant's closed-loop `*_eval` inner-speech trials:

```powershell
python studies/20250821_kunz/code/evaluate.py studies/20250821_kunz/results/reader_t12_mixed t12
python studies/20250821_kunz/code/evaluate.py studies/20250821_kunz/results/reader_t15_mixed t15
python studies/20250821_kunz/code/evaluate.py studies/20250821_kunz/results/reader_t16_mixed t16
```

Expected (from-scratch on the small released subsets; the paper reports WER only, not PER):
- **T12** (1 day, 50-word, 100 trials): greedy PER **61.4%**
- **T15** (3 days, 105 trials): greedy PER **59.7 ± 8.38%** (50w `51.5%`, 125k `54.4% / 67.2%`)
- **T16** (2 days, 85 trials): greedy PER **61.5 ± 12.13%** (50w `52.2%`, 125k `69.4%`)

Export per-trial CTC log-probabilities (`kunz_logits.hdf5` inside each run directory):

```powershell
python studies/20250821_kunz/code/infer.py studies/20250821_kunz/results/reader_t12_mixed
python studies/20250821_kunz/code/infer.py studies/20250821_kunz/results/reader_t15_mixed
python studies/20250821_kunz/code/infer.py studies/20250821_kunz/results/reader_t16_mixed
```

## Step 6 — Phoneme → Word decoding (unified 3.10 GB 5-gram KenLM + OPT-6.7B)

Uses the same C++ binary (`~/bin/ctc_phoneme_kenlm`) and Hugging Face 5-gram KenLM bundle ([`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)) as [Card 2024 Step 6](../20240815_card/README.md#step-6--phoneme--word-unified-310-gb-5-gram-kenlm--opt-67b).

**One-time download (skip if already downloaded):**

```powershell
# Optional mirror for mainland China:
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**Step 6a — First-pass 5-gram KenLM beam search (WSL, 2.97 GB RAM):**

Because from-scratch inner-speech PER is ≈ 60% (well above the ≈ 25% LM phase-transition crossover), set `--blank-penalty 1.0 --word-bonus 0.0` to avoid runaway word insertions (repeat for `t12`, `t15`, `t16`):

```bash
for P in t12 t15 t16; do
  python3 shared/tools/decode_phonemes_kenlm.py \
    --binary ~/bin/ctc_phoneme_kenlm \
    --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
    --lexicon studies/20240815_card/data/language_models/kenlm_5gram/lexicon_numbers.txt \
    --logits studies/20250821_kunz/results/reader_${P}_mixed/kunz_logits.hdf5 \
    --out-dir studies/20250821_kunz/results/reader_kenlm5_${P} \
    --ac-scale 0.36 --blank-penalty 1.0 --word-bonus 0.0 \
    --beam 800 --beam-margin 22.0 --max-per-ctx 12 --nbest 100 --threads 16
done
```

Expected (≈ 15–18 s wall per participant on 16 threads; peak host RSS **2.97 GB**):
- **T12** (100 trials): first-pass pooled WER **85.26%** (Oracle `53.56%`)
- **T15** (105 trials, 3 days): first-pass pooled WER **76.02%** (Oracle `56.88%`)
- **T16** (85 trials, 2 days): first-pass pooled WER **75.68%** (Oracle `58.31%`)

**Step 6b — Second-pass OPT-6.7B rescoring (Windows GPU, FP16, 13.0 GB VRAM):**

```powershell
# T12 (validation-selected OPT weights: acs=0.40, alpha=0.70; fixed 0.30/0.55 gives 92.14%):
python shared/tools/opt_rescore.py `
  studies/20250821_kunz/results/reader_kenlm5_t12/nbest.tsv `
  studies/20250821_kunz/results/reader_kenlm5_t12/opt_selected.tsv `
  --ref-tsv studies/20250821_kunz/results/reader_kenlm5_t12/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.40 --alpha 0.70 --length-penalty 0.0 --augment 20 --batch 48

# T15 (acs=0.40, alpha=0.30):
python shared/tools/opt_rescore.py `
  studies/20250821_kunz/results/reader_kenlm5_t15/nbest.tsv `
  studies/20250821_kunz/results/reader_kenlm5_t15/opt_selected.tsv `
  --ref-tsv studies/20250821_kunz/results/reader_kenlm5_t15/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.40 --alpha 0.30 --length-penalty 0.0 --augment 20 --batch 48

# T16 (acs=0.36, alpha=0.40):
python shared/tools/opt_rescore.py `
  studies/20250821_kunz/results/reader_kenlm5_t16/nbest.tsv `
  studies/20250821_kunz/results/reader_kenlm5_t16/opt_selected.tsv `
  --ref-tsv studies/20250821_kunz/results/reader_kenlm5_t16/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.36 --alpha 0.40 --length-penalty 0.0 --augment 20 --batch 48
```

Expected (≈ 40–55 s per participant on RTX 5060 Ti, peak VRAM **12.98 GB**):
- **T12** (1 day, 50w, 100 trials): **81.57%**
- **T15** (all 3 days, 105 trials): **74.72%** pooled (`76.12 ± 27.50%` equal-day); **125k 2-day subset (55 trials, Table 2)**: **91.96 ± 2.71%**
- **T16** (all 2 days, 85 trials): **73.95%** pooled (`72.50 ± 32.94%` equal-day); **125k 1-day subset (35 trials, Table 2)**: **95.79%**

## Step 7 — (Optional) Unified session format (HDF5) + validation

```powershell
python studies/20250821_kunz/code/export_sessions.py --session t12.2023.11.28_attempted_50words
python shared/tools/validate_session.py studies/20250821_kunz/data/processed/t12/dryad_gf1vhhn1j_2023-11-28_attempted_50words.h5 --source trials
```

## Notes

- **Why offline WER is much higher than the paper's online WER (24% / 54% / 52%)**: the Dryad release provides only 1–3 inner-speech sessions per participant without the authors' longitudinal pre-trained online checkpoints. When acoustic PER ≈ 60% (> 25% LM crossover), 125k-word language models cannot recover target words from noisy phoneme posteriors. See `code/20261028_gap_decomposition.py` and the [evaluation protocol](docs/20261124_evaluation_protocol/README.md) for the full attribution.
- For T12, the continuous arrays in the `.mat` file contain 128 electrodes whereas `sentenceFeatures` is an 8-bit 256-column-per-half copy; `convert_kunz.py` reads `sentenceFeatures` directly.
