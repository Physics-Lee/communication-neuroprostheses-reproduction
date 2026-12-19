# `studies/20231201_fan` — Fan et al., *NeurIPS* 2023 (Handwriting CORP, T5): zero → CER → WER

All commands run from the repository root. [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background and comparison rules: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

- **Paper**: Fan, C. et al. Plug-and-Play Stability for Intracortical Brain-Computer Interfaces: A One-Year Demonstration of Seamless Brain-to-Text Communication. In *NeurIPS 2023*, 42258–42270. [doi:10.52202/075280-1831](https://doi.org/10.52202/075280-1831)
- **Dataset & Pretrained Seed Weights**: Dryad [`doi:10.5061/dryad.hqbzkh1p6`](https://doi.org/10.5061/dryad.hqbzkh1p6)
- **Upstream Code**: [`cffan/CORP`](https://github.com/cffan/CORP)

| Budget | Wall time |
|---|---|
| Steps 0–2 (download & extract `CORP_data_release.zip`, 3.57 GB) | ≈ 5 min |
| Step 3 (frozen seed baseline across 10 follow-up days, 403 days) | ≈ 3 min |
| Step 4 (strictly held-out CORP adaptation v7 + logit export, 10 days, `--backend torch-cuda`) | ≈ 10–15 min on RTX 5060 Ti (4.0 GB VRAM) |
| Step 5 (Character → Word: unified 1.75 GB 5-gram KenLM + OPT-6.7B) | ≈ 8 s CPU (16 workers, 1.81 GB RAM) + ≈ 37 s GPU (FP16 OPT-6.7B, 13.0 GB VRAM) |

## Step 0 — Environment (once)

Requires an **NVIDIA CUDA GPU with ≥ 8 GB VRAM** (`16 GB` for FP16 OPT-6.7B rescoring; `tensorflow` 2.14 for TFRecord/seed-checkpoint reading) and **WSL (Ubuntu)** with `pip install kenlm`.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20231201_fan
```

## Step 1 — Download → save as

| From [Dryad](https://doi.org/10.5061/dryad.hqbzkh1p6) | Save as | Size |
|---|---|---|
| `CORP_data_release.zip` | `studies/20231201_fan/data/raw/dryad_hqbzkh1p6/dryad_hqbzkh1p6__CORP_data_release.zip` | 3.57 GB |

## Step 2 — Extract

```powershell
python -m zipfile -e "studies/20231201_fan/data/raw/dryad_hqbzkh1p6/dryad_hqbzkh1p6__CORP_data_release.zip" "studies/20231201_fan/data/extracted/dryad_hqbzkh1p6"
```

Expected: `data/extracted/dryad_hqbzkh1p6/CORP_data_release/` containing 11 seed sessions, 10 follow-up online evaluation sessions (`no_recalibration` and `recalibration` arms spanning 403 days), and `pretrained_seed_model/ckpt-12500`.

## Step 3 — (Optional) Score the frozen seed decoder (no recalibration)

Verifies the released seed checkpoint before adaptation (illustrating the 403-day neural drift):

```powershell
$env:BCI_RUN_ID = "reader_seed_baseline"
python studies/20231201_fan/code/infer.py
```

Expected: raw CER drifts from **2.65%** (Day 7) to **34.71%** (Day 403) without recalibration.

## Step 4 — Run strictly held-out CORP recalibration (v7) and export logits

*Where the test set appears:* the publisher release does not pre-cut a separate test split for the 10 follow-up sessions. To prevent adaptation leakage, `evaluate.py` (`reproduce_paired_wer.py`) strictly reserves the **last 6 trials of each follow-up session** (10 days × 6 = **60 held-out trials**, 500 words) *before* running per-session CORP adaptation (500 steps, 30% seed replay) on the earlier trials using the authors' recorded online pseudo-labels, then exports the held-out CTC logits (`--save-logits`):

```powershell
# Quick 1-session smoke check:
python studies/20231201_fan/code/evaluate.py `
  --study studies/20231201_fan `
  --output studies/20231201_fan/results/reader_paired_v7_smoke `
  --sessions 1 --steps 500 --backend torch-cuda --save-logits

# Full 10-session held-out CORP replay (60 trials):
python studies/20231201_fan/code/evaluate.py `
  --study studies/20231201_fan `
  --output studies/20231201_fan/results/reader_paired_v7 `
  --sessions 10 --steps 500 --backend torch-cuda --save-logits
```

Expected (60 strictly held-out trials across 10 days):
- Greedy raw CER: **12.39 ± 3.33%** (pooled `12.20%`) vs. paper p.8 online CORP raw CER **6.35 ± 1.75%**.
- Outputs `logits_manifest.json` and per-trial `.npz` logits inside `results/reader_paired_v7/`.

## Step 5 — Character → Word decoding (unified 1.75 GB 5-gram KenLM + OPT-6.7B)

*Substituted LM disclosure:* Fan et al. (2023) did not release their online 130k-word Kaldi 3-gram + GPT-2 XL language model. A seed-trained character 5-gram collapses on held-out trials (`43.8%` WER), and substituting the Willett 2021 50k bigram gives `34.80%` (5 failed trials). Decoding the **exact same frozen v7 logits** with our unified **1.75 GB 125k-word 5-gram KenLM (`G5.trie.bin`)** eliminates all failures and recovers paper-grade accuracy.

**One-time download from Hugging Face ([`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)):**

```powershell
# Optional mirror for mainland China:
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**Step 5a — First-pass 5-gram KenLM beam search (WSL, 1.81 GB RAM; requires `pip install kenlm`):**

```bash
python3 shared/tools/decode_chars_kenlm.py \
  --study fan23 \
  --input studies/20231201_fan/results/reader_paired_v7/logits_manifest.json \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --words studies/20240815_card/data/language_models/kenlm_5gram/words.txt \
  --out-dir studies/20231201_fan/results/reader_kenlm5 \
  --alpha 0.8 --beta 0.0 --beam 250 --topk 8 \
  --boundary strict --nbest 100 --workers 16
```

Expected (10 days, 60 trials, 500 words; ≈ 8 s on 16 workers; peak host RSS **1.81 GB**; 0 empty):

```text
First-pass 1-best pooled WER : 6.40%  (equal-day 6.49 ± 3.94%, 100-best Oracle 2.80%, 0 failures)
Outputs: final.tsv, nbest.tsv, trials.csv, summary.json
```

**Step 5b — Second-pass OPT-6.7B rescoring (Windows GPU, FP16, 13.0 GB VRAM):**

Uses fixed zero-tuning weights (`--acs 1.25 --alpha 0.50`, where `1.25 = 1 / 0.8`):

```powershell
python shared/tools/opt_rescore.py `
  studies/20231201_fan/results/reader_kenlm5/nbest.tsv `
  studies/20231201_fan/results/reader_kenlm5/opt_fixed_a05.tsv `
  --ref-tsv studies/20231201_fan/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 1.25 --alpha 0.50 --length-penalty 0.0 --augment 20 --batch 48
```

Expected (RTX 5060 Ti 16 GB ≈ 37 s, peak VRAM **12.95 GB**):
- **Fixed weights (`--acs 1.25 --alpha 0.50`, Table 2)**: pooled WER **6.40%**, equal-day mean **6.45 ± 4.04%** (vs. paper online CORP **6.16 ± 2.28%**).
- **Swept weights (`--acs 0.875 --alpha 0.50`)**: pooled WER **4.60%**, equal-day mean **4.71 ± 3.62%**.

## Step 6 — (Optional) Unified session format (HDF5) + validation

```powershell
python studies/20231201_fan/code/export_sessions.py --session t5.2022.09.29
python shared/tools/validate_session.py studies/20231201_fan/data/processed/t5/dryad_hqbzkh1p6_2022-09-29.h5 --source trials
```

## Notes

- **Why v7 instead of v6**: An earlier archive (`tier3_corp_sim_v6.json`, `6.20%` CER) allowed the last 6 scored trials to enter the adaptation pool via pseudo-labels. Always use the strictly held-out **v7** protocol (`reproduce_paired_wer.py`), which isolates the last 6 trials per day before adaptation (`0/60` sandwiched).
- Re-scoring the authors' released online transcripts directly (`code/rescore_official_outputs.py`) yields `4.0 ± 1.2%` equal-day (`4.10%` pooled) on the 10 released sessions.
