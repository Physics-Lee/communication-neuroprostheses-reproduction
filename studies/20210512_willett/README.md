# `studies/20210512_willett` — Willett et al., *Nature* 2021 (Handwriting, T5): zero → CER → WER

All commands run from the repository root. [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background and comparison rules: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

- **Paper**: Willett, F. R., Avansino, D. T., Hochberg, L. R., Henderson, J. M. & Shenoy, K. V. High-performance brain-to-text communication via handwriting. *Nature* **593**, 249–254 (2021-05-12). [doi:10.1038/s41586-021-03506-2](https://doi.org/10.1038/s41586-021-03506-2)
- **Dataset**: Dryad [`doi:10.5061/dryad.wh70rxwmv`](https://doi.org/10.5061/dryad.wh70rxwmv)
- **Upstream Code**: [`fwillett/handwritingBCI`](https://github.com/fwillett/handwritingBCI) (legacy TF 1.15 RNN ported to native PyTorch under `code/torch_port/`)

| Budget | Wall time |
|---|---|
| Steps 0–3 (download, extract, decode authors' released RNN matrices directly) | ≈ 5 min |
| Step 4 (PyTorch CharSeqRNN retrain from scratch on `HeldOutTrials`) | ≈ 1–2 h on RTX 5060 Ti 16 GB |
| Step 6 (Character → Word: unified 1.75 GB 5-gram KenLM + OPT-6.7B) | ≈ 10 s CPU (16 workers, 1.81 GB RAM) + ≈ 1–2 min GPU (FP16 OPT-6.7B, 13.1 GB VRAM) |

## Step 0 — Environment (once)

Requires an **NVIDIA CUDA GPU with ≥ 8 GB VRAM** (`16 GB` for FP16 OPT-6.7B rescoring) and **WSL (Ubuntu)** with `pip install kenlm` for the Python character-trie KenLM decoder.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20210512_willett
```

## Step 1 — Download → save as

| From [Dryad](https://doi.org/10.5061/dryad.wh70rxwmv) | Save as | Size |
|---|---|---|
| `handwritingBCIData.tar.gz` | `studies/20210512_willett/data/raw/dryad_wh70rxwmv/dryad_wh70rxwmv__handwritingBCIData.tar.gz` | 1.41 GB |

## Step 2 — Extract

```powershell
mkdir -Force studies/20210512_willett/data/extracted/dryad_wh70rxwmv | Out-Null
tar -xzf "studies/20210512_willett/data/raw/dryad_wh70rxwmv/dryad_wh70rxwmv__handwritingBCIData.tar.gz" -C "studies/20210512_willett/data/extracted/dryad_wh70rxwmv"
```

Expected: `data/extracted/dryad_wh70rxwmv/handwritingBCIData/` containing `Datasets/` (10 T5 sessions), `RNNTrainingSteps/` (official Step 2 HMM alignments and Step 6 KaldiMatrices for both `HeldOutTrials` and `HeldOutBlocks`), and `BigramLM/`.

## Step 3 — (Optional) Build memory-mapped synthetic data

If you plan to train with synthetic sentences (matching the paper's full data-augmentation regime), build the streaming `numpy.memmap` synthetic cache (avoids the 56 GB RAM OOM of upstream eager concatenation):

```powershell
python studies/20210512_willett/code/prepare_data.py --cvPart HeldOutTrials --phase both
```

*(You can skip Step 3 and train directly on real data in Step 4, or jump straight to Step 6 to decode the authors' released Step 6 KaldiMatrices.)*

## Step 4 — Train the PyTorch handwriting RNN (replaces legacy TF 1.15)

*Where the test set appears:* Willett et al. (2021) release two cross-validation partitions: **`HeldOutTrials`** (10 days, 63 test sentences — 5 online evaluation dates = 33 trials used in Table 2; note that 47/63 trials sit between same-block training trials) and **`HeldOutBlocks`** (7 days, 228 test sentences, strictly block-disjoint).

```powershell
# Smoke test (500 batches):
python studies/20210512_willett/code/train.py --partition HeldOutTrials --nBatches 500 --outputDir studies/20210512_willett/results/reader_smoke

# Full reproduction on HeldOutTrials (use --partition HeldOutBlocks for the block-disjoint split):
python studies/20210512_willett/code/train.py --partition HeldOutTrials --outputDir studies/20210512_willett/results/reader_heldout_trials
```

Expected: self-trained PyTorch CharSeqRNN achieves raw CER **4.71 ± 1.88%** on `HeldOutTrials` (63 trials) vs. the paper's official offline checkpoint **2.78 ± 1.43%**.

## Step 5 — Run inference and export Kaldi-format character log-prob matrices

Run neural inference on the held-out split, then convert RNN outputs into the 32-column `kaldiMat_*.txt` format (`5×` downsampling + character-start fake blank + official channel order):

```powershell
python studies/20210512_willett/code/infer.py `
  --partition HeldOutTrials `
  --runDir studies/20210512_willett/results/reader_heldout_trials

python studies/20210512_willett/code/step6_make_kaldimat.py `
  --inferDir studies/20210512_willett/results/reader_heldout_trials/step5_inference `
  --cvPart HeldOutTrials
```

Expected: `step6_kaldimat/HeldOutTrials/<session>/kaldiMat_<i>.txt` for all held-out sentences.

## Step 6 — Character → Word decoding (unified 1.75 GB 5-gram KenLM + OPT-6.7B)

Instead of compiling the legacy Kaldi 50k bigram WFST + GPT-2 XL stack (26.9 GB peak RAM), our unified character decoder ([`shared/tools/decode_chars_kenlm.py`](../../shared/tools/decode_chars_kenlm.py)) reuses the **exact same 1.75 GB 125k-word 5-gram KenLM (`G5.trie.bin`)** shared across all seven brain-to-text studies.

**One-time setup — download the shared 1.75 GB KenLM bundle from Hugging Face ([`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)):**

```powershell
# Optional mirror for mainland China:
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

*(Prefer to rebuild `G5.trie.bin` from the official Dryad `G.fst` yourself? See the [Card 2024 Optional Appendix](../20240815_card/README.md#optional-appendix--build-g5triebin-yourself-from-the-official-gfst).)*

**Step 6a — First-pass 5-gram KenLM beam search (WSL, 1.81 GB RAM; requires `pip install kenlm`):**

`--input` accepts either `studies/20210512_willett/data/extracted/dryad_wh70rxwmv/handwritingBCIData` (to score the authors' released Step 6 KaldiMatrices directly) or a `manifest.json` pointing to your self-trained `step6_kaldimat/` directory:

```bash
python3 shared/tools/decode_chars_kenlm.py \
  --study willett21 \
  --cv-part HeldOutTrials \
  --input studies/20210512_willett/data/extracted/dryad_wh70rxwmv/handwritingBCIData \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --words studies/20240815_card/data/language_models/kenlm_5gram/words.txt \
  --out-dir studies/20210512_willett/results/reader_kenlm5_trials \
  --alpha 1.3 --beta 0.5 --beam 250 --topk 8 \
  --boundary strict --nbest 100 --workers 16
```

*(Swap `--cv-part HeldOutBlocks` to decode the 7-day, 228-trial strictly block-disjoint split.)*

Expected (≈ 10 s on 16 workers; peak host RSS **1.81 GB**; 0 empty):
- **Self-trained PyTorch RNN (`HeldOutTrials`, 63 trials / 10 days)**: first-pass pooled WER **3.79%** (`4.92 ± 5.08%`, Oracle `2.12%`).
- **Authors' released matrices (`HeldOutTrials`, 63 trials)**: first-pass pooled WER **3.34%** (`4.23 ± 4.11%`, Oracle `1.82%`).
- **Authors' released matrices (`HeldOutBlocks`, 228 trials / 7 days)**: first-pass pooled WER **2.20%** (`2.25 ± 1.62%`, Oracle `1.15%`).

**Step 6b — Second-pass OPT-6.7B rescoring (Windows GPU, FP16, 13.1 GB VRAM):**

Uses fixed zero-tuning weights (`--acs 0.7692 --alpha 0.50`, where `0.7692 = 1 / 1.3`):

```powershell
python shared/tools/opt_rescore.py `
  studies/20210512_willett/results/reader_kenlm5_trials/nbest.tsv `
  studies/20210512_willett/results/reader_kenlm5_trials/opt_fixed_a05.tsv `
  --ref-tsv studies/20210512_willett/results/reader_kenlm5_trials/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.7692 --alpha 0.50 --length-penalty 0.0 --augment 20 --batch 48
```

Expected (RTX 5060 Ti 16 GB ≈ 1–2 min, peak VRAM **13.13 GB**):
- **Self-trained PyTorch RNN (`HeldOutTrials`)**: all 10 days pooled WER **3.03%** (`3.48 ± 2.67%`); **5 canonical online evaluation dates (33 trials, Table 2)**: equal-day mean **1.88 ± 1.99%** (pooled `1.52%`, swept `1.49 ± 1.66%`).
- **Authors' released matrices**: `HeldOutTrials` pooled **2.73%** (`3.62 ± 3.99%`); `HeldOutBlocks` pooled **1.83%** (`1.87 ± 1.24%`), outperforming the paper's 50k bigram + GPT-2 baseline (**3.45%**).

## Step 7 — (Optional) Unified session format (HDF5) + validation

```powershell
python studies/20210512_willett/code/export_sessions.py --session t5.2019.05.08
python shared/tools/validate_session.py studies/20210512_willett/data/processed/t5/dryad_wh70rxwmv_2019-05-08.h5 --source trials
```

## Notes

- **Split-leakage caution**: In the official `HeldOutTrials` partition, `63/63` test trials sit adjacent to same-block training trials (`47/63 = 74.6%` sandwiched). Use `HeldOutBlocks` (`0/228` sandwiched) whenever evaluating block-disjoint generalization.
- For legacy Kaldi 50k bigram WFST + GPT-2 XL anchor runs (`code/decode.py`, `code/step7_rescore_gpt2.py`), see the [evaluation protocol](docs/20261124_evaluation_protocol/README.md).
