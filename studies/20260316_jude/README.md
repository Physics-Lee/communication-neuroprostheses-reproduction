# `studies/20260316_jude` — Jude et al., *Nat. Neurosci.* 2026a (Typing, T17 & T18): zero → CER → WER

All commands run from the repository root. Verified 2026-12-07 on a 16 GB laptop GPU (RTX 4090 Laptop, Python 3.14 + torch 2.14). Example session: `t17.2024.04.25` — every session is the same shape with its own conversion parameters. [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

| Budget | Wall time |
|---|---|
| Steps 0–5 (one session, 1,000 batches) | ≈ 15 min |
| All 16 sessions, multisession joint + warm-start (Step 6 — the archived numbers) | ≈ 2 h (T17) / 5–10 h (T18) of training, plus one-time conversion of all 16 sessions |
| Step 7 (Character → Word: unified 1.75 GB 5-gram KenLM + OPT-6.7B) | ≈ 36 s CPU (16P, 1.81 GB RAM) + ≈ 2 min GPU (FP16 OPT-6.7B, 12.9 GB VRAM) |

## Step 0 — Environment (once)

Hardware check — this is the whole "machine selection": an **NVIDIA CUDA GPU with ≥ 8 GB VRAM** (training peaks at 11.5 GB). No other machine requirement; both a desktop and a laptop were verified. Check with `nvidia-smi`. Without a GPU, run the zero-download [companion notebook](tutorial.ipynb) on CPU instead.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20260316_jude
```

## Step 1 — Download → save as

`Data.zip` from [Dryad](https://doi.org/10.5061/dryad.cz8w9gjjk) → `studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip` (19.5 GB). Skip `LanguageModels.zip` for both CER and our unified 1.75 GB KenLM WER path (Step 7) — it is only needed if you want to re-run the legacy 16 GB WFST anchor.

## Step 2 — Extract

```powershell
python -m zipfile -e "studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip" "studies/20260316_jude/data/extracted/dryad_cz8w9gjjk"
```

Expected: `data/extracted/dryad_cz8w9gjjk/Data/t17/` and `.../Data/t18/`, 8 session folders each with the publisher's `.mat` typing blocks.

## Step 3 — Convert one session (MAT → TFRecord → NPZ)

*Where the test set is selected:* the trailing `20` in the first command is the official `num_test_trials` for this session — kept trials are shuffled with a fixed NumPy seed 9 and the last 20 become the test set (60/20). These are the authors' per-session conversion parameters (recorded per session in `mat_to_tfrecord_params.json`), so any fresh run gets trial-identical test sets to the archived runs.

```powershell
python studies/20260316_jude/code/prepare_data.py t17.2024.04.25 1,3,4,5 20
python studies/20260316_jude/code/pytorch_port/export_tfrecord_to_npz.py t17.2024.04.25
```

Expected: `data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz` (train 60 / test 20). All 16 sessions: loop over [`data/splits/dryad_cz8w9gjjk__typing_conversion.csv`](data/splits/dryad_cz8w9gjjk__typing_conversion.csv) with the same two commands.

## Step 4 — Train (reader budget)

```powershell
$inputFile = "studies/20260316_jude/data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz"
$run = "studies/20260316_jude/results/20261207_reader_train/runtime"
python studies/20260316_jude/code/pytorch_port/train.py --npz $inputFile --out $run --n-features 768 --batches 1000
```

Expected (12 min):

```text
trials: train=60 test=20
FINAL val CER 0.6735 | best 0.6735 | total 0.20 h
TRAIN_DONE
```

Same command with `--batches 10000` trains this single session to its full budget (archived early-stop run: best CER **0.27**); the multisession arm (Step 6) reaches **0.2031** on this session. Both participants take `--n-features 768`.

## Step 5 — Export held-out predictions

```powershell
python studies/20260316_jude/code/infer.py $run $inputFile
```

Expected: `DUMP_DONE: 20 trials -> ...\test_logits.npz`

## Step 6 — (Optional) Multisession arm — the archived numbers

```powershell
python studies/20260316_jude/code/pytorch_port/train_multisession.py --participant t17 --out-root <run-root>
```

Expected: per-session `final_report.json` under `<run-root>/<arm>/<session>/`; this session reports `best_cer 0.2031 @ joint+1075` (archived comparator: [multisession summary](results/20261124_import_multisession/t17/multisession_summary.json)).

## Step 7 — Character → Word (unified 1.75 GB 5-gram KenLM + OPT-6.7B)

Instead of downloading the 16 GB `LanguageModels.zip` WFST (`Typing5gramPunc`), our unified character decoder ([`shared/tools/decode_chars_kenlm.py`](../../shared/tools/decode_chars_kenlm.py)) shares the exact same **1.75 GB 125k-word 5-gram KenLM (`G5.trie.bin`)** and 125k `words.txt` used by the speech studies, swapping only the lexicon prefix tree from phonemes to characters.

**Prerequisite (once) — Download the shared 1.75 GB KenLM bundle from Hugging Face ([`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)):**

```powershell
# Optional mirror for fast download in mainland China:
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**Step 7a — First-pass 5-gram KenLM beam search (WSL, 1.81 GB RAM; requires `pip install kenlm`):**

`--input` points to a root folder containing `<participant>/<session>/test_logits.npz` (for example the multisession run root from Step 6, or a directory wrapping your single-session Step 5 `test_logits.npz` under `t17/<session>/`). T17 and T18 are scored strictly separately (pass `--participant t17` or `--participant t18` to decode one participant at a time):

```bash
python3 shared/tools/decode_chars_kenlm.py \
  --study jude26a \
  --input <multisession-run-root> \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --words studies/20240815_card/data/language_models/kenlm_5gram/words.txt \
  --out-dir studies/20260316_jude/results/reader_kenlm5 \
  --alpha 1.0 --beta 0.5 --beam 250 --topk 8 \
  --boundary blank --free-close-penalty 2.5 --nbest 100 --workers 16
```

Expected (all 16 sessions, 275 trials; ≈ 36 s wall on 16 processes; peak host RSS **1.81 GB**):

```text
T17 (8 days, 134 trials): 1-best pooled WER 13.09% (Oracle 9.39%)
T18 (8 days, 141 trials): 1-best pooled WER  3.39% (Oracle 1.81%)
outputs: final.tsv, nbest.tsv, trials.csv, summary.json
```

**Step 7b — Second-pass OPT-6.7B rescoring (Windows GPU, FP16, 12.9 GB VRAM):**

Uses fixed zero-tuning weights (`--acs 1.0 --alpha 0.50`); `--model` accepts either `facebook/opt-6.7b` or a local OPT-6.7B directory:

```powershell
python shared/tools/opt_rescore.py `
  studies/20260316_jude/results/reader_kenlm5/nbest.tsv `
  studies/20260316_jude/results/reader_kenlm5/opt_fixed_a05.tsv `
  --ref-tsv studies/20260316_jude/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 1.0 --alpha 0.50 --length-penalty 0.0 --augment 20 --batch 48
```

Expected (≈ 2 min on RTX 5060 Ti 16 GB, peak VRAM **12.86 GB**):
- **T17**: pooled 8-day WER **12.80%**; 6 online evaluation dates equal-day mean **11.40 ± 7.49%**.
- **T18**: pooled 8-day WER **3.05%**; 7 online evaluation dates equal-day mean **3.10 ± 2.25%** (halving the 16 GB WFST anchor's 7.61 ± 2.69%).

## Step 8 — (Optional) Unified session format (HDF5) + validation

The repository's cross-study contribution: one HDF5 schema ([`shared/session_format.py`](../../shared/session_format.py)) shared by all eight studies, written under `data/processed/<participant>/<release>_<date>.h5`. Trainers deliberately read their native inputs instead — this layer is the audit and cross-study tooling interface. Export one session and verify it re-reads identically from the publisher archive:

```powershell
python studies/20260316_jude/code/export_sessions.py --session t17.2024.04.25
python shared/tools/validate_session.py studies/20260316_jude/data/processed/t17/dryad_cz8w9gjjk_2024-04-25.h5 --source trials
```

Expected:

```text
written   t17.2024.04.25: 80 trials, 518.6 MiB -> ...dryad_cz8w9gjjk_2024-04-25.h5
    source trace: 80/80 trials re-read and identical
1 passed, 0 failed
```

## Notes

- The released test split doubles as checkpoint selection (`best_cer` = best *test* CER) — protocol-matched to the archived runs and the paper's per-session best values; treat numbers as comparators, not untouched tests.
- Conversion is deterministic, so a fresh run's test trials are trial-identical to the archived runs — that is what makes the committed cross-machine check (+0.24 / −0.02 pp) meaningful.
- Word-level WER defaults to the unified 1.75 GB 5-gram KenLM + OPT-6.7B stack in Step 7 (`1.81 GB` RAM, no `LanguageModels.zip` or `py310lm` required). For the legacy 16 GB `Typing5gramPunc` WFST anchor (`py310lm`), see the [reader guide](../../docs/20261124_repository_migration/reader_workflow.md).
