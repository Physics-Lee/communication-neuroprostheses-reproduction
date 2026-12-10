# `studies/20260316_jude` — Jude et al., *Nat. Neurosci.* 2026a (Typing, T17 & T18): zero → CER

All commands run from the repository root. Verified 2026-12-07 on a 16 GB laptop GPU (RTX 4090 Laptop, Python 3.14 + torch 2.14). Example session: `t17.2024.04.25` — every session is the same shape with its own conversion parameters. [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

| Budget | Wall time |
|---|---|
| Steps 0–5 (one session, 1,000 batches) | ≈ 15 min |
| All 16 sessions, multisession joint + warm-start (Step 6 — the archived numbers) | ≈ 2 h (T17) / 5–10 h (T18) of training, plus one-time conversion of all 16 sessions |

## Step 0 — Environment (once)

Hardware check — this is the whole "machine selection": an **NVIDIA CUDA GPU with ≥ 8 GB VRAM** (training peaks at 11.5 GB). No other machine requirement; both a desktop and a laptop were verified. Check with `nvidia-smi`. Without a GPU, run the zero-download [companion notebook](tutorial.ipynb) on CPU instead.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20260316_jude
```

## Step 1 — Download → save as

`Data.zip` from [Dryad](https://doi.org/10.5061/dryad.cz8w9gjjk) → `studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip` (19.5 GB). `LanguageModels.zip` is only for word decoding — skip it for CER.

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

## Step 7 — (Optional) Unified session format (HDF5) + validation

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
- Word-level WER needs `LanguageModels.zip` + the WSL `py310lm` decoder: [reader guide](../../docs/20261124_repository_migration/reader_workflow.md).
