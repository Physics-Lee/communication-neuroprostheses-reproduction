# `studies/20240815_card` — Card et al., *New England Journal of Medicine* 2024 (Speech Neuroprosthesis in ALS, T15)

Reproduce the T15 speech neuroprosthesis **from raw neural recordings to the phoneme error rate (PER)** on a single consumer GPU. The word-level stage (WER, 5-gram WFST + LLM rescoring) is a separate downstream step documented in [the reader guide](../../docs/20261124_repository_migration/reader_workflow.md) — everything on this page runs on plain Windows (or Linux) with CUDA.

- **Paper**: Card, N. S. et al. An accurate and rapidly calibrating speech neuroprosthesis. *N. Engl. J. Med.* **391**, 609–618 (2024-08-15). [doi:10.1056/NEJMoa2314132](https://doi.org/10.1056/NEJMoa2314132)
- **Dataset**: Dryad [`doi:10.5061/dryad.dncjsxm85`](https://doi.org/10.5061/dryad.dncjsxm85) — 45 copy-task sessions of participant T15 (~11 GB neural archive, plus a 463 MB released RNN)
- **Upstream code**: [`Neuroprosthetics-Lab/nejm-brain-to-text`](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
- **中文版**: [`README_cn.md`](README_cn.md) — the same guide in Chinese.
- **Companion notebook**: [`tutorial.ipynb`](tutorial.ipynb) — executable cells that recompute the archived metrics from files shipped with the repository in seconds (zero download) and walk the trial → day → reported-result plumbing. This README is the linear from-zero path; the notebook is the interactive verification lab. Command blocks in the notebook mirror these steps — this README is the canonical copy.

## Reproduction summary (archived results)

| Stage | Ours | Reference |
|---|---|---|
| Greedy PER, no language model (full official 120k-batch retrain, 45 sessions) | **10.19%** | author's released checkpoint was selected at val PER **10.10%** (shipped `training_log`); online greedy-PER from the authors' pickle re-scored in-repo: **9.82%** |
| Full pipeline WER (125k 5-gram WFST + OPT-6.7B) | **7.02%** single-seed GRU / **6.25%** pooled BiGRU | paper online aggregate **4.9%**; same-trial online comparator on the released 1,628-trial cohort: **4.50%** pooled, **4.87%** equal-day ([committed replay run](results/20261126_dryad_dncjsxm85__npy__wfst_5gram__online_logit_replay/summary.json)) |

Consumer-PC adaptations behind those numbers: the 300 GB unpruned 5-gram WFST becomes 19.6 GB resident RAM through the mmap + `.idx` decoder ([`wenet_lattice.cc`](../../shared/tools/wenet_lattice.cc)), and the released day-index routing bug (val trials decoded through the previous day's input layer) is fixed by `dump_logits_fixed.py`.

---

## From zero to PER, step by step

Every command below was verified end-to-end on a clean checkout (2026-11-25 acceptance run) and re-verified on a 16 GB laptop GPU (RTX 4090 Laptop, 2026-12-07). Run them from the **repository root**. Expected console output is quoted from those runs.

### Step 0 — What you need

| Budget | Hardware | Wall time |
|---|---|---|
| Quick result with the released RNN (Steps 1–4) | any CUDA GPU ≥ 8 GB, ~30 GB free disk | **≈ 5 minutes** of compute |
| Reader-length training (Steps 1–6, 1,000 optimizer batches) | 16 GB GPU | **≈ 10 minutes** of compute |
| Full official training (120,000 optimizer batches) | 16 GB GPU | **≈ 17–21 hours** (measured: RTX 5060 Ti desktop 21 h; RTX 4090 Laptop 17 h) |

### Step 1 — Set up the environment (once)

The canonical environment is the repository-wide Conda env:

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20240815_card
```

`setup_upstream.py` clones the upstream `nejm-brain-to-text` code (the trainer imports it) and copies the released `t15_copyTaskData_description.csv` into the expected place. The full environment recipe, including the notebook kernel and an alternative pip route, is in the [reader guide](../../docs/20261124_repository_migration/reader_workflow.md).

> **Already-run machine?** The reader path also works on a plain recent Python (verified on Python 3.14 + PyTorch 2.14 with `h5py`, `omegaconf`, `pandas`, `rapidfuzz`): `train_btot25.py` shims `torch.compile` and, when `torchaudio` is absent (its maintenance ended before torch 2.14), falls back to `rapidfuzz` for the trainer's Levenshtein metric.

### Step 2 — Download the data

From [the Dryad release](https://doi.org/10.5061/dryad.dncjsxm85) download:

| File | Save as | Size |
|---|---|---|
| `t15_copyTask_neuralData.zip` | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip` | ~11 GB |
| `t15_pretrained_rnn_baseline.zip` (the released RNN — recommended) | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip` | 463 MB |

The exact archive names matter: scripts resolve `data/raw/<release>/<release>__<publisher filename>`.

### Step 3 — Extract

```powershell
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip" "studies/20240815_card/data/extracted/dryad_dncjsxm85"
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip" "studies/20240815_card/data/checkpoints/dryad_dncjsxm85"
```

Expected results:

- `studies/20240815_card/data/extracted/dryad_dncjsxm85/hdf5_data_final/` containing **45 session folders** (`t15.2023.08.11` … `t15.2025.04.13`), each with `data_train.hdf5`, `data_val.hdf5`, `data_test.hdf5`. **This released HDF5 tree is already the trainer's native input — Card needs no conversion step.**
- `studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline/checkpoint/best_checkpoint` (~507 MB) with `args.yaml` and the authors' `training_log`.

### Step 4 — Quick result: score the authors' released RNN (no training)

This forwards the 1,426 released validation trials through the authors' checkpoint and scores them — your first end-to-end **brain signals → PER** number in about a minute of GPU time:

```powershell
python studies/20240815_card/code/infer.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
python studies/20240815_card/code/score_logits_per.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
```

Expected output (measured 2026-12-07, RTX 4090 Laptop; infer ≈ 52 s, scorer < 10 s):

```text
saved ...t15_pretrained_rnn_baseline/t15_logits_fixed.hdf5 (1426 trials)
greedy PER (no language model): 0.10183
  pooled over 41 sessions, 4215 edits / 41392 reference tokens
```

Cross-checks that make this a real reproduction anchor — three independent numbers now agree to within 0.1 pp: the checkpoint's own shipped `training_log` ends with `Best avg val PER achieved: 0.10101` (the authors' selection metric on the same val split), your fresh forward pass scores **10.18%**, and our full 120k-batch retrain reaches **10.19%**. The greedy PER you just computed is the acoustic stage of the pipeline — the part before any language model.

### Step 5 — Train your own model from scratch

Reader budget (1,000 optimizer batches ≈ 10 minutes on a 16 GB GPU):

```powershell
$run = "studies/20240815_card/results/20261207_reader_train/runtime"
python studies/20240815_card/code/train.py 1000 $run 1000
```

Expected output (measured 2026-12-07):

```text
sessions: 45 (val days: 41) | optimizer batches: 1000 | micro-batch 32 x accum 2 | val every 1000 opt-steps
...
Best avg val PER achieved: 0.40397      ← reader budget (1,000 batches ≈ 0.8% of the official run)
Total training time: 10.30 minutes
```

That is the honest shape of the learning curve: 10 batches → PER 1.19; 1,000 batches → **0.404**; the full 120,000-batch run → **0.102** (archived). The reader budget buys you a model that decodes most frames to something plausible; the last 30 points of PER come from the long tail of training.

Full official budget — the exact recipe behind the archived 10.19% (drop-in replacement of the numbers; ~17–21 h):

```powershell
python studies/20240815_card/code/train.py 120000 "studies/20240815_card/results/<date>_full_train/runtime" 2000
```

Notes on what the trainer does: it keeps the official 45-session list and `dataset_probability_val` split exactly as released (41 of 45 days have a val split), reproduces the official 64-trial batch as micro-batch 32 × gradient-accumulation 2, and validates greedy PER every `val_every` optimizer steps — that final print **is** your metric.

### Step 6 — Score your run from its dumped logits

```powershell
python studies/20240815_card/code/infer.py $run
python studies/20240815_card/code/score_logits_per.py $run
```

`infer.py` re-runs the validation trials with **corrected day-index routing** (`dump_logits_fixed.py` — the released dump scripts routed every val trial through the previous day's input layer; see [`code/README.md`](code/README.md)) and `score_logits_per.py` applies the official greedy fold (argmax → collapse repeats → drop CTC blank). Expect the scorer to match the trainer's printed val PER to well under half a percent relative (single-trial vs batched bf16 inference rounding).

### Step 7 — (Optional) Audit layer: session export and split manifests

```powershell
python studies/20240815_card/code/export_sessions.py --session t15.2023.08.13
python shared/tools/validate_session.py studies/20240815_card/data/processed/t15/dryad_dncjsxm85_t15.2023.08.13.h5 --source trials
python studies/20240815_card/code/build_split_manifest.py
```

`validate_session.py --source trials` re-reads every exported trial from its publisher file and compares — the export can only pass if the released archive is intact. The split CSVs in `data/splits/` document which trials every archived score used (see [the splits README](data/splits/README.md)).

### Step 8 — What this PER means, and where the WER lives

- The greedy PER above is computed on the **released validation split** of 41 sessions (1,426 trials) — the only labeled held-out data in the release. The released `data_test.hdf5` files carry no cue labels, so no one can score them; see [the evaluation protocol](docs/20261124_evaluation_protocol/README.md) for what can and cannot be compared with the paper's online numbers.
- The **authors' own online records** are scored in one command — `python shared/tools/pkl_online_metrics.py` prints, from the released `t15_copyTask.pkl`, the online system's greedy PER **9.82%** and post-LM WER **4.50%** on the 1,628-trial 125k cohort. That is the online comparator your offline PER sits next to (different trial cohort — see the protocol page).
- **"Same test set" means same sessions *and* same trials in the same order.** Verify a fresh score against `data/splits/dryad_dncjsxm85__archived_evaluation.csv` row for row before comparing it with anything.
- The word-level stage (WER) consumes the logits you exported in Step 6 through the mmap 5-gram WFST decoder in WSL — follow [speech word error rate in the reader guide](../../docs/20261124_repository_migration/reader_workflow.md) when you are ready.
