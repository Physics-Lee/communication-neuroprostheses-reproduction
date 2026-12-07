# `studies/20260316_jude` — Jude 等，《Nat. Neurosci.》2026a（打字，T17 与 T18）：从零到 CER

所有命令在**仓库根目录**运行。2026-12-07 已在 16 GB 笔记本 GPU（RTX 4090 Laptop，Python 3.14 + torch 2.14）上全程验证。示例 session：`t17.2024.04.25`——所有 session 形状相同，只是转换参数各异。[English version](README.md) · 交互伴侣：[tutorial.ipynb](tutorial.ipynb) · 背景：[评测协议](docs/20261124_evaluation_protocol/README.md)。

| 预算 | 耗时 |
|---|---|
| 第 0–5 步（单个 session，1,000 批） | ≈ 15 分钟 |
| 全部 16 个 session，多会话联合 + 热启动（第 6 步——归档数字的来源） | 训练 ≈ 2 小时（T17）/ 5–10 小时（T18），另加 16 个 session 的一次性转换 |

## 第 0 步 —— 环境（一次性）

硬件检查——这就是全部的"选机器"：**一块 ≥ 8 GB 显存的 NVIDIA CUDA GPU**（训练峰值 11.5 GB）。其余无要求，台式和笔记本都验证过。用 `nvidia-smi` 查看。没有 GPU 时：在 CPU 上跑零下载的[伴侣 notebook](tutorial.ipynb) 代替。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20260316_jude
```

## 第 1 步 —— 下载 → 保存为

从 [Dryad](https://doi.org/10.5061/dryad.cz8w9gjjk) 下载 `Data.zip` → `studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip`（19.5 GB）。`LanguageModels.zip` 只为词级解码准备——算 CER 可跳过。

## 第 2 步 —— 解压

```powershell
python -m zipfile -e "studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip" "studies/20260316_jude/data/extracted/dryad_cz8w9gjjk"
```

预期：`data/extracted/dryad_cz8w9gjjk/Data/t17/` 与 `.../Data/t18/`，各 8 个 session 文件夹，内含发布方 `.mat` 打字 block。

## 第 3 步 —— 转换单个 session（MAT → TFRecord → NPZ）

*测试集在此选取*：第一条命令末尾的 `20` 是该 session 官方的 `num_test_trials`——合格 trial 用固定 NumPy seed-9 洗牌后，最后 20 个即测试集（60/20）。这是作者逐 session 的官方转换参数（各 session 的 `mat_to_tfrecord_params.json` 有记录），因此任何新跑一遍得到的测试集与归档 run 逐 trial 一致。

```powershell
python studies/20260316_jude/code/prepare_data.py t17.2024.04.25 1,3,4,5 20
python studies/20260316_jude/code/pytorch_port/export_tfrecord_to_npz.py t17.2024.04.25
```

预期：`data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz`（train 60 / test 20）。全部 16 个 session：按 [`data/splits/dryad_cz8w9gjjk__typing_conversion.csv`](data/splits/dryad_cz8w9gjjk__typing_conversion.csv) 循环这两条命令。

## 第 4 步 —— 训练（读者预算）

```powershell
$inputFile = "studies/20260316_jude/data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz"
$run = "studies/20260316_jude/results/20261207_reader_train/runtime"
python studies/20260316_jude/code/pytorch_port/train.py --npz $inputFile --out $run --n-features 768 --batches 1000
```

预期（12 分钟）：

```text
trials: train=60 test=20
FINAL val CER 0.6735 | best 0.6735 | total 0.20 h
TRAIN_DONE
```

同一条命令改 `--batches 10000` 即可把该 session 训到完整预算（归档早停 run：best CER **0.27**）；多会话臂（第 6 步）在本 session 达 **0.2031**。两位参与者都用 `--n-features 768`。

## 第 5 步 —— 导出留出集预测

```powershell
python studies/20260316_jude/code/infer.py $run $inputFile
```

预期：`DUMP_DONE: 20 trials -> ...\test_logits.npz`

## 第 6 步 ——（可选）多会话臂——归档数字的来源

```powershell
python studies/20260316_jude/code/pytorch_port/train_multisession.py --participant t17 --out-root <run-root>
```

预期：`<run-root>/<arm>/<session>/` 下逐 session 的 `final_report.json`；本 session 为 `best_cer 0.2031 @ joint+1075`（归档对照：[多会话汇总](results/20261124_import_multisession/t17/multisession_summary.json)）。

## 第 7 步 ——（可选）统一会话格式（HDF5）+ 校验

仓库的跨研究贡献：八个研究共用一套 HDF5 模式（[`shared/session_format.py`](../../shared/session_format.py)），写在 `data/processed/<participant>/<release>_<date>.h5`。训练器刻意只读各自的原生输入——这一层是审计与跨研究工具的接口。导出一个 session 并验证它能从发布原始包逐 trial 回读一致：

```powershell
python studies/20260316_jude/code/export_sessions.py --session t17.2024.04.25
python shared/tools/validate_session.py studies/20260316_jude/data/processed/t17/dryad_cz8w9gjjk_2024-04-25.h5 --source trials
```

预期：

```text
written   t17.2024.04.25: 80 trials, 518.6 MiB -> ...dryad_cz8w9gjjk_2024-04-25.h5
    source trace: 80/80 trials re-read and identical
1 passed, 0 failed
```

## 备注

- 发布 test split 兼作 checkpoint 选择（`best_cer` = 训练中的最佳 *test* CER）——与归档 run 及论文逐 session 最优值协议对齐；请当作对照量，而非未被碰过的测试。
- 转换是确定性的，新 run 的 test trial 与归档 run 逐 trial 一致——这是已入库跨机检验（+0.24 / −0.02 pp）有意义的前提。
- 词级 WER 需要 `LanguageModels.zip` + WSL `py310lm` 解码器：[读者指南](../../docs/20261124_repository_migration/reader_workflow.md)。
