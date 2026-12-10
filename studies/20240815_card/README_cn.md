# `studies/20240815_card` — Card 等，《NEJM》2024（言语，T15）：从零到 PER

所有命令在**仓库根目录**运行。2026-12-07 已在 16 GB 笔记本 GPU（RTX 4090 Laptop，Python 3.14 + torch 2.14）上全程验证。[English version](README.md) · 交互伴侣：[tutorial.ipynb](tutorial.ipynb) · 背景与对比规则：[评测协议](docs/20261124_evaluation_protocol/README.md)。

| 预算 | 耗时 |
|---|---|
| 第 0–3 步（给作者发布的 RNN 打分，不训练） | ≈ 5 分钟 |
| 第 0–5 步（自己训 1,000 批） | ≈ 20 分钟 |
| 完整官方训练（120,000 批） | ≈ 17–21 小时（归档 RTX 5060 Ti 台式实测 21 h；笔记本 ≈17 h 为按今日实测批速率的外推——笔记本 11 月那次完整训练因磁盘争用加总更高） |

## 第 0 步 —— 环境（一次性）

硬件检查——这就是全部的"选机器"：**一块 ≥ 8 GB 显存的 NVIDIA CUDA GPU**（训练峰值 13 GB；纯推理 8 GB 够）。其余无要求，台式和笔记本都验证过。用 `nvidia-smi` 查看。低于此配置：只在 8 GB 卡上跑第 3 步（发布权重、不训练），或在 CPU 上跑零下载的[伴侣 notebook](tutorial.ipynb)。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20240815_card
```

（裸 Python 装 `torch`、`h5py`、`omegaconf`、`pandas`、`rapidfuzz` 也可跑——`train_btot25.py` 已 shim 掉 `torch.compile` 与缺失的 `torchaudio`。）

## 第 1 步 —— 下载 → 保存为

| 从 [Dryad](https://doi.org/10.5061/dryad.dncjsxm85) 下载 | 保存为 | 大小 |
|---|---|---|
| `t15_copyTask_neuralData.zip` | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip` | 约 11 GB |
| `t15_pretrained_rnn_baseline.zip` | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip` | 463 MB |

## 第 2 步 —— 解压

```powershell
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip" "studies/20240815_card/data/extracted/dryad_dncjsxm85"
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip" "studies/20240815_card/data/checkpoints/dryad_dncjsxm85"
```

预期：`data/extracted/dryad_dncjsxm85/hdf5_data_final/` 下有 **45 个 session 文件夹**（这就是训练器的原生输入——无需转换），以及 `data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline/checkpoint/best_checkpoint`。

## 第 3 步 —— 给作者发布的 RNN 打分（不训练）

*测试集在此出现*：打分的 1,426 个 trial 是作者发布的**验证 split**（41 sessions）——发布数据中唯一可打分的留出数据（`data_test.hdf5` 不带标签）。切分是作者预先切在每个 `data_val.hdf5` 里的，没有需要运行的选取步骤。

```powershell
python studies/20240815_card/code/infer.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
python studies/20240815_card/code/score_logits_per.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
```

预期（GPU 约 1 分钟）：

```text
saved ...t15_logits_fixed.hdf5 (1426 trials)
greedy PER (no language model): 0.10183
```

参照：该 checkpoint 随数据附带的 `training_log` 终值 0.10101、我们完整重训 0.1019——三个数字相差不到 0.1 个百分点。

## 第 4 步 —— 从零训练（读者预算）

```powershell
$run = "studies/20240815_card/results/20261207_reader_train/runtime"
python studies/20240815_card/code/train.py 1000 $run 1000
```

预期（10.3 分钟）：

```text
sessions: 45 (val days: 41) | optimizer batches: 1000 | micro-batch 32 x accum 2 | val every 1000 opt-steps
Best avg val PER achieved: 0.40397
Total training time: 10.30 minutes
```

完整官方预算：同一命令改 `120000 <run> 2000`（台式实测 21 小时）→ **0.102**（归档值）。

## 第 5 步 —— 给自己的 run 打分

```powershell
python studies/20240815_card/code/infer.py $run
python studies/20240815_card/code/score_logits_per.py $run
```

预期：合并贪心 PER 与训练器打印的 val PER 相对偏差约 0.5% 以内（单 trial 与批量 bf16 推理的舍入差异）。

## 第 6 步 ——（可选）统一会话格式（HDF5）+ 校验

仓库的跨研究贡献：八个研究共用一套 HDF5 模式（[`shared/session_format.py`](../../shared/session_format.py)），写在 `data/processed/<participant>/<release>_<date>.h5`。训练器刻意只读各自的原生输入——这一层是审计与跨研究工具的接口。导出一个 session 并验证它能从发布原始包逐 trial 回读一致：

```powershell
python studies/20240815_card/code/export_sessions.py --session t15.2023.08.13
python shared/tools/validate_session.py studies/20240815_card/data/processed/t15/dryad_dncjsxm85_2023-08-13.h5 --source trials
```

预期：

```text
written   t15.2023.08.13: 383 trials, 381.1 MiB -> ...dryad_dncjsxm85_2023-08-13.h5
    source trace: 383/383 trials re-read and identical
1 passed, 0 failed
```

## 备注

- PER 算在**发布验证 split**（41 sessions、1,426 trials）上——唯一可打分的留出数据；发布的 `data_test.hdf5` 不带标签。
- 作者在线记录一条命令：`python shared/tools/pkl_online_metrics.py` → 贪心 PER **9.82%** / WER **4.50%**（1,628 个在线 trial；trial 队列不同——比较前先看协议页）。
- 词级 WER 需要 WSL 5-gram 解码器：[读者指南](../../docs/20261124_repository_migration/reader_workflow.md)。
