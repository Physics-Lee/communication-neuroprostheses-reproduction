# `studies/20240815_card` — Card 等，《新英格兰医学杂志》2024（ALS 言语神经假体，T15）

在单张消费级 GPU 上，从原始神经记录一路复现到**音素错误率（PER）**。词级阶段（WER，5-gram WFST + LLM 重打分）是后续的独立步骤，见[读者指南](../../docs/20261124_repository_migration/reader_workflow.md)——本页所有内容都在普通 Windows（或 Linux）+ CUDA 上运行。

- **论文**：Card, N. S. et al. An accurate and rapidly calibrating speech neuroprosthesis. *N. Engl. J. Med.* **391**, 609–618 (2024-08-15). [doi:10.1056/NEJMoa2314132](https://doi.org/10.1056/NEJMoa2314132)
- **数据**：Dryad [`doi:10.5061/dryad.dncjsxm85`](https://doi.org/10.5061/dryad.dncjsxm85) —— 受试者 T15 的 45 个 copy-task session（神经数据约 11 GB；另含 463 MB 的作者发布 RNN）
- **上游代码**：[`Neuroprosthetics-Lab/nejm-brain-to-text`](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
- **English version**: [`README.md`](README.md) — 本页的英文原版。

## 复现结果摘要（已归档）

| 阶段 | 我们的结果 | 参照 |
|---|---|---|
| 贪心 PER，无语言模型（完整官方 120k 批次从零重训，45 sessions） | **10.19%** | 作者发布的 checkpoint 当年按 val PER **10.10%** 选出（随数据发布的 `training_log`）；从作者 pickle 重算的在线 greedy-PER：**9.82%** |
| 全流水线 WER（125k 5-gram WFST + OPT-6.7B） | 单种子 GRU **7.02%** / BiGRU 合并 **6.25%** | 论文在线汇总 **4.9%**；发布 1,628-trial 队列上的同 trial 在线对照：合并 **4.50%**、等日均值 **4.87%**（[已入库回放 run](results/20261126_dryad_dncjsxm85__npy__wfst_5gram__online_logit_replay/summary.json)） |

支撑这些数字的消费级 PC 适配：300 GB 未剪枝 5-gram WFST 通过 mmap + `.idx` 解码器压缩到 19.6 GB 常驻内存（[`wenet_lattice.cc`](../../shared/tools/wenet_lattice.cc)）；发布数据中 val trial 被路由进前一天的输入层的 day-index bug 由 `dump_logits_fixed.py` 修正。

---

## 从零到 PER：分步教程

以下每条命令都在干净检出（2026-11-25 验收跑）和一台 16 GB 笔记本 GPU（RTX 4090 Laptop，2026-12-07）上端到端验证过。请在**仓库根目录**运行。引用的预期输出均来自这些实测。

### 第 0 步 —— 你需要什么

| 预算 | 硬件 | 耗时 |
|---|---|---|
| 用发布 RNN 出快速结果（第 1–4 步） | 任意 ≥ 8 GB 显存的 CUDA GPU，约 30 GB 空闲磁盘 | 计算量 **≈ 5 分钟** |
| 读者预算训练（第 1–6 步，1,000 optimizer 批次） | 16 GB GPU | 计算量 **≈ 10 分钟** |
| 完整官方训练（120,000 optimizer 批次） | 16 GB GPU | **≈ 17–21 小时**（实测：RTX 5060 Ti 台式 21 h；RTX 4090 Laptop 17 h） |

### 第 1 步 —— 配置环境（一次性）

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20240815_card
```

`setup_upstream.py` 克隆上游 `nejm-brain-to-text` 代码（训练器会 import 它）并把发布的 `t15_copyTaskData_description.csv` 复制到位。完整环境配方（含 notebook kernel 注册与 pip 备选路线）见[读者指南](../../docs/20261124_repository_migration/reader_workflow.md)。

> **机器上已经装过？** 读者路线在较新的裸 Python 上也可跑（已在 Python 3.14 + PyTorch 2.14，含 `h5py`、`omegaconf`、`pandas`、`rapidfuzz` 上验证）：`train_btot25.py` 会 shim 掉 `torch.compile`，并在缺少 `torchaudio` 时（其维护在 torch 2.14 之前就已终止）自动回退到 `rapidfuzz` 实现训练器所需的 Levenshtein。

### 第 2 步 —— 下载数据

从 [Dryad 发布页](https://doi.org/10.5061/dryad.dncjsxm85)下载：

| 文件 | 保存为 | 大小 |
|---|---|---|
| `t15_copyTask_neuralData.zip` | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip` | 约 11 GB |
| `t15_pretrained_rnn_baseline.zip`（作者发布的 RNN，推荐） | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip` | 463 MB |

压缩包的精确命名有讲究：脚本按 `data/raw/<release>/<release>__<发布文件名>` 解析路径。

### 第 3 步 —— 解压

```powershell
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip" "studies/20240815_card/data/extracted/dryad_dncjsxm85"
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip" "studies/20240815_card/data/checkpoints/dryad_dncjsxm85"
```

预期结果：

- `studies/20240815_card/data/extracted/dryad_dncjsxm85/hdf5_data_final/` 下有 **45 个 session 文件夹**（`t15.2023.08.11` … `t15.2025.04.13`），每个含 `data_train.hdf5`、`data_val.hdf5`、`data_test.hdf5`。**这个发布 HDF5 树本身就是训练器的原生输入——Card 不需要任何转换步骤。**
- `studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline/checkpoint/best_checkpoint`（约 507 MB），旁附 `args.yaml` 和作者的 `training_log`。

### 第 4 步 —— 快速结果：给作者发布的 RNN 打分（不用训练）

这一步把 1,426 个发布的验证 trial 前向过作者的 checkpoint 并打分——大约一分钟 GPU 时间，得到你第一个端到端的**脑信号 → PER** 数字：

```powershell
python studies/20240815_card/code/infer.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
python studies/20240815_card/code/score_logits_per.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
```

预期输出（2026-12-07 实测，RTX 4090 Laptop；推理 ≈ 52 秒，评分 < 10 秒）：

```text
saved ...t15_pretrained_rnn_baseline/t15_logits_fixed.hdf5 (1426 trials)
greedy PER (no language model): 0.10183
  pooled over 41 sessions, 4215 edits / 41392 reference tokens
```

交叉验证——三个独立数字相差不到 0.1 个百分点：checkpoint 随数据附带的 `training_log` 最后一行是 `Best avg val PER achieved: 0.10101`（作者在同一 val split 上的选型指标），你刚跑的前向打分 **10.18%**，我们完整的 120k 批从零重训达 **10.19%**。你算出的贪心 PER 是流水线的声学阶段——任何语言模型之前的部分。

### 第 5 步 —— 从零训练你自己的模型

读者预算（1,000 optimizer 批次，16 GB GPU 约 10 分钟）：

```powershell
$run = "studies/20240815_card/results/20261207_reader_train/runtime"
python studies/20240815_card/code/train.py 1000 $run 1000
```

预期输出（2026-12-07 实测）：

```text
sessions: 45 (val days: 41) | optimizer batches: 1000 | micro-batch 32 x accum 2 | val every 1000 opt-steps
...
Best avg val PER achieved: 0.40397      ← 读者预算（1,000 批 ≈ 官方全程的 0.8%）
Total training time: 10.30 minutes
```

这就是学习曲线的真实形状：10 批 → PER 1.19；1,000 批 → **0.404**；完整 120,000 批 → **0.102**（归档值）。读者预算买到的是"大部分帧能解码出像样的音素"的模型；PER 最后 30 个百分点来自训练的长尾。

完整官方预算——归档 10.19% 背后的精确配方（直接替换数字即可；约 17–21 小时）：

```powershell
python studies/20240815_card/code/train.py 120000 "studies/20240815_card/results/<日期>_full_train/runtime" 2000
```

训练器行为说明：完全按发布原样保留官方 45-session 列表与 `dataset_probability_val` 切分（45 天中 41 天有 val split）；用 micro-batch 32 × 梯度累积 2 复现官方 64-trial 批次；每 `val_every` 个 optimizer 步验证一次贪心 PER——**最终打印的就是你的指标**。

### 第 6 步 —— 从导出的 logits 给你的 run 打分

```powershell
python studies/20240815_card/code/infer.py $run
python studies/20240815_card/code/score_logits_per.py $run
```

`infer.py` 以**修正后的 day-index 路由**重新前向验证 trial（`dump_logits_fixed.py`——发布数据自带的导出脚本曾把每个 val trial 路由进前一天的输入层，详见 [`code/README.md`](code/README.md)）；`score_logits_per.py` 施加官方贪心折叠（argmax → 合并连续重复 → 去掉 CTC blank）。评分器与训练日志打印的 val PER 相对偏差远小于 0.5%（单 trial 与批量 bf16 推理的舍入差异）。

### 第 7 步 ——（可选）审计层：session 导出与切分清单

```powershell
python studies/20240815_card/code/export_sessions.py --session t15.2023.08.13
python shared/tools/validate_session.py studies/20240815_card/data/processed/t15/dryad_dncjsxm85_t15.2023.08.13.h5 --source trials
python studies/20240815_card/code/build_split_manifest.py
```

`validate_session.py --source trials` 会从发布文件重新读取每个导出的 trial 并逐一比对——只有发布压缩包完好才能通过。`data/splits/` 下的切分 CSV 记录了每个归档分数用的是哪些 trial（见[切分 README](data/splits/README.md)）。

### 第 8 步 —— 这个 PER 意味着什么，WER 在哪里

- 上面的贪心 PER 算在 **41 个 session 的发布验证 split**（1,426 个 trial）上——发布数据中唯一带标签的留出数据。发布的 `data_test.hdf5` 不带提示句标签，谁都 无法给它打分；哪些能与论文在线数字比较、哪些不能，见[评测协议](docs/20261124_evaluation_protocol/README.md)。
- **作者自己的在线记录**一条命令即可打分——`python shared/tools/pkl_online_metrics.py` 从发布的 `t15_copyTask.pkl` 打印在线系统的贪心 PER **9.82%** 与语言模型后 WER **4.50%**（1,628-trial 的 125k 队列）。这就是你的离线 PER 旁边的在线对照量（trial 队列不同——见协议页）。
- **"同一测试集"= 同 sessions *且* 同 trial、同顺序。** 任何新算出的分数，先逐行对上 `data/splits/dryad_dncjsxm85__archived_evaluation.csv` 再拿去比较。
- 词级阶段（WER）消费你在第 6 步导出的 logits，经 WSL 里的 mmap 5-gram WFST 解码器完成——需要时按[读者指南的 speech word error rate 一节](../../docs/20261124_repository_migration/reader_workflow.md)继续。
