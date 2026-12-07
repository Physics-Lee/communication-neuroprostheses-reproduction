# `studies/20260316_jude` — Jude 等，《自然·神经科学》2026a（双手触打字神经假体，T17 与 T18）

用我们对 TF 2.14 上游训练器的忠实 PyTorch 移植，在单张消费级 GPU 上从原始神经记录复现到**字符错误率（CER）**。词级阶段（WER，typing 5-gram 解码）是 WSL 里的后续独立步骤——本页所有内容都在普通 Windows（或 Linux）+ CUDA 上运行。

- **论文**：Jude, J. et al. Restoring rapid natural bimanual typing with a neuroprosthesis after paralysis. *Nat. Neurosci.* **29**, 2613–2622 (2026-03-16). [doi:10.1038/s41593-026-02218-y](https://doi.org/10.1038/s41593-026-02218-y)
- **数据**：Dryad [`doi:10.5061/dryad.cz8w9gjjk`](https://doi.org/10.5061/dryad.cz8w9gjjk) —— 16 个打字 session（T17 × 8、T18 × 8；`Data.zip` 约 19.5 GB；`LanguageModels.zip` 约 18.5 GB，**仅**词级解码需要）
- **上游代码**：[`justin-jude/typingBCI`](https://github.com/justin-jude/typingBCI)（MAT→TFRecord 转换与 5-gram 解码器；TF 训练器已移植为 PyTorch，见 [`code/pytorch_port/`](code/pytorch_port) 及其 [README](code/pytorch_port/README.md) 的逐部件保真表）
- **English version**: [`README.md`](README.md) — 本页的英文原版。

## 复现结果摘要（已归档）

| 臂 | 原始贪心 CER（无语言模型） | 语言模型后 WER |
|---|---|---|
| T18，8 sessions（多会话联合 + 热启动） | **7.69 ± 2.79%**，最好 **2.6%** | **6.66 ± 3.67%**，最好 **0.0%**；4 个 copy-typing session 均值 **5.17%**（论文：<7%） |
| T17，8 sessions（多会话联合 + 热启动） | **19.42 ± 5.80%**，最好 **8.2%**（论文 Source Data：18.6 ± 5.75%） | 6 个 Fig. 3b 在线日上 **11.41 ± 6.85%**，最好 **4.6%**（论文：12.5 ± 2.49%） |

跨机稳定性检验（2026-12-06/07，[已入库](results/20261206_dryad_cz8w9gjjk__npz__ctc_greedy__multisession_full/summary.json)）：全部 16 个 session 在另一块 GPU（RTX 4090 Laptop）上完整重训，均值与归档台式机结果相差 **+0.24 个百分点**（T17）/ **−0.02 个百分点**（T18），逐 session 偏差在 ±1.83 pp 内。

支撑这些数字的消费级 PC 适配：绕过上游解码器对未剪枝 5-gram FST 的预加载（**64+ GB → 22.5 GB 主机内存**）；单层 cuDNN GRU 堆栈精确保留 Keras 变分 dropout（11.5 GB 峰值显存）。

---

## 从零到 CER：分步教程

以下命令都在一台 16 GB 笔记本 GPU（RTX 4090 Laptop，2026-12-07）上验证过。请在**仓库根目录**运行。示例用 T17 的 4 月 25 日 session；所有 session 形状相同，只是各自的转换参数不同。

### 第 0 步 —— 你需要什么

| 预算 | 硬件 | 耗时 |
|---|---|---|
| 单个 session，读者预算（第 1–6 步，1,000 批次） | 任意 ≥ 8 GB 显存的 CUDA GPU，约 60 GB 空闲磁盘 | 计算量 **≈ 12 分钟** |
| 单个 session，完整官方预算（10,000 批次） | 16 GB GPU | 每 session 0.3–5 小时（归档实测） |
| 全部 16 个 session，多会话联合 + 热启动 | 16 GB GPU | 实测约 2 小时（T17）/ 5–10 小时（T18） |

### 第 1 步 —— 配置环境（一次性）

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20260316_jude
```

`setup_upstream.py` 克隆上游 `typingBCI` 代码（MAT→TFRecord 转换会 import 它）。读者路线在较新的裸 Python 上同样可跑（已在 Python 3.14 + PyTorch 2.14 验证）。

### 第 2 步 —— 下载数据

从 [Dryad 发布页](https://doi.org/10.5061/dryad.cz8w9gjjk)下载 `Data.zip`，保存为：

```text
studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip
```

算 CER **不需要** `LanguageModels.zip`——它只喂第 8 步的词级解码阶段。

### 第 3 步 —— 解压

```powershell
python -m zipfile -e "studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip" "studies/20260316_jude/data/extracted/dryad_cz8w9gjjk"
```

预期结果：`studies/20260316_jude/data/extracted/dryad_cz8w9gjjk/Data/t17/` 与 `.../Data/t18/`，各含 8 个 session 文件夹，里面是发布方的 `.mat` 打字 block。

### 第 4 步 —— 把一个 session 转成训练器输入（MAT → TFRecord → NPZ）

每个 session 的转换参数（保留哪些 block、剔除哪些 trial、留多少 test trial）都是**官方逐 session 参数**，记录在 [`data/splits/dryad_cz8w9gjjk__typing_conversion.csv`](data/splits/dryad_cz8w9gjjk__typing_conversion.csv)，并汇总在每个 session 的 `mat_to_tfrecord_params.json` 里。示例 session 用 block 1、3、4、5，留出 20 个 test trial：

```powershell
python studies/20260316_jude/code/prepare_data.py t17.2024.04.25 1,3,4,5 20
python studies/20260316_jude/code/pytorch_port/export_tfrecord_to_npz.py t17.2024.04.25
```

预期输出：

- `studies/20260316_jude/data/derived/dryad_cz8w9gjjk/tfrecord/typing_20ms/t17/t17.2024.04.25/` —— `train/`、`test/`、`blockMean.npy`、`blockStd.npy`、`mat_to_tfrecord_params.json`
- `studies/20260316_jude/data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz` —— PyTorch 训练器读取的唯一文件

要准备**全部 16 个 session**，循环转换清单（PowerShell）：

```powershell
Import-Csv "studies/20260316_jude/data/splits/dryad_cz8w9gjjk__typing_conversion.csv" | ForEach-Object {
    python studies/20260316_jude/code/prepare_data.py $_.session $_.blocks $_.test_trials $_.trial_removals
    python studies/20260316_jude/code/pytorch_port/export_tfrecord_to_npz.py $_.session
}
```

### 第 5 步 —— 在一个 session 上训练

读者预算（1,000 批次）：

```powershell
$run = "studies/20260316_jude/results/20261207_reader_train/runtime"
$inputFile = "studies/20260316_jude/data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz"
python studies/20260316_jude/code/pytorch_port/train.py --npz $inputFile --out $run --n-features 768 --batches 1000
```

预期输出（2026-12-07 实测）：

```text
device: cuda (NVIDIA GeForce RTX 4090 Laptop GPU)
trials: train=60 test=20
begin training: 1000 batches, batch_size=64
...
FINAL val CER 0.6735 | best 0.6735 | total 0.20 h
TRAIN_DONE
```

这个 session（t17.2024.04.25）上学习曲线的真实形状：1,000 批 → **0.67**；完整单 session 预算（归档，5,451 批 ≈ 5 小时，带早停）→ best **0.27**；同一 session 的多会话联合 + 热启动臂（第 7 步）→ best **0.2031**。1,000 批的模型能解码出时间结构但还解不出字符；打字精度需要训练长尾，而跨 session 数据比堆单 session 批次更有效。

两位参与者的 NPZ 导出都是 768 特征宽（已验证），所以 T17、T18 都用 `--n-features 768`；参与者专属超参数（T17 patch 16/9 vs T18 patch 15/6、噪声水平）编码在第 7 步的多会话训练器里。运行会写出 `best.pt`、`training_log` 和 `final_report.json`——最后一个就是你的指标：

```json
{"best_cer": 0.6735218508997429, "final_cer": 0.6735218508997429, "n_batches_trained": 1000, "hours": 0.198}
```

完整官方预算：`--batches 10000`（归档实测每 session 0.3–5 小时）。贪心 CER 每 50 批打印一次——好 session 上能看到它从 1.0 向个位数跌落。

### 第 6 步 —— 导出留出集上的预测

```powershell
python studies/20260316_jude/code/infer.py $run $inputFile
```

预期输出（实测）：`DUMP_DONE: 20 trials -> ...\test_logits.npz | step=999 cer=...` —— 20 个留出 test trial 的帧级 logits，即第 8 步词级解码器的输入。

### 第 7 步 ——（可选）多会话联合训练——归档所用的臂

摘要表里的逐 session 归档数字来自：该参与者全部 8 个 session 联合训练，再逐 session 热启动微调（10000 联合 + 1500 微调批次，官方超参数）：

```powershell
python studies/20260316_jude/code/pytorch_port/train_multisession.py --participant t17 --out-root <run-root>
python studies/20260316_jude/code/pytorch_port/train_multisession.py --participant t18 --out-root <run-root>
```

逐 session 结果落在 `<run-root>/<arm>/<session>/final_report.json`；可与已入库的[多会话汇总](results/20261124_import_multisession/t17/multisession_summary.json)对照（如 `t17.2024.04.25: best_cer 0.2031 @ joint+1075，train 60 / test 20`）。

### 第 8 步 ——（可选）审计层，以及 WER 在哪里

```powershell
python studies/20260316_jude/code/export_sessions.py --all
python shared/tools/validate_session.py studies/20260316_jude/data/processed/t17/dryad_cz8w9gjjk_t17.2024.04.25.h5 --source trials
python studies/20260316_jude/code/build_split_manifest.py
```

`validate_session.py --source trials` 从发布方 `.mat` 文件重读每个导出的 trial（2026-12-06 笔记本 run 实测 16/16 PASS）；`build_split_manifest.py` 重导出官方 train/test 切分（seed-9 洗牌、末尾 `num_test_trials` 个为 test），且除非导出的 trial 与归档评测清单完全一致否则报错退出。

- **"同一测试集"= 同 sessions *且* 同 trial、同顺序。** 官方转换参数是确定性的，因此新 run 的 test trial 与归档 run 逐 trial 一致——这正是 +0.24/−0.02 pp 跨机检验有意义的前提。
- 词级 WER 需要 `LanguageModels.zip` 和 WSL 里的 `py310lm` 解码器——需要时按[读者指南的 typing word decoding 一节](../../docs/20261124_repository_migration/reader_workflow.md)继续。
- **诚实的注意事项**：发布 test split 被复用于 checkpoint 选择（`best_cer` 是训练过程中的最佳 *test* CER），与归档协议保持一致以便和论文的逐 session 最优值可比。请把这些数字当作协议匹配的对照量，而不是未被碰过的独立测试结果。
