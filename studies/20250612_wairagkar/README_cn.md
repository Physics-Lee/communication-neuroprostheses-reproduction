# `studies/20250612_wairagkar` — Wairagkar 等，*Nature* 2025（T15 实时语音合成）：从零到 LPCNet 再到 Mel 相关系数 $r$

所有命令均在仓库根目录运行。[English](README.md) · 交互式伴随笔记本：[tutorial.ipynb](tutorial.ipynb) · 评测与对照规程：[评测协议](docs/20261124_evaluation_protocol/README.md)。

- **论文**：Wairagkar, M. et al. An instantaneous voice-synthesis neuroprosthesis. *Nature* **642**, 417–424 (2025-06-12). [doi:10.1038/s41586-025-09127-3](https://doi.org/10.1038/s41586-025-09127-3)
- **数据集与发布权重**：Dryad [`doi:10.5061/dryad.2280gb64f`](https://doi.org/10.5061/dryad.2280gb64f)
- **官方代码**：[`Neuroprosthetics-Lab/brain-to-voice-2025`](https://github.com/Neuroprosthetics-Lab/brain-to-voice-2025)

| 预算 | 墙钟耗时 |
|---|---|
| 第 0–1 步（下载 `t15_neural_data.zip`，26.16 GB；脚本直接流式读取 ZIP，无需解压） | 取决于下载速度 |
| 第 2 步（Tier-1 官方 `.h5` 编码器推理，特征级相关性评估） | ≈ 10–15 分钟（显存 1.5 GB / 支持 CPU） |
| 第 3 步（Tier-2 整句 LPCNet 声码器合成 + 40 频带 Mel Pearson $r$，每日 20 句） | ≈ 15–20 分钟（需 WSL 已编译 `lpcnet_demo`） |

*（与其余七篇脑转文字研究不同，Wairagkar 等直接通过 LPCNet 声码器从神经活动合成连续语音波形，**不涉及** KenLM 或文本语言模型。）*

## 第 0 步 —— 环境配置（一次性）

需要 `tensorflow` 2.14（加载官方 Keras `.h5` 权重）与 `librosa`（计算 40 频带 Mel 频谱）；第 3 步还需在 **WSL（Ubuntu）** 中编译 Xiph 官方 **`lpcnet_demo`** 声码器。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20250612_wairagkar
```

## 第 1 步 —— 下载并保存到指定路径

神经数据与逐日发布的官方 `.h5` 权重均直接从 `t15_neural_data.zip` 流式读取，第 2–4 步**无需手动解压**：

| 来自 [Dryad](https://doi.org/10.5061/dryad.2280gb64f) | 保存路径 | 大小 |
|---|---|---|
| `t15_neural_data.zip` | `studies/20250612_wairagkar/data/raw/dryad_2280gb64f/dryad_2280gb64f__t15_neural_data.zip` | 26.16 GB |

## 第 2 步 —— 运行作者发布的神经→语音 `.h5` 解码器（Tier 1）

*测试集来源说明：*每个留出评估日均由仅使用**更早日期**训练的官方 `.h5` 权重严格因果解码（例如 `t15_day195` 由 `brain2voice_t15_day193.h5` 解码，`t15_day179` 由 `brain2voice_t15_day174.h5` 解码），并按官方 notebook 通过 `data_utils.reorder_channels` 重排电极通道。

```powershell
$env:BCI_RUN_ID = "reader_tier1_official"
python studies/20250612_wairagkar/code/infer.py
```

预期（声码器合成前，在官方 `word_indices` 定义的非静音帧上计算 20 维 LPCNet 特征 Pearson $r$）：
- **`t15_day179`**（139 条评估试次）：`r = 0.458 ± 0.073`
- **`t15_day195`**（147 条评估试次）：`r = 0.488 ± 0.073`
- **两天均值**：`r = 0.473 ± 0.021`

## 第 3 步 —— 整句 LPCNet 声码器合成与 40 频带 Mel Pearson $r$（Tier 2）

为了严格对齐论文图 2b 的声学口径（*16 kHz 下去除词间静音后的 40 频带 Mel 频谱 Pearson 相关系数*），`evaluate.py`（底层调用 `tier2_mel_full_trial.py`）先用 WSL 中的 `lpcnet_demo -synthesis` 对完整试次（预测与目标特征）合成波形，再计算 40 频带对数功率 Mel 频谱（`n_fft=512, hop_length=160`）并在 Mel 帧层面剔除词间静音：

```powershell
$env:BCI_RUN_ID = "reader_tier2_mel"
python studies/20250612_wairagkar/code/evaluate.py
```

预期（每日 20 条评估试次，严格整句合成口径）：
- **`t15_day195`（论文展示日）**：Mel Pearson **$r = 0.686 \pm 0.037$**（频谱失真 $1 - r = 31.4\%$，对应综述图 2e 柱值）
- **`t15_day179`**：Mel Pearson **$r = 0.612 \pm 0.050$**
- **两天均值**：**$r = 0.649$**，对照论文图 2b 实时在线语音合成锚点 **$r = 0.83 \pm 0.04$**（$1 - r = 17.0\%$，原论文使用 3× RTX 3090 + RTX A6000 训练）。

## 第 4 步 ——（可选）统一会话格式（HDF5）+ 校验

将单日神经数组、词时间戳与目标语音特征导出为仓库统一的 10 ms HDF5 会话格式并逐 trial 校验一致性：

```powershell
python studies/20250612_wairagkar/code/export_sessions.py --session t15_day195
python shared/tools/validate_session.py studies/20250612_wairagkar/data/processed/t15/dryad_2280gb64f_day195.h5 --source trials
```

## 备注

- **为何图 2f 与表 2 没有该研究的复现 WER 柱**：原论文的词错率（中位数 `43.8%`）依赖人工听者听写合成语音，并非确定性文本语言模型解码；因此本仓库的自动化复现统一在图 2e 报告可复现的声学指标 Mel Pearson $r$（与 $1 - r$）。
- 帧对齐偏移诊断（`ALIGN = 63`）与 Mel 参数敏感性扫描（`code/mel_param_scan.py`）详见[评测协议](docs/20261124_evaluation_protocol/README.md)。
