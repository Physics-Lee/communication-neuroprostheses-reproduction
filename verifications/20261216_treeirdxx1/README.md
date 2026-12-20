# Speech decoding on an RTX 4090 D and a 4 GB laptop GPU

[English](#english) · [中文](#中文) · [Verification report](verification_report.yaml) · [AutoDL PR](https://github.com/Physics-Lee/communication-neuroprostheses-reproduction/pull/2)

## English

### Final results

The three runs covered **2,723 evaluation trials**. Each rate pools edit counts over all reference phonemes (PER) or words (WER) in that study. 

| Study | Run dates (UTC+8) | Training steps | Days | Trials | Greedy PER | 5-gram KenLM WER | OPT WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Willett 2023](20230831_willett/) | 2026-12-15 | 60,000 | 24 | 880 | 22.93% | 24.44% | **23.13%** |
| [Card 2024](20240815_card/) | 2026-12-13 – 2026-12-15 | 120,000 | 41 | 1,426 | 10.21% | 8.57% | **7.47%** |
| [Jude 2026b](20260428_jude/) | 2026-12-15 – 2026-12-16 | 25,000 | 12 | 417 | 38.20% | 46.44% | **44.67%** |

Each model was trained from scratch. The final column uses OPT-6.7B in FP16 with fixed weights (ACS 0.30, alpha 0.55). The report lists code revisions and daily metrics.

### Time on AutoDL

Approximate times from the December 2026 run logs, in hours and minutes (UTC+8). The last column spans the first logged download attempt through the final result, including pauses, restarts and GPU queues. 

| Study | Raw data download | Full training | Evaluation and decoding | Start → finish (Dec) | Elapsed |
| --- | ---: | ---: | ---: | --- | ---: |
| Willett 2023 | 0:23 | 3:02 | 0:03 | 15 16:44 → 15 23:36 | 6:52 |
| Card 2024 | 1:03 + 1:22 baseline | 27:48 | 0:08 | 13 23:11 → 15 10:48 | 35:37 |
| Jude 2026b | 1:46 | 1:44 | 0:02 | 15 17:08 → 16 01:26 | 8:18 |

- Card's neural data took 63 minutes to download. The separate pretrained baseline took another 82 minutes including retries. Training resumed at optimizer step 86,000. The estimate combines the two retained training segments and excludes downtime. Evaluation and decoding exclude the gap between those jobs.
- Willett and Jude each had a separate 1,000-step smoke run. Their downloads and preprocessing overlapped other work. Jude waited for Willett to release the GPU. The shared language model download took about **2 h 16 min** during Card training.

### Instance and software

| Component | Recorded configuration |
| --- | --- |
| Base environment | AutoDL, Ubuntu 22.04.5 LTS, Python 3.12.3, PyTorch 2.8.0+cu128. |
| Training environment | `bci-repro`, Python 3.11.18, PyTorch 2.11.0+cu128, CUDA runtime 12.8, Transformers 5.22.1 |
| GPU | NVIDIA GeForce RTX 4090 D (24 GB) |
| CPU | Intel Xeon Platinum 8352V at 2.10 GHz, 128 logical CPUs visible on the CPU-only collection host. Training vCPU allocation unverified. KenLM used 16 threads. |
| RAM | 60 GiB  |
| Disks | 30 GiB system volume and 150 GiB data volume after expansion. |

### Storage by study

Allocated disk space measured on 16 December 2026 with `du`, in GiB. The study total includes archives, extracted and derived data, checkpoints, logs and results. The standalone estimate adds one copy of the shared environment and language models.

| Study | Downloads retained | Extracted data | Study total | Standalone estimate |
| --- | ---: | ---: | ---: | ---: |
| Willett 2023 | 3.42 | 6.47 | 17.70 | 42.47 |
| Card 2024 | 10.74 | 12.03 | 25.77 | 50.54 |
| Jude 2026b | 17.68 | 36.38 | 60.26 | 85.02 |

Card includes the 10.29 GiB neural archive stored on the system disk and linked from the study folder. Across all three studies, count KenLM and OPT-6.7B (15.30 GiB) and the Conda environment (9.47 GiB) once. **The combined estimate is 128.50 GiB**

### Laptop verification · 2026-12-19

Both studies used [the 4 GB guide](../../16GB-RAM-4GB-VRAM-WINDOWS-LAPTOP.md) at `e9b8a5c`. Each GPU job ran separately. The tables exclude smoke tests and failed attempts.

#### [Fan 2023](20231201_fan/)

We adapted the released T5 model for 500 updates per session using pseudo-labels (seed 9). The last six trials in each of ten sessions stayed out of adaptation. We scored the same 60 utterances with the repository's text normalization. Pooled character and word error rates use 2,516 characters and 500 words. Lower is better.

| Run | Greedy CER | Greedy WER | KenLM WER | GPT-2 medium WER |
| --- | ---: | ---: | ---: | ---: |
| Repository archive, rescored (2026-12-09) | 12.20% | 48.40% | 6.40% | 6.40% |
| torch-cuda | 12.28% | 46.00% | 9.20% | **8.60%** |
| TensorFlow control | 10.65% | 43.40% | 7.60% | **8.00%** |

- **Backend.** Running both GPU GRUs in one process triggered `Invalid argument`. In the torch-cuda branch we set `tf.config.set_visible_devices([], "GPU")` before loading the seed model. The CPU TensorFlow reference passed the logits check against CUDA PyTorch. Adaptation stayed on CUDA. The separate TensorFlow run used the GPU. We checked its outputs and log because the original shell exit code was unavailable.
- **Search.** KenLM used G5.trie.bin and words.txt, α 0.8, β 0, beam 250, margin 20, top-k 8, strict boundaries, EOS, up to 100 unique sentences and 16 workers. Only 2/60 greedy strings matched the archive despite similar torch-cuda CER. All 5,704 archived LM scores agreed within 10⁻⁶. Widening the margin to 30 raised mean candidates from 79.15 to 96.98 (archive 95.07) with WER unchanged at 9.20%. The fewest errors attainable by choosing the best candidate per trial were 23 locally versus 14 in the archive. Ranking added 23 versus 18 errors. On the same logits, doubling beam width alone gave 8.80% WER and increasing top-k alone to 27 gave 9.00%. The archived margin is unknown.
- **Rescoring.** The README command used FP16, batch 8, final acoustic scale 1.25, α 0.50, length penalty 0 and augmentation of 20 hypotheses. The script defaulted to 0.4 for augmentation and the tokenizer omitted the start token. To score the first token we tested [the benchmark settings](../../docs/20261217_laptop/20261216_lightweight_base_llm_benchmark_plan.md) with augmentation scale 1.25 and prefix 50256. WER was 8.20% / 7.80% (torch / TF) in FP16 and 8.00% / 7.80% in BF16. Replaying archived candidates matched 60/60 archived selections ignoring case. These checks reused the test set.

[Daily results](20231201_fan/daily.csv) · [Search controls](20231201_fan/search.csv) · [Rescoring controls](20231201_fan/rescore.csv)

#### [Wairagkar 2025](20250612_wairagkar/)

We streamed the T15 ZIP and used the authors' day 174 and 193 checkpoints with channel reordering, a 63-frame offset and word intervals. Tier 1 scores 20 decoder features. Tier 2 synthesizes whole trials for the first 20 eligible trials per day and compares 40 Mel bands at 16 kHz (FFT 512, hop 160). Values are trial mean Pearson r ± population SD. Higher is better within a protocol.

| Protocol | Day 179 | Day 195 | Equal-day mean |
| --- | ---: | ---: | ---: |
| Tier 1, 139 + 147 trials | 0.4583 ± 0.0730 | 0.4881 ± 0.0733 | **0.4732** |
| Tier 2, README reference | 0.612 | 0.686 | 0.649 |
| Tier 2, direct 20-float writes | 0.617 ± 0.059 | 0.700 ± 0.037 | 0.658 |
| Tier 2, aligned 36-float frames | 0.539 ± 0.090 | 0.690 ± 0.043 | **0.6143** |

The script averages rounded daily values (0.65883 from unrounded trials). Local LPCNet `7dc9942` reads 36 floats and uses the first 20. Writing 20 per frame mixed adjacent frames in both streams and yielded 31,673 of 57,041 prediction frames. The authors' `reconstruct_lpcnet_features` (`cff4875`) restored the stride on the same 40 pairs. Zero padding reproduced the aligned PCM byte for byte on four checks. Use the direct run to compare scripts and the aligned run for full-duration acoustics. Neither measures online intelligibility.

[Paired trials](20250612_wairagkar/paired_trials.csv) · [PCM checks](20250612_wairagkar/pcm_checks.json)

#### Laptop resources

Windows / WSL2 Ubuntu 26.04.1, Ryzen 5 5600H (12 logical CPUs), RTX 3050 Ti Laptop (4,096 MiB), ~23 GiB visible RAM and 8 GiB swap. No 16 GB RAM cap. Conda `bci-repro`, Python 3.11.18, PyTorch 2.11.0+cu128, TensorFlow/Keras 2.14.0, Transformers 5.22.1, KenLM 0.3.0. For Wairagkar we pointed XLA to Triton's ptxas and libdevice for the process and ran `gc.collect()` before each trial to avoid memory exhaustion.

| Run | Approximate elapsed time (mm:ss) | Sampled device memory (MiB) |
| --- | --- | ---: |
| Fan torch-cuda | 13:25 adaptation + inference, 00:23 KenLM, 00:36 GPT-2 | 2,097–2,272 during adaptation |
| Fan TensorFlow | 15:32 adaptation + inference, 00:28 KenLM, 00:36 GPT-2 | 3,310–3,385 during adaptation |
| Wairagkar | 11:17 Tier 1, 03:23 Tier 2 direct | 3,301–3,453 |

Times come from run timestamps. Device-wide samples include other processes (GPT-2 sample 2,753 MiB). Process peaks for GPU and system memory were not tracked throughout. Logical sizes in GiB were 3.32 for the Fan ZIP, 13.61 extracted, 24.36 for the streamed Wairagkar ZIP and 1.64 / 1.42 for KenLM / GPT-2.

---

## 中文

### 最终复现结果

三篇研究共评估 **2,723 条试次**。每篇分别汇总全部试次的编辑错误数，再除以参考音素总数或参考单词总数，得到音素错误率（PER）和词错误率（WER）。

| 研究 | 复现日期（UTC+8） | 正式训练步数 | 评估天数 | 试次数 | 贪心解码 PER | 5-gram KenLM WER | OPT 重打分 WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Willett 2023](20230831_willett/) | 2026-12-15 | 60,000 | 24 | 880 | 22.93% | 24.44% | **23.13%** |
| [Card 2024](20240815_card/) | 2026-12-13 – 2026-12-15 | 120,000 | 41 | 1,426 | 10.21% | 8.57% | **7.47%** |
| [Jude 2026b](20260428_jude/) | 2026-12-15 – 2026-12-16 | 25,000 | 12 | 417 | 38.20% | 46.44% | **44.67%** |

三个神经解码模型均从头训练。最后一列使用 FP16 精度的 OPT-6.7B 和固定权重（ACS 0.30，alpha 0.55）。代码版本和按日统计见[复现报告](verification_report.yaml)。

### AutoDL 复现耗时

根据 2026 年 12 月的运行日志估算，时间均为北京时间，时长格式为“小时:分钟”。最后一列从首次有记录的下载到最终结果生成，包含暂停、重启和等待 GPU 的时间。

| 研究 | 原始数据下载 | 正式训练 | 评估与解码 | 开始 → 完成（12 月） | 全程耗时 |
| --- | ---: | ---: | ---: | --- | ---: |
| Willett 2023 | 0:23 | 3:02 | 0:03 | 15 日 16:44 → 15 日 23:36 | 6:52 |
| Card 2024 | 1:03 + 基线模型 1:22 | 27:48 | 0:08 | 13 日 23:11 → 15 日 10:48 | 35:37 |
| Jude 2026b | 1:46 | 1:44 | 0:02 | 15 日 17:08 → 16 日 01:26 | 8:18 |

- Card 神经数据下载约 63 分钟，预训练基线模型另用约 82 分钟，含重试。扩容重启后从第 86,000 个优化步续训。正式训练时长合计两段有效训练时间，扣除了停机时间。评估与解码时长也扣除了两项任务之间的等待。
- Willett 和 Jude 各自另跑了 1,000 步短训练。下载和预处理与其他任务有重叠，Jude 还需等待 Willett 释放 GPU。三篇共用的语言模型在 Card 训练期间下载，约用 **2 小时 16 分钟**。

### 实例和软件配置

| 项目 | 实测或记录的配置 |
| --- | --- |
| 基础镜像环境 | AutoDL，Ubuntu 22.04.5 LTS，Python 3.12.3，PyTorch 2.8.0+cu128 |
| 训练环境 | `bci-repro`，Python 3.11.18，PyTorch 2.11.0+cu128，CUDA 运行时 12.8，Transformers 5.22.1 |
| GPU |  NVIDIA GeForce RTX 4090 D（24 GB） |
| CPU | 16 vCPU Intel(R) Xeon(R) Platinum 8352V CPU @ 2.10GH |
| 内存 | 60 GiB |
| 硬盘 | 系统盘 30 GiB，扩容后数据盘 150 GiB。|

### 每篇研究的硬盘占用

2026 年 12 月 16 日通过 `du` 统计实际占用，单位为 GiB。研究专属合计包含下载文件、解压数据、中间数据、模型检查点、日志和结果。单独复现估算额外计入一份共享环境和语言模型。

| 研究 | 保留的下载文件 | 解压数据 | 研究专属合计 | 单独复现估算 |
| --- | ---: | ---: | ---: | ---: |
| Willett 2023 | 3.42 | 6.47 | 17.70 | 42.47 |
| Card 2024 | 10.74 | 12.03 | 25.77 | 50.54 |
| Jude 2026b | 17.68 | 36.38 | 60.26 | 85.02 |

Card 已计入通过符号链接引用、实际保存在系统盘上的 10.29 GiB 神经数据压缩包。三篇共用一份 KenLM 和 OPT-6.7B（15.30 GiB）及 Conda 环境（9.47 GiB），**三篇跨两块盘合计约 128.50 GiB**。

### 笔记本复现 · 2026-12-19

两篇均参照提交 `e9b8a5c` 的 [4 GB 显存指南](../../16GB-RAM-4GB-VRAM-WINDOWS-LAPTOP.md)，各项 GPU 任务依次运行。表中不计入冒烟测试和失败运行。

#### [Fan 2023](20231201_fan/)

从发布的 T5 模型出发，每个会话用伪标签适配 500 步，随机种子为 9。10 个会话各留出最后 6 条，全程不参与适配。三组按仓库的文本规范化规则重算同一批 60 句。字符错误率（CER）和词错误率（WER）分别按 2,516 个字符和 500 个词合并计算，越低越好。

| 运行 | 贪心 CER | 贪心 WER | KenLM WER | GPT-2 medium WER |
| --- | ---: | ---: | ---: | ---: |
| 仓库归档逐句复算（2026-12-09） | 12.20% | 48.40% | 6.40% | 6.40% |
| 本机 torch-cuda | 12.28% | 46.00% | 9.20% | **8.60%** |
| 本机 TensorFlow 对照 | 10.65% | 43.40% | 7.60% | **8.00%** |

- **后端处理。** 同进程先后运行两套 GPU GRU 时触发 `Invalid argument`。在 torch-cuda 分支加载初始模型前设置 `tf.config.set_visible_devices([], "GPU")`，让 TensorFlow 在 CPU 上生成参考输出。PyTorch 在 CUDA 上通过初始输出一致性检查并完成适配。独立的 TensorFlow 对照仍用 GPU，原终端退出码未能读取，按日志、清单和逐条产物核验。
- **候选句对照。** KenLM 使用 G5.trie.bin 和 words.txt，α 0.8、β 0、beam 250、margin 20、top-k 8、严格词边界、启用句末计分、最多保留 100 个不同句子、16 个工作进程。torch-cuda 与归档的贪心 CER 接近，但逐句完全相同的只有 2/60。归档 5,704 条候选的语言模型得分复算误差均小于 10⁻⁶。固定神经网络输出，将剪枝分差阈值放宽到 30，平均候选数从 79.15 增至 96.98（归档 95.07），WER 仍为 9.20%。逐句挑出错误最少的候选时，本机和归档分别错 23 和 14 词，实际排序又分别增加 23 和 18 词。保持同一批输出，单独将 beam 提到 500 或将 top-k 提到 27，WER 分别为 8.80% 和 9.00%。归档未记录剪枝阈值。
- **重打分对照。** README 命令采用 FP16、批量 8、最终声学权重 1.25、α 0.50、长度惩罚 0、扩增前 20 条候选。脚本扩增时默认用 0.4，分词器未自动添加句首标记。为让首个词元也参与计分，按[基准计划](../../docs/20261217_laptop/20261216_lightweight_base_llm_benchmark_plan.md)将扩增权重设为 1.25 并显式添加 50256。torch / TF 的 WER 分别为 FP16 8.20% / 7.80%，BF16 8.00% / 7.80%。重放仓库候选时，忽略大小写后 60/60 句与归档选句相同。以上对照复用同一留出集，未用来选择正式成绩。

[逐日结果](20231201_fan/daily.csv) · [候选搜索对照](20231201_fan/search.csv) · [重打分对照](20231201_fan/rescore.csv)

#### [Wairagkar 2025](20250612_wairagkar/)

流式读取 T15 压缩包，分别使用作者第 174 和 193 天的模型，重排通道，按 63 帧偏移对齐，在词区间内评分。Tier 1 比较 20 维预测特征。Tier 2 每天取前 20 条符合条件的试次，整句合成后比较 40 个 Mel 频带（16 kHz，FFT 512，帧移 160）。日内报告 Pearson 相关系数 r 的试次均值 ± 总体标准差，同一流程下越高越好。

| 流程 | 第 179 天 | 第 195 天 | 两日等权均值 |
| --- | ---: | ---: | ---: |
| Tier 1，139 + 147 条 | 0.4583 ± 0.0730 | 0.4881 ± 0.0733 | **0.4732** |
| Tier 2，README 参考值 | 0.612 | 0.686 | 0.649 |
| Tier 2，仓库每帧直写 20 个浮点数 | 0.617 ± 0.059 | 0.700 ± 0.037 | 0.658 |
| Tier 2，按 36 个浮点数对齐 | 0.539 ± 0.090 | 0.690 ± 0.043 | **0.6143** |

仓库脚本先将每日均值保留三位再汇总，按未舍入的 40 条复算为 0.65883。本机 LPCNet `7dc9942` 每次读 36 个浮点数并取前 20 个。每帧只写 20 个会使预测和目标都跨帧错读，预测共输出 31,673 帧，完整时长应有 57,041 帧。对同一批 40 对输入调用作者代码 `cff4875` 的 `reconstruct_lpcnet_features` 恢复帧宽。另抽查 4 份输入，在每帧末尾补 16 个零也得到逐字节相同的对齐音频。核对仓库脚本可用直写结果，评价完整时长下的声学重建宜用对齐结果。两者均未测量在线语音可懂度。

[逐条配对结果](20250612_wairagkar/paired_trials.csv) · [音频字节核验](20250612_wairagkar/pcm_checks.json)

#### 笔记本配置与资源占用

Windows / WSL2 Ubuntu 26.04.1，Ryzen 5 5600H（12 个逻辑 CPU），RTX 3050 Ti Laptop（4,096 MiB）。WSL 可见内存约 23 GiB，交换空间 8 GiB，未施加 16 GB 内存上限。Conda 环境 `bci-repro`，Python 3.11.18，PyTorch 2.11.0+cu128，TensorFlow/Keras 2.14.0，Transformers 5.22.1，KenLM 0.3.0。Wairagkar 运行时临时指定 Triton 的 ptxas 和 libdevice 供 XLA 使用，并在每条推理前执行 `gc.collect()`，避免内存耗尽。

| 运行 | 约耗时（分:秒） | 整卡显存采样（MiB） |
| --- | --- | ---: |
| Fan torch-cuda | 适配与推理 13:25，KenLM 00:23，GPT-2 00:36 | 适配时 2,097–2,272 |
| Fan TensorFlow | 适配与推理 15:32，KenLM 00:28，GPT-2 00:36 | 适配时 3,310–3,385 |
| Wairagkar | Tier 1 用时 11:17，Tier 2 直写用时 03:23 | 3,301–3,453 |

耗时按运行时间戳估算。整卡显存采样包含其他进程，GPT-2 采样值为 2,753 MiB。未全程跟踪各进程的显存和内存峰值。按文件逻辑大小计算，Fan 压缩包 3.32 GiB，解压数据 13.61 GiB，Wairagkar 流式读取的压缩包 24.36 GiB，KenLM 和 GPT-2 目录分别为 1.64 和 1.42 GiB。
