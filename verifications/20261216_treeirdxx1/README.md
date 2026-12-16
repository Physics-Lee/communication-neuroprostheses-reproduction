# Speech decoding on one RTX 4090 D

[English](#english) · [中文](#中文) · [Verification report](verification_report.yaml) · [Results PR](https://github.com/Physics-Lee/communication-neuroprostheses-reproduction/pull/2)

## English

### Final results

The three runs covered **2,723 evaluation trials**. Each rate pools edit counts over all reference phonemes (PER) or words (WER) in that study. 

| Study | Training steps | Days | Trials | Greedy PER | 5-gram KenLM WER | OPT WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Willett 2023](20230831_willett/) | 60,000 | 24 | 880 | 22.93% | 24.44% | **23.13%** |
| [Card 2024](20240815_card/) | 120,000 | 41 | 1,426 | 10.21% | 8.57% | **7.47%** |
| [Jude 2026b](20260428_jude/) | 25,000 | 12 | 417 | 38.20% | 46.44% | **44.67%** |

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
| GPU | 16 vCPU Intel(R) Xeon(R) Platinum 8352V CPU @ 2.10GH |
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
---

## 中文

### 最终复现结果

三篇研究共评估 **2,723 条试次**。每篇分别汇总全部试次的编辑错误数，再除以参考音素总数或参考单词总数，得到音素错误率（PER）和词错误率（WER）。

| 研究 | 正式训练步数 | 评估天数 | 试次数 | 贪心解码 PER | 5-gram KenLM WER | OPT 重打分 WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Willett 2023](20230831_willett/) | 60,000 | 24 | 880 | 22.93% | 24.44% | **23.13%** |
| [Card 2024](20240815_card/) | 120,000 | 41 | 1,426 | 10.21% | 8.57% | **7.47%** |
| [Jude 2026b](20260428_jude/) | 25,000 | 12 | 417 | 38.20% | 46.44% | **44.67%** |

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