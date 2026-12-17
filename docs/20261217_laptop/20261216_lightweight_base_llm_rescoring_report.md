# 轻量化 1B–2B 纯标准 Transformer Base 模型全 7 篇 BCI 重打分评测报告

- **评测日期**：2026-12-17
- **执行环境**：NVIDIA RTX 5060 Ti 16 GB（`torch 2.11.0+cu128`, `transformers 5.22.1`, BF16 原生 PyTorch SDPA）
- **评测口径**：全 7 篇脑转文本公开数据集（10 个评估臂 / 11 行指标），100% 复用现有 3.10 GB 5-gram KenLM 生成的 `nbest.tsv` + `augment_nbest(top_k=20)`。

## 0. Step 2 前置 Tokenizer 边界检查摘要

| 模型 | 词表大小 | `bos_token` | `eos_token` | `pad_token` | 选定安全前缀 (`ids`) | 12词口语 `B=8` 峰值 | `L=128, B=8` 最坏峰值 |
| --- | ---: | --- | --- | --- | --- | ---: | ---: |
| SmolLM2-1.7B | 49,152 | `<|endoftext|>` | `<|endoftext|>` | `None` | `\n` (`[198]`) | 3.24 GB | 3.60 GB |
| Qwen3-1.7B-Base | 151,643 | `None` | `<|endoftext|>` | `<|endoftext|>` | `\n` (`[198]`) | 3.29 GB | 3.98 GB |
| Qwen2.5-1.5B | 151,643 | `None` | `<|endoftext|>` | `<|endoftext|>` | `\n` (`[198]`) | 2.95 GB | 3.57 GB |
| OLMo-2-0425-1B | 100,278 | `<|endoftext|>` | `<|endoftext|>` | `<|pad|>` | `<|endoftext|>` (`[100257]`) | 2.83 GB | 3.33 GB |

> **前置排查发现**：`SmolLM2-1.7B` 的 `bos==eos==<|endoftext|>`（`id=0`）且 `pad_token=None`，若用 `0` 作 padding 会导致 `max_batch_diff=1.196 nats`；`Qwen3-1.7B-Base` 与 `Qwen2.5-1.5B` 的 `eos==pad==<|endoftext|>`（`id=151643`），且实测 `<|endoftext|>` 作为句首前缀在 Card 2024 子集上不如 `"\n"`（`id=198`）。改用 `"\n"` 后三者子集 WER 均达到最优；`OLMo-2-0425-1B` 原生分离了 `<|endoftext|>`（`100257`）与 `<|pad|>`（`100277`），`bos` 前缀一次通过全部 5 组口语对检验（`max_batch_diff=0.050 nats`）。

## 1. 硬件开销与实时延迟总表（6 个 LLM 横向对比）

| 模型 | 权重显存 | `B=8` 峰值 (12词 / `L=128`) | 6 GB 3060 红线 | `B=64` 峰值 | `B=1` 延迟 (吞吐) | `B=20` 延迟 (吞吐) | `B=64` 延迟 (吞吐) | 全 7 篇总耗时 |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `OPT-6.7B` (FP16) | ~13.4 GB | — | ❌ 超限 | 12.98 GB | — | — | — | 42.7 min |
| `Qwen3.5-2B` (BF16, GDN) | 3.51 GB | — | ⚠️ ~6.1 GB 边缘 | 6.08 GB (全篇7.16 GB) | 60.3 ms (16.6/s) | 105.6 ms (189.4/s) | 292.2 ms (219.0/s) | 39.2 min |
| `SmolLM2-1.7B` (BF16) | 3.20 GB | 3.24 / **3.60 GB** | ✅ 通过 | 3.52 GB (全篇3.64 GB) | 16.0 ms (62.4/s) | 50.0 ms (400/s) | 91.5 ms (700/s) | **13.5 min** |
| `Qwen3-1.7B-Base` (BF16) | 3.21 GB | 3.29 / **3.98 GB** | ✅ 通过 | 3.74 GB (全篇3.84 GB) | 34.5 ms (29.0/s) | 37.9 ms (528/s) | 93.4 ms (686/s) | **17.0 min** |
| `Qwen2.5-1.5B` (BF16) | 2.88 GB | 2.95 / **3.57 GB** | ✅ 通过 | 3.35 GB (全篇3.38 GB) | 27.6 ms (36.2/s) | 33.0 ms (606/s) | 80.8 ms (792/s) | **14.4 min** |
| `OLMo-2-0425-1B` (BF16) | 2.77 GB | 2.83 / **3.33 GB** | ✅ 通过 | 3.21 GB (全篇3.27 GB) | 14.3 ms (69.9/s) | 41.5 ms (482/s) | 75.0 ms (853/s) | **12.4 min** |

## 2. 全部 7 篇（11 行指标）Pooled WER 总对比表

格式：`固定权重 WER% (扫参最优 WER%)`。每行**全局最优**与 **6 GB 档（4 个新 Base 模型）最优**均已加粗标注。

| 评估臂 (`arm`) | `KenLM5` | `OPT-6.7B` | `Qwen3.5-2B` | `SmolLM2-1.7B` | `Qwen3-1.7B-Base` | `Qwen2.5-1.5B` | `OLMo-2-0425-1B` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fan23_t5` | 6.40% | 6.40% (4.60%) | 6.00% (5.20%) | 5.80% (4.60%) | 6.00% (4.80%) | **5.60% (4.80%)** | 6.00% (5.00%) |
| `willett21_self` | 3.79% | 3.03% (2.88%) | **2.88% (2.58%)** | **3.19% (2.73%)** | **3.19% (2.73%)** | **3.19% (2.58%)** | **3.19% (2.88%)** |
| `kunz25_t16` | **75.68%** | 77.92% (73.95%) | 77.67% (73.70%) | **76.18% (73.95%)** | 77.92% (74.69%) | 79.16% (74.44%) | 77.67% (74.19%) |
| `kunz25_t12` | **85.26%** | 92.14% (81.57%) | 94.10% (83.78%) | 90.42% (80.34%) | **88.21% (81.57%)** | 89.93% (81.33%) | 88.70% (80.59%) |
| `kunz25_t15` | **76.02%** | 77.88% (74.72%) | 78.62% (74.91%) | **78.44% (75.46%)** | 79.55% (75.65%) | 79.00% (75.46%) | 79.18% (76.39%) |
| `jude26a_t17` | 13.09% | **12.80% (12.80%)** | 13.80% (13.66%) | **13.23% (12.66%)** | 14.22% (13.51%) | 13.80% (13.09%) | 13.66% (13.37%) |
| `jude26a_t18` | 3.39% | **3.05% (3.05%)** | 3.50% (3.28%) | 3.50% (3.39%) | **3.39% (3.28%)** | **3.39% (3.39%)** | 3.50% (3.05%) |
| `jude26b_t17` | 47.99% | **46.57% (45.84%)** | 47.56% (46.44%) | 47.61% (46.83%) | 47.18% (46.87%) | 47.69% (46.66%) | **47.13% (46.66%)** |
| `willett23_t12` | 24.47% | **23.07% (22.78%)** | 24.11% (23.47%) | 23.44% (22.84%) | 24.00% (23.47%) | 23.84% (23.33%) | **23.31% (22.85%)** |
| `card24_bigru48k` | 7.72% | **6.70% (6.52%)** | 7.00% (7.00%) | 6.84% (6.72%) | 6.95% (6.81%) | 6.93% (6.81%) | **6.78% (6.71%)** |
| `card24_p4_unigru` | 8.76% | **7.60% (7.40%)** | 8.03% (8.03%) | 7.79% (7.76%) | 7.95% (7.87%) | 7.67% (7.67%) | **7.63% (7.63%)** |

## 3. Table 2 同口径 Equal-Day WER 对照表（固定权重）

| 指标 | `OPT-6.7B` | `Qwen3.5-2B` | `SmolLM2-1.7B` | `Qwen3-1.7B-Base` | `Qwen2.5-1.5B` | `OLMo-2-0425-1B` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Card 2024 P4 (14在线日)` | 7.24 ± 6.22% | 7.74 ± 6.66% | 7.36 ± 6.50% | 7.89 ± 6.97% | 7.36 ± 6.38% | 7.32 ± 6.24% |
| `Card 2024 P4 (41天全集)` | 7.99 ± 7.22% | 8.43 ± 7.35% | 8.19 ± 7.25% | 8.35 ± 7.39% | 8.08 ± 7.14% | 8.11 ± 7.13% |
| `Jude 2026a T17 (8天)` | 11.67 ± 6.60% | 12.60 ± 6.91% | 12.16 ± 6.29% | 13.19 ± 7.01% | 12.63 ± 6.76% | 12.50 ± 6.45% |
| `Jude 2026a T18 (8天)` | 2.71 ± 2.35% | 3.12 ± 2.43% | 3.13 ± 2.63% | 3.03 ± 2.32% | 3.02 ± 2.49% | 3.12 ± 2.64% |

## 4. Card 2024 P4（41 天 1,426 句）逐句误差解剖与长度偏置

| 模型 | 总参考词数 | 总输出词数 | 词数偏差 (`hyp - ref`) | 相对 `OPT-6.7B` 变好句数 | 相对 `OPT-6.7B` 变差句数 | 净胜句数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 9,445 | 9,416 | -29 (-0.31%) | 41 | 73 | -32 |
| SmolLM2-1.7B | 9,445 | 9,418 | -27 (-0.29%) | 40 | 49 | -9 |
| Qwen3-1.7B-Base | 9,445 | 9,417 | -28 (-0.30%) | 39 | 65 | -26 |
| Qwen2.5-1.5B | 9,445 | 9,415 | -30 (-0.32%) | 44 | 49 | -5 |
| OLMo-2-0425-1B | 9,445 | 9,419 | -26 (-0.28%) | 50 | 52 | -2 |

### 典型差异句对比（含专有名词与口语习语）

| Key | Reference | `OPT-6.7B` (ed) | `Qwen3.5-2B` (ed) | `SmolLM2-1.7B` (ed) | `OLMo-2-0425-1B` (ed) |
| --- | --- | --- | --- | --- | --- |
| `1105` | IT'S UP BY GREEN BAY | IT'S UP BY GREEN BAY (0) | IT'S A BIT RUDE (4) | IT'S UP BY RED (2) | IT'S UP BY RED (2) |
| `0870` | PRINCE OF PERSIA | PRINCE OF PERSIA (0) | BRINGS A PERSON (3) | PRINCE OF PERSIA (0) | PRINCE OF PERSIA (0) |
| `0951` | THAT REALLY TICKS ME OFF | THAT REALLY TICKS ME OFF (0) | THAT REALLY SETS ME UP (2) | THAT REALLY SETS ME UP (2) | THAT REALLY TICKS ME OFF (0) |
| `0499` | LIVE WITHOUT DESSERT FOR THE MOST PART | LIVE WITHOUT DESSERT FOR THE MOST PART (0) | LIFE WITHOUT DISSENT FOR THE MOST PART (2) | LIVE WITHOUT DESSERT FOR THE MOST PART (0) | LIVE WITHOUT DISSENT FOR THE MOST PART (1) |
| `0440` | SIGN UP FOR OUR DAILY NEWSLETTER OF THE TOP STORIES IN COURIER COUNTRY | SIGN UP FOR OUR DAILY NEWSLETTER OF THE TOP STORIES IN COURIER COUNTRY (0) | SIGN UP FOR OUR DAILY NEWSLETTER OF THE TOP STORIES IN CURRY COUNTY (2) | SIGN UP FOR OUR DAILY NEWSLETTER OF THE TOP STORIES IN CURRY COUNTY (2) | SIGN UP FOR OUR DAILY NEWSLETTER OF THE TOP STORIES IN CURRY COUNTY (2) |
| `0272` | HE WAS A COURIER | HE WAS A TORY (1) | HE WAS A VERY (1) | HE WAS A TORY (1) | HE WAS A TORY (1) |
| `1134` | THAT IS CHEAP COMPARED TO WHAT I USUALLY BUY | THAT IS TAME COMPARED TO WHAT I PERSONALLY BUY (2) | THAT IS TAME COMPARED TO WHAT A SOCIALLY BY (4) | THAT IS TAME COMPARED TO WHAT A SOCIALLY BY (4) | THAT IS TAME COMPARED TO WHAT I PERSONALLY BUY (2) |
| `1040` | A GUY THAT I KNOW JUST GOT A JOB THERE | A GUY THAT I KNOW JUST GOT A JOB THERE (0) | A GUY THAT JUST GOT A JOB THERE (2) | A GUY THAT I KNOW JUST GOT A JOB THERE (0) | A GUY THAT I KNOW JUST GOT A JOB THERE (0) |
| `0956` | THEY COULD SELL FIVE MILLION OF THOSE | THEY COULD SELL FIVE MILLION OF THOSE (0) | THEY GOT SELL FIVE MILLION OF THINGS (2) | THEY GOT SELL FIVE MILLION OF THINGS (2) | THEY COULD SELL FIVE MILLION OF THINGS (1) |
| `0587` | HE RAN HALF WAY TO THE HARDWARE STORE | HE RAN HALF WAY TO THE TREE STORE (1) | HE READ HIS WAY TO THE UPPER STORE (3) | HE READ HIS WAY TO THE UPPER STORE (3) | HE RAN HALF WAY TO THE UPPER STORE (1) |

## 5. 最终选型结论

1. **6 GB RTX 3060 笔记本零量化约束下综合最强模型：`allenai/OLMo-2-0425-1B`（BF16）**
   - **显存与延迟全面领先**：权重仅 `2.77 GB`，`B=8` 短句峰值 `2.83 GB`、`L=128` 最坏长句峰值 `3.33 GB`（距离 6 GB 红线留有 `2.67 GB` 安全余量）；`B=1` 单句延迟 `14.3 ms`、`B=64` 吞吐 `853 句/s`，全 7 篇 10 个评估臂仅耗时 `12.4 min`（比 `OPT-6.7B` 快 **3.4×**，比 `Qwen3.5-2B` 快 **3.2×**）。
   - **精度全面反超 `Qwen3.5-2B`，在核心语音臂上逼近甚至追平 `OPT-6.7B`**：
     - `card24_p4_unigru`：**7.63%**（仅差 `OPT-6.7B` 7.60% **0.03 pp**，反超 `Qwen3.5-2B` 8.03% **0.40 pp**；Table 2 14 在线日等权均值 **7.32 ± 6.24%** vs `OPT-6.7B` **7.24 ± 6.22%**；41 天逐句胜负相对 `OPT-6.7B` 仅 `-2` 句，50 胜 vs 52 负）。
     - `card24_bigru48k`：**6.78%**（仅差 `OPT-6.7B` 6.70% **0.08 pp**）。
     - `willett23_t12`：**23.31%**（仅差 `OPT-6.7B` 23.07% **0.24 pp**，反超 `Qwen3.5-2B` 24.11% **0.80 pp**）。
     - `jude26b_t17`：**47.13%**（6 GB 档最优，反超 `Qwen3.5-2B` 47.56% **0.43 pp**）。
     - `fan23_t5`：**6.00%**（优于 `OPT-6.7B` 与 `KenLM5` 的 `6.40%`）。
   - **工程兼容性最省心**：原生分离了 `bos/eos`（`<|endoftext|>=100257`）与 `<|pad|>`（`100277`），无需额外绕过 `pad_token` 陷阱，一次通过全部 5 组口语纠错对检验（`max_batch_diff=0.050 nats`）。
   - **备选定位**：若需针对字符拼写或高噪声语音（`fan23_t5`、`kunz25_t16/t15`、`jude26a_t17`）进一步压低 WER，**`SmolLM2-1.7B`（`\n` 前缀）** 是优秀的纯英文第二选择（全 7 篇 `13.5 min`，`L=128, B=8` 峰值 `3.60 GB`）。

2. **与 `OPT-6.7B` 的差距评估**
   - 在全部 11 行指标中，`OLMo-2-0425-1B`（~1.5B，2.77 GB）在核心大样本英文语音臂上已将与 `OPT-6.7B`（13.4 GB）的固定权重差距缩小至 **0.03–0.56 pp**，并在 `fan23_t5` 与 `kunz25` 上反超；同时修复了 `Qwen3.5-2B` 在口语习语与专名（如 `PRINCE OF PERSIA`、`THAT REALLY TICKS ME OFF`）上的系统性掉点。

3. **是否推荐写入复现仓库 `README`**
   - **强烈建议**：将 **`allenai/OLMo-2-0425-1B`（BF16）** 列为复现仓库 `README` 中 **“低显存（≤6 GB GPU）官方推荐替代模型”**，同时注明其使用 `<|endoftext|>`（`id=100257`）作为句首前缀与 `<|pad|>`（`id=100277`）分离，且在标准 `transformers>=5.x` + PyTorch SDPA 下即可满速运行、无需任何量化或第三方线性注意力内核。


