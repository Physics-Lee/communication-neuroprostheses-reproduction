# 轻量化 1B–2B 纯标准 Transformer Base 模型全 7 篇 BCI 重打分评测执行计划

- **建档日期**：2026-12-16
- **目标**：在全部 **7 篇脑转文本公开数据集（10 个评估臂 / 11 行指标）** 上，以完全同口径（复用现有 3.10 GB 5-gram KenLM 生成的 `nbest.tsv` + `augment_nbest(top_k=20)`）系统评测 4 个 **纯标准 Transformer 架构、免申请（Apache 2.0）、6 GB RTX 3060 笔记本可零量化 BF16 直接运行** 的 Base 语言模型，并与已有基线（`KenLM 5-gram 单模型`、`OPT-6.7B FP16`、`Qwen3.5-2B BF16`）进行精度、显存与实时延迟三维度对照。
- **执行环境**：
  - Python 环境：`C:\Users\12432\.conda\envs\bci-repro\python.exe`（已装 `torch 2.11.0+cu128`、`transformers 5.22.1`、`editdistance`、`numpy`、`huggingface_hub`）
  - 显卡：NVIDIA RTX 5060 Ti 16 GB（本机测试；同时必须实测 `batch=8` 峰值显存，以验证 **6 GB RTX 3060 笔记本零量化可用性**）
  - 代码仓：`D:\repositories\communication-neuroprostheses-reproduction`（仅读取 `shared/tools/opt_rescore.py` 的 `read_nbest` / `augment_nbest`，**不要改动仓库已提交文件**）
  - 数据与已有结果目录：`D:\repositories\20261106_communication_neuroprostheses_reproduction\studies`
  - 本地模型存放目录：`D:\repositories\20260710_Design_of_Large_Corpus\LLM`

---

## 1. 待测 4 个模型清单

全部 4 个模型均为 **纯标准 Decoder-only Transformer Base 模型**（无 GatedDeltaNet/Mamba 混合层，Windows/Linux 原生 PyTorch SDPA 满速，无需 `flash-linear-attention` / `causal_conv1d`），且全部为 **Apache 2.0、Hugging Face 免申请（ungated）**：

| 短标识 (`tag`) | Hugging Face Repo ID | 本地目标目录 (`...\LLM\<dir>`) | 参数量 | 词表大小 | 预期 BF16 权重显存 | 预期用途定位 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `smollm2_1p7b` | `HuggingFaceTB/SmolLM2-1.7B` | `SmolLM2-1.7B` | 1.7B | 49,152 | ~3.4 GB | **纯英文优先**（11T tokens，49k 小词表，与 OPT 50k 最接近） |
| `qwen3_1p7b_base` | `Qwen/Qwen3-1.7B-Base` | `Qwen3-1.7B-Base` | 1.7B | 151,936 | ~3.5–4.0 GB | **中英双语优先**（36T tokens，纯标准 Transformer 稠密 Base） |
| `qwen25_1p5b` | `Qwen/Qwen2.5-1.5B` | `Qwen2.5-1.5B` | 1.54B | 151,936 | ~3.1 GB | 成熟 1.5B 双语 Base 对照 |
| `olmo2_1b` | `allenai/OLMo-2-0425-1B` | `OLMo-2-0425-1B` | ~1.5B | 50,304 | ~3.0 GB | AllenAI 全开源英文 Base（50k 小词表） |

> **关键约束**：必须下载 **Base 原版**，切勿错下 `-Instruct` / `-Chat` 版（此前实测 `Qwen3.5-2B` Instruct 相对 `OPT-6.7B` 在英文口语专名上掉点 0.3–1.0 pp，主因之一就是多语言 Instruct 后训练锐化 + 248k 大词表）。

---

## 2. 已有基线数据（用于最终总表直接对照，勿覆盖）

所有 10 个评估臂的 `nbest.tsv` 与 `trials.csv` **均已就绪**，无需重新跑脑信号神经解码或 KenLM 5-gram：

| 评估臂 (`arm`) | 结果目录（相对 `D:\repositories\20261106_communication_neuroprostheses_reproduction\studies\`） | 固定权重 `(acs, alpha)` | `augment_nbest` `acs` | 扫参网格 `(grid_acs, grid_alpha)` | KenLM5 Pooled | OPT-6.7B Fix (`Swp`) | Qwen3.5-2B Fix (`Swp`) |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| `fan23_t5` | `20231201_fan/results/20261209_dryad_hqbzkh1p6__npz__kenlm_5gram__char_unified` | `(1.25, 0.50)` | `1.25` (`1/0.8`) | `[0.75,0.875,1.0,1.25,1.5]` × `[0.3,0.4,0.5,0.6,0.7]` | 6.40% | 6.40% (`4.60%`) | 6.00% (`5.20%`) |
| `willett21_self` | `20210512_willett/results/20261211_dryad_wh70rxwmv__pytorch_kaldimat__kenlm_5gram__char_unified_trials` | `(0.7692, 0.50)` | `0.7692` (`1/1.3`) | `[0.5385,0.65,0.7692,1.0]` × `[0.3,0.4,0.5,0.6,0.7]` | 3.79% | 3.03% (`2.88%`) | 2.88% (`2.58%`) |
| `kunz25_t16` | `20250821_kunz/results/20261210_dryad_gf1vhhn1j__hdf5__kenlm_5gram__speech_unified_t16` | `(0.30, 0.55)` | `0.4` | `[0.25,0.30,0.36,0.40]` × `[0.3,0.4,0.5,0.55,0.7]` × `wb∈{0,0.5}` | 75.68% | 77.92% (`73.95%`) | 77.67% (`73.70%`) |
| `kunz25_t12` | `20250821_kunz/results/20261210_dryad_gf1vhhn1j__hdf5__kenlm_5gram__speech_unified_t12` | `(0.30, 0.55)` | `0.4` | 同上 | 85.26% | 92.14% (`81.57%`) | 94.10% (`83.78%`) |
| `kunz25_t15` | `20250821_kunz/results/20261210_dryad_gf1vhhn1j__hdf5__kenlm_5gram__speech_unified_t15` | `(0.30, 0.55)` | `0.4` | 同上 | 76.02% | 77.88% (`74.72%`) | 78.62% (`74.91%`) |
| `jude26a_typing` | `20260316_jude/results/20261209_dryad_cz8w9gjjk__npz__kenlm_5gram__char_unified` | `(1.00, 0.50)` | `1.0` | `[0.75,1.0,1.25]` × `[0.3,0.4,0.5,0.6,0.7]` | T17 `13.09%` / T18 `3.39%` | T17 `12.80%` / T18 `3.05%` | T17 `13.80%` (`13.66%`) / T18 `3.50%` (`3.28%`) |
| `jude26b_t17` | `20260428_jude/results/20261210_dryad_vq83bk481__hdf5__kenlm_5gram__speech_unified` | `(0.30, 0.55)` | `0.4` | `[0.25,0.30,0.36,0.40]` × `[0.3,0.4,0.5,0.55,0.7]` | 47.99% | 46.57% (`45.84%`) | 47.56% (`46.44%`) |
| `willett23_t12` | `20230831_willett/results/20261210_dryad_x69p8czpq__hdf5__kenlm_5gram__speech_unified` | `(0.30, 0.55)` | `0.4` | `[0.28,0.30,0.325,0.36]` × `[0.4,0.5,0.55,0.65,0.7]` | 24.47% | 23.07% (`22.78%`) | 24.11% (`23.47%`) |
| `card24_bigru48k` | `20240815_card/results/20261210_dryad_dncjsxm85__hdf5__kenlm_5gram__speech_unified_bigru` | `(0.30, 0.55)` | `0.4` | `[0.26,0.28,0.30,0.325]` × `[0.4,0.5,0.55,0.65,0.7]` | 7.72% | 6.70% (`6.52%`) | 7.00% (`7.00%`) |
| `card24_p4_unigru` | `20240815_card/results/20261210_dryad_dncjsxm85__hdf5__kenlm_5gram__speech_unified` | `(0.30, 0.55)` | `0.4` | `[0.26,0.28,0.30,0.325]` × `[0.4,0.5,0.55,0.65,0.7]` | 8.76% | 7.60% (`7.40%`) | 8.03% (`8.03%`) |

- 已有延迟参考（RTX 5060 Ti，12 词口语句 `'i get tired with the song and dance routine every single day'`）：
  - `Qwen3-1.7B`（纯 Transformer 裸跑）：权重 `4.07 GB`，`B=64` 峰值 `4.39 GB`，`B=1: 44.2 ms`、`B=20: 62.5 ms`、`B=64: 111.7 ms`（`573 句/s`）
  - `Qwen3.5-2B`（GatedDeltaNet Windows fallback）：权重 `3.51 GB`，`B=64` 峰值 `6.08 GB`，`B=1: 60.3 ms`、`B=20: 105.6 ms`、`B=64: 292.2 ms`（`219 句/s`）

---

## 3. 分阶段执行步骤

### Step 1：下载 4 个 Base 模型到本地目录

全部下载到 `D:\repositories\20260710_Design_of_Large_Corpus\LLM\`（总计约 13–14 GB 磁盘，下载前先确认 `D:` 盘剩余空间 ≥ 25 GB）。如直连 Hugging Face 较慢，可临时设置 `$env:HF_ENDPOINT="https://hf-mirror.com"`：

```powershell
$PY = "C:\Users\12432\.conda\envs\bci-repro\python.exe"
$ROOT = "D:\repositories\20260710_Design_of_Large_Corpus\LLM"

& $PY -c @"
from huggingface_hub import snapshot_download
models = [
    ("HuggingFaceTB/SmolLM2-1.7B",  r"$ROOT\SmolLM2-1.7B"),
    ("Qwen/Qwen3-1.7B-Base",        r"$ROOT\Qwen3-1.7B-Base"),
    ("Qwen/Qwen2.5-1.5B",           r"$ROOT\Qwen2.5-1.5B"),
    ("allenai/OLMo-2-0425-1B",      r"$ROOT\OLMo-2-0425-1B"),
]
for repo, dst in models:
    print(f"Downloading {repo} -> {dst} ...", flush=True)
    snapshot_download(repo_id=repo, local_dir=dst, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
print("ALL 4 DOWNLOADED.")
"@
```

**验收标准**：4 个目录下均存在 `config.json`、`tokenizer_config.json` 与 `.safetensors` 权重文件，且 `AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, device_map="cuda")` 均可无报错加载。

---

### Step 2：防坑必做——单模型 Tokenizer 边界检查 + 延迟/显存基准（每模型 ~1–2 分钟）

> **踩坑警示（非常重要！）**：此前测 `Qwen3.5-2B` 时，因误把 `pad_token`（`<|endoftext|>`）拼作句首前缀，导致 log-prob 错偏 `-10` 到 `-24` nats、全 7 篇 WER 暴涨。**任何新模型在大规模跑全 7 篇前，必须先过下面 3 项检查！**

写一个前置验证脚本（如 `preflight_4base_llms.py`），对每个模型依次执行：

1. **打印 Tokenizer 关键属性**：
   - `bos_token` / `bos_token_id`、`eos_token` / `eos_token_id`、`pad_token` / `pad_token_id`、`vocab_size`、`add_bos_token`。
   - **严禁直接拿 `pad_token` 当句首前缀**（除非该模型的 `bos_token == eos_token == "<|endoftext|>"` 且下面第 2、3 步实测通过）。
   - 如果 `pad_token is None`，仅在 padding tensor 时临时指定 `pad_id = eos_token_id`，并确保 `attention_mask` 正确屏蔽 padding 位置。
2. **单句 vs Batch 一致性验证 + 5 组经典口语纠错对检验**：
   - 对 5 组真实 Card 2024 易错对（`new york` vs `you you`、`green bay` vs `red by`、`kneading the dough` vs `meeting the no`、`prince of persia` vs `ring of person`、`live without dessert for the most part` vs `life without dissent for the most part`），分别测候选前缀：
     - `bos_token`（若有）
     - `eos_token`（若与 `bos_token` 不同）
     - `"\n"`
     - `""`（空前缀）
   - 确认：**① 单句前向与 batch 右 padding 前向得分差 `< 0.15` nats**；**② 5 组真值句 log-prob 均显著高于错误句（`A - B > 0`）**。
3. **3 个快速子集前缀对照（`fan23_t5` 全 60 句 + `willett21_self` 全 63 句 + `card24_p4` 前 200 句）**：
   - 从通过第 2 步的候选前缀中，选择最自然且在这 3 个子集上表现最稳的标准单 token 边界（优先 `bos_token` 或 `eos_token`；仅当两者均有异常时选 `"\n"` 或 `""`），记录到日志中并固定为该模型全 7 篇的唯一前缀。
4. **实测显存与短句延迟**：
   - 用同一句 12 词口语 `'i get tired with the song and dance routine every single day'`，测：
     - 模型权重显存（GB）
     - `B=8` 峰值显存（**验证 6 GB RTX 3060 笔记本余量**，目标 `< 5.0 GB`）
     - `B=64` 峰值显存（GB）
     - `B=1`、`B=20`、`B=64` 平均单次前向 + 交叉熵耗时（ms）与吞吐（句/秒）。

**实现细节（严防移位 bug）**：
- 拼接 token 时必须显式用 `prefix_ids + tok.encode(s, add_special_tokens=False)`，截断至 `192` tokens，**不要用字符串拼接再让 tokenizer 自动加特殊 token**（防止重复加 BOS 或首词合并异常）。
- 计算句级对数概率时必须严格对齐移位：
  ```python
  # logits: [B, L, V], ids_t: [B, L]
  lg = logits.float()
  tgt = lg[:, :-1].gather(2, ids_t[:, 1:].unsqueeze(-1)).squeeze(-1)
  lse = torch.logsumexp(lg[:, :-1], dim=-1)
  tok_lp = tgt - lse
  # 若 p_len = len(prefix_ids) >= 1，句子 token 位于位置 p_len .. n_tok-1，对应 tok_lp 下标 (p_len-1) .. (n_tok-2)
  # 若 p_len == 0，对应 tok_lp 下标 0 .. (n_tok-2)
  start = max(0, p_len - 1)
  score = float(tok_lp[b, start:n_tok - 1].sum().item())
  ```

---

### Step 3：全 7 篇（10 个评估臂）统一重打分评测

编写统一脚本（可复用/改造 `rescore_all7_qwen35_2b.py` 的结构，支持 `--model-dir`、`--tag`、`--prefix` 命令行参数），对 Step 1 的 4 个模型逐一跑完全部 10 个评估臂：

1. **完全同口径输入与候选扩增**：
   - 导入 `D:\repositories\communication-neuroprostheses-reproduction\shared\tools\opt_rescore.py` 的 `read_nbest` 与 `augment_nbest`；
   - 按第 2 节表格中每个臂的 `aug_acs` 调用 `augment_nbest(cands, top_k=20, acs=aug_acs)`；
   - 文本清洗与 `opt_rescore.py` 完全一致：
     ```python
     s = (
         sent.replace(">", "")
         .replace("  ", " ")
         .replace(" ,", ",")
         .replace(" .", ".")
         .replace(" ?", "?")
         .lower()
     )
     ```
   - 评测词归一化函数与 `opt_rescore.py` 完全一致：
     ```python
     def norm_words(s: str):
         s = re.sub(r"[^A-Za-z' ]", " ", str(s)).upper()
         return [w for w in s.split() if w != "'"]
     ```
2. **跨臂精确字符串去重缓存（`score_cache: dict[str, float]`）**：
   - 同一模型跑 10 个臂时共享 `score_cache`，保证数学 100% 等价且大幅节省 `card24_bigru48k` / `card24_p4_unigru` 及 `kunz25` 的重复候选打分时间（实测可省 ~5.8 万条重复候选）。
   - 每个模型跑完约 **8–15 分钟**（纯标准 Transformer 速度约 `500–900 句/s`，比 Qwen3.5-2B 快 2–3.5×），4 个模型总计约 **40–60 分钟**。
3. **权重评测**：
   - **固定权重（零调参）**：使用第 2 节表格中的固定 `(acs, alpha)`（字符 3 篇 `alpha=0.50`、语音 4 篇 `acs=0.30, alpha=0.55`），同时输出 `pooled_wer`、`equal_day_wer_mean`、`equal_day_wer_sd`、`per_day`、`per_group`（Jude 2026a 拆分 `t17` / `t18`）。
   - **扫参最优（诊断参考）**：使用第 2 节表格完全相同的 `(grid_acs, grid_alpha)` 网格（Kunz 含 `word_bonus ∈ {0.0, 0.5}`）。
   - **额外附加诊断（仅记录不改主口径）**：因为 49k/50k 词表模型与 151k 词表模型的 token 粒度不同，若某个模型在固定 `(0.30, 0.55)` 下出现明显长度偏置（输出总词数相对 ref 偏移 `> 1%`），记录总词数差 `hyp_words - ref_words` 以便分析。
4. **落盘文件命名（避免覆盖已有文件）**：
   - 在每个评估臂的结果目录下保存：
     - `<tag>_summary.json`（含模型路径、dtype、prefix_token、elapsed_sec、peak_vram_gb、fixed、swept_best）
     - `<tag>_fixed.tsv`（`key\tday\tsession\tref\thyp\tscore\ted\tref_len`）
   - 4 个 `<tag>` 分别为：`smollm2_1p7b`、`qwen3_1p7b_base`、`qwen25_1p5b`、`olmo2_1b`。
   - **严禁修改或删除**已有的 `summary.json`、`opt_summary.json`、`opt_fixed_*.tsv`、`qwen35_2b_*`。

---

### Step 4：汇总对比报告与误差剖析

全部 4 个模型跑完后，编写汇总脚本读取全部 10 个臂的：
- `summary.json`（KenLM 5-gram 单模型）
- `opt_summary.json`（OPT-6.7B FP16）
- `qwen35_2b_summary.json`（Qwen3.5-2B BF16）
- 4 个新模型的 `<tag>_summary.json`

生成正式实验报告至 **`D:\repositories\note\20261216_lightweight_base_llm_rescoring_report.md`**，必须包含以下 5 节：

1. **硬件开销与实时延迟总表**（6 个 LLM 横向对比）：
   - 权重显存、`B=8` 峰值显存（标注是否通过 6 GB RTX 3060 红线）、`B=64` 峰值显存；
   - `B=1 / B=20 / B=64` 毫秒延迟与吞吐（句/秒）；全 7 篇总耗时。
2. **全部 7 篇（11 行指标）Pooled WER 总对比表**：
   - 列：`KenLM5` | `OPT-6.7B` | `Qwen3.5-2B` | `SmolLM2-1.7B` | `Qwen3-1.7B-Base` | `Qwen2.5-1.5B` | `OLMo-2-0425-1B`（同时列出固定权重与括号内扫参值，并加粗每行最优与 6 GB 档最优）。
3. **Table 2 同口径 Equal-Day WER 对照表**（特别核对 **Card 2024 P4 14 天子集** 与 **41 天全集**、Jude 2026a T17/T18 等权日均值）。
4. **Card 2024 P4 逐句误差解剖**：
   - 统计每个模型相对 `OPT-6.7B` 的“变好句数 vs 变差句数”、总词数偏差 `hyp - ref`；
   - 抽取 Top-10 典型差异句（特别是专有名词/口语习语如 `green bay`、`prince of persia`、`courier country`、`ticks me off`），验证“纯英文 Base + 50k 小词表（`SmolLM2-1.7B` / `OLMo-2-0425-1B`）”是否真的修复了 `Qwen3.5-2B` 的专名与口语掉点问题。
5. **最终选型结论**：
   - 明确回答：① 哪一个 1B–2B Base 模型在 **6 GB RTX 3060 笔记本零量化** 约束下综合最强？② 它与 `OPT-6.7B` 的差距有多大（是否已追平或反超）？③ 是否建议在复现仓库 `README` 中将其列为“低显存（≤6 GB GPU）官方推荐替代模型”？

---

## 4. 风险检查与红线约束

- **不碰论文与 git 仓**：本计划属于纯实验评测，执行期间**不要修改** `D:\repositories\20261012_Comment_on_Recent_Progress_of_Language_BCI` 下任何 `.tex` 文件，也**不要**在 `communication-neuroprostheses-reproduction` 执行 `git commit / push`（等实验报告审阅后再决定是否写入 README 或论文补充材料）。
- **如遇到 `OLMo-2-0425-1B` 的 `transformers` 兼容性问题**：先确认 `transformers 5.22.1` 是否原生支持 `olmo2` architecture；若出现加载报错，记录精确报错信息并先完成其余 3 个模型，切勿降级破坏现有 `bci-repro` conda 环境。
- **诚实汇报异常**：如某模型在某臂出现 WER 反常升高，必须第一时间检查 prefix / tokenization / 词数偏置，不得跳过或隐瞒。
