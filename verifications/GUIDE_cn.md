# 独立复现提交速查（4 条命令搞定）

> **两条红线**：① **切个人分支提 PR，严禁直接 push `main`**；② **严禁改动 `studies/*/results/` 已有文件**，所有结果放进 `verifications/<日期>_<代号>/`（如 `verifications/20261216_zhangsan/`）。
>
> **命名示例**：下面命令统一以 **张三**（英文代号 `zhangsan`，也可用你的 GitHub 用户名如 `alice_li`；姓名填 `"张三"` 或 `"Zhang San"`）为例，运行时替换成你自己的即可。

---

## Step 1：切出个人分支
```bash
git fetch origin
git checkout -b verify/zhangsan origin/main
```

## Step 2：一键采集本机配置 + 生成目录与 YAML 填报单
在 `bci-repro` 环境下执行（`--studies` 填你实际跑的篇目，1 篇直接写 1 个，多篇用逗号分隔）：
```bash
# 示例（跑 1 篇）
python verifications/collect_and_check.py init \
  --handle zhangsan --name "张三" \
  --studies 20240815_card

# 示例（跑 2 篇）
python verifications/collect_and_check.py init \
  --handle zhangsan --name "张三" \
  --studies 20240815_card,20260316_jude
```
脚本会自动抓取你的 **OS / CPU / 内存 / GPU / 显存 / 驱动 / CUDA / PyTorch / TF / Transformers / 当前 git commit**，并生成 `verifications/20261216_zhangsan/verification_report.yaml` 与对应研究子目录。

## Step 3：把每篇的小体积文本结果拷进对应子目录
- **必拷入（纯文本，单文件 ≤ 5 MB）**：
  - 文本 7 篇：Stage 1 贪心指标表（如 `val_greedy_per_trial.csv` / `final_report.json`）+ Stage 2a（`summary.json`、`final.tsv`、`trials.csv`）+ Stage 2b（`opt_summary.json` 或 `<llm>_summary.json`、`opt_fixed_*.tsv`）
  - 声码器 `20250612_wairagkar`：Mel Pearson $r$ 逐 trial `.csv` 与汇总 `.json`
- **严禁拷入**：权重（`*.pt`/`*.h5`/`*.ckpt`）、logits（`*.npz`/`*.npy`）、原始数据、`G5.trie.bin`、`.wav`、以及 **`> 5 MB` 的大 `nbest.tsv`**。

## Step 4：一键自动回填指标 + 合规自检 + 提 PR
```bash
# 自动从 summary.json / *_summary.json 回填 WER，并检查分支、基线、文件大小与格式
python verifications/collect_and_check.py check --dir verifications/20261216_zhangsan --autofill
```
打开 `verification_report.yaml` 补齐剩下的 `TODO`（复现层级、训练耗时/显存峰值、偏离说明与文档踩坑），再跑一次 `check` 显示 `PASSED` 后，按终端提示 `git add / commit / push`，在 GitHub 提交 **Pull Request → `main`** 等待合并即可（无仓库写权限则先 Fork 再提 PR）。

---

### 8 篇标准目录名与评测 Trial 数核对
| 目录名 | 标准 Trial 数 | 目录名 | 标准 Trial 数 |
| --- | ---: | --- | ---: |
| `20210512_willett` | 63 | `20250612_wairagkar` | 按评估日全量 (Mel $r$) |
| `20230831_willett` | 880 | `20250821_kunz` | T12 `100` / T15 `105` / T16 `85` |
| `20231201_fan` | 60 | `20260316_jude` | `275` (T17 `118` + T18 `157`) |
| `20240815_card` | 1,426 | `20260428_jude` | 417 |
