# 独立复现提交速查（全程跑命令，5 步搞定）

> **两条红线**：① **切个人分支提 PR，严禁直接 push `main`**；② **严禁改动 `studies/*/results/` 已有文件**。  
> **命名示例**：下面统一以 **张三**（代号 `zhangsan`，也可用你的 GitHub ID 如 `alice_li`）为例，复制时替换成你自己的即可。

---

## Step 1：确认 Git 邮箱（保证头像进 Contributors 榜）+ 切个人分支
```bash
# 检查是否为自己 GitHub 账号绑定的邮箱；若不对，先 git config user.email "你的邮箱"
git config user.email

git fetch origin
git checkout -b verify/zhangsan origin/main
```

## Step 2：一键抓取本机配置 + 生成填报单
在 `bci-repro` 环境下执行（`--studies` 填你跑的篇目，1 篇写 1 个，多篇用逗号分隔）：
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
自动抓取你的 OS/WSL2、CPU、内存、GPU、显存、驱动、CUDA、PyTorch/TF/Transformers 与 `git commit`，生成 `verifications/20261216_zhangsan/verification_report.yaml`。

## Step 3：一键自动打包结果 + 回填指标（不用手动挑文件！）
把 `--from` 指向你跑出来的结果目录（若 Stage 1 贪心 CSV 和 Stage 2 解码结果在两个目录，空格隔开一起传即可；脚本会**自动只拷 `≤ 5 MB` 的纯文本结果，自动跳过权重、logits、原始数据和大 `nbest.tsv`**，并自动回填 WER/耗时/显存）：
```bash
python verifications/collect_and_check.py pack \
  --dir verifications/20261216_zhangsan \
  --study 20240815_card \
  --from studies/20240815_card/results/<你跑出的结果目录>
```
*(跑了 2 篇就对第 2 篇再执行一次 `pack` 即可。)*

## Step 4：补齐 YAML 里剩下的 TODO + 合规自检
打开 `verifications/20261216_zhangsan/verification_report.yaml`，只补填脚本抓不到的几项（复现层级、Stage 1 训练耗时/峰值显存、改参或文档踩坑说明），再跑一次校验确认输出 `Result: PASSED`：
```bash
python verifications/collect_and_check.py check --dir verifications/20261216_zhangsan
```

## Step 5：Commit、Push 并提 Pull Request
```bash
git add verifications/20261216_zhangsan/
git commit -m "verify(zhangsan): add independent reproduction results"
git push -u origin verify/zhangsan
```
推送完打开 GitHub 仓库主页，点击页面顶部的 **Compare & pull request → Create pull request** 等待合并即可（若尚未加入 Collaborators，则先在网页点 Fork，把 `origin` 指向自己 Fork 后再 push 提 PR）。

---

### 8 篇标准目录名与评测 Trial 数核对
| 目录名 | 标准 Trial 数 | 目录名 | 标准 Trial 数 |
| --- | ---: | --- | ---: |
| `20210512_willett` | 63 | `20250612_wairagkar` | 按评估日全量 (Mel $r$) |
| `20230831_willett` | 880 | `20250821_kunz` | T12 `100` / T15 `105` / T16 `85` |
| `20231201_fan` | 60 | `20260316_jude` | `275` (T17 `118` + T18 `157`) |
| `20240815_card` | 1,426 | `20260428_jude` | 417 |
