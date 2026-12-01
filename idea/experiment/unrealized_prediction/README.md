# 未实现的局部预测干扰实验（`unrealized_prediction`）

本目录包含“未实现的局部预测是否会经由 KV cache 干扰后文回答”一题的全部实验规范、数学定义、干预与统计代码、三个 7B–8B 模型的原始结果、汇总表及图表。实验检验提示词中间位置 $i$ 对从未写入文本的答案词 $A$ 形成的局部预期，在后文被新证据 $B$ 覆盖时是否仍会通过位置 $i$ 的 KV cache 拉偏最终回答；完整结论、数据解读与对 prefill 优化的启示请直接阅读研究报告 **[REPORT.md](REPORT.md)**。

## 目录结构

```text
unrealized_prediction/
├── README.md                  # 本说明文档
├── REPORT.md                  # 完整中文实验报告（含 F1–F11 图表与假设检验结论）
├── SPEC.md                    # 实验协议契约（假设、模板、不变式、结果文件格式）
├── MATH.md                    # 数学算子（读出方向、消融/冻结/完备性证明）与预注册统计判据
├── code/
│   ├── run_model.py           # 单模型完整主实验驱动（构造刺激、运行干预、写结果与健全性检查）
│   ├── run_mediation.py       # 3×4 析因中介补充实验（方向消融 × KV patch 窗口）
│   ├── run_all.sh             # 顺序调度三模型主实验的服务器脚本
│   ├── make_figures.py        # 从 results/ 生成全部图表 F1–F11 与 figures/FIGURES.md
│   ├── upred/                 # 核心推理与干预库
│   │   ├── model_io.py        # 模型/分词器加载、模型路径表与代码哈希
│   │   ├── runner.py          # 自定义逐层循环、KV patch / 方向消融 / 冻结 hook、fp32 解嵌入读出
│   │   ├── directions.py      # 统一中心化词表读出方向 prediction_direction 与高斯对照
│   │   ├── stimuli.py         # 刺激构造、等长对齐、模型特定筛选与漏斗统计
│   │   └── experiment.py      # 分组基线缓存、干预调度、logit lens 与注意力重算
│   ├── analysis/
│   │   ├── stats.py           # 预注册配对检验、bootstrap CI、Holm 校正与中介统计汇总
│   │   ├── verify_numerics.py # 独立 CPU fp32 参考实现（结构不变式、恒等/完备性与 GPU 对照）
│   │   └── tests/test_stats.py# 统计模块单元测试
│   └── data/
│       ├── facts.tsv          # 981 条原始事实（10 个关系族）
│       ├── relations.json     # 各关系族主模板 T1 槽位定义
│       └── filler.txt         # SCfar / WCfar 使用的 ~28-token 中性填充句
├── results/
│   ├── RUN_NOTES.md           # 实现细节、相对 SPEC 的偏离记录、命令与实测耗时日志
│   ├── llama31-8b-inst/       # Llama-3.1-8B-Instruct 原始结果文件
│   ├── qwen25-7b-inst/        # Qwen2.5-7B-Instruct 原始结果文件
│   ├── llama31-8b-base/       # Llama-3.1-8B 基础模型原始结果文件
│   └── summary/               # analysis/stats.py 输出的汇总表与 hypothesis_tests.json
├── figures/                   # F1_behavior.png – F11_mediation.png 及 FIGURES.md
└── notes/
    └── brief_for_report.md    # 主控实验验收摘要与解读纪要
```

## 运行环境

- **GPU 服务器硬件**：1× NVIDIA GeForce RTX 5090（32 GB 显存，每次仅驻留一个 7B–8B 模型）、208 核 CPU、宿主机 754 GB 内存（容器内存上限约 96 GB，运行 CPU `float32` 数值复核时需注意并发内存占用）。
- **软件栈**：`/root/miniconda3/bin/python`，核心依赖包括 `torch 2.7.0+cu128`、`transformers 4.57.6`、`scipy`、`pandas`、`statsmodels`、`matplotlib`。
- **服务器工作与模型路径**（定义于 `code/upred/model_io.py`）：
  - 代码与结果目录：`/root/autodl-tmp/upred/code/` 与 `/root/autodl-tmp/upred/results/`
  - `llama31-8b-inst`：`/root/autodl-tmp/models/Llama-3.1-8B-Instruct`
  - `qwen25-7b-inst`：`/root/autodl-tmp/models/Qwen2.5-7B-Instruct`
  - `llama31-8b-base`：`/root/models_base/Llama-3.1-8B`

## 复现步骤

### 1. 准备模型权重

将三个 HuggingFace 权重下载至 GPU 服务器上 `code/upred/model_io.py` 指定的本地路径（或在运行前同步更新 `MODEL_PATHS`）。下载完成后确认各权重分片（safetensors）完整且与官方校验一致。

### 2. 运行单模型完整主实验（GPU）

`code/run_model.py` 支持的主要参数：`--model`（必填，三模型标签之一）、`--out`（必填，输出目录）、`--n_items`（默认 300；设为 900 即运行全部通过筛选的样本，不抽样）、`--group`（默认 12 条/组）、`--seed`（默认 0）、`--max_tokens`（默认 24000）、`--time_budget_min`（默认无上限），以及可选开关 `--no_kvhead`、`--no_rc`、`--no_sa`、`--no_ablation`、`--no_freeze`、`--no_attn`、`--no_far`、`--no_lens`、`--no_reverse`。

```bash
cd /root/autodl-tmp/upred/code
python run_model.py --model qwen25-7b-inst  --n_items 900 --out ../results/qwen25-7b-inst  --time_budget_min 25
python run_model.py --model llama31-8b-inst --n_items 900 --out ../results/llama31-8b-inst --time_budget_min 30
python run_model.py --model llama31-8b-base --n_items 900 --out ../results/llama31-8b-base --time_budget_min 30
```

也可使用 `bash run_all.sh [model_tag ...]` 顺序执行（脚本默认等待 `/root/autodl-tmp/logs/dl_*.log` 中出现 `^DONE` 标记后再依次调用 `run_model.py`）。

### 3. 运行析因中介补充实验（GPU）

`code/run_mediation.py` 读取各模型已生成的 `items.jsonl`（保持完全相同的样本顺序与 12 条分组），运行 `ablate_dir ∈ {none, A, C}` × `patch_layers ∈ {none, late, mid, all}` 全部 12 个组合，写入 `mediation.csv`、`mediation_meta.json` 并向 `sanity.csv` 追加 `mediation_*` 校验行。主要参数：`--model`（必填）、`--results`（默认 `../results`）、`--group`（默认 12）、`--max_tokens`（默认 24000）。

```bash
cd /root/autodl-tmp/upred/code
python run_mediation.py --model llama31-8b-inst --results ../results
python run_mediation.py --model qwen25-7b-inst  --results ../results
python run_mediation.py --model llama31-8b-base --results ../results
```

### 4. 运行统计汇总与假设检验（CPU）

`code/analysis/stats.py` 参数为 `--results` 与 `--out`（均必填），执行 10,000 次样本与关系族整群 bootstrap、配对 $t$/Wilcoxon/符号检验及 Holm 校正：

```bash
cd unrealized_prediction/code
python -m analysis.stats --results ../results --out ../results/summary
```

### 5. 运行独立 CPU fp32 数值复核（CPU）

`code/analysis/verify_numerics.py` 使用独立实现与 `float32` eager 注意力复放前 `--n_items` 条样本并写出 `results/<model_tag>/verify_numerics.json`。主要参数：`--results`、`--model_tag`、`--model_path`（均必填）、`--n_items`（默认 20）、`--threads`（1–64，默认 64）、`--lens_style`（默认 `auto`）。**建议逐个模型串行运行，避免并发加载多个 fp32 权重触发容器内存上限。**

```bash
cd /root/autodl-tmp/upred/code
python -m analysis.verify_numerics --results ../results --model_tag llama31-8b-inst \
  --model_path /root/autodl-tmp/models/Llama-3.1-8B-Instruct --n_items 20 --threads 64
python -m analysis.verify_numerics --results ../results --model_tag llama31-8b-base \
  --model_path /root/models_base/Llama-3.1-8B --n_items 20 --threads 64
python -m analysis.verify_numerics --results ../results --model_tag qwen25-7b-inst \
  --model_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct --n_items 20 --threads 64
```

### 6. 生成图表 F1–F11（CPU）

`code/make_figures.py` 主要参数：`--results`（默认 `../results`）、`--figures`（默认 `../figures`）、`--n_boot`（默认 10000）、`--n_boot_profile`（默认 2000）。

```bash
cd unrealized_prediction
python code/make_figures.py
```

## 结果文件说明

### 单模型目录 `results/<model_tag>/`

- `meta.json`：模型架构参数、代码哈希、各阶段耗时、按关系族逐阶段筛选漏斗、阈值、随机种子与实验套件开关。
- `items.jsonl`：每条保留样本的完整元数据、各条件提示词与分词 ID、关键位置索引（`s0, s1, i, final, b0, b1, rand`）及位置 $i$ 局部预测概率。
- `behavior.csv`：8 个行为条件（`SC/WC/RC/SA/WA/EX/SCfar/WCfar`）在末位的首 token `logp_A/B/Aalt`、`LD`、`pref_A`、完整词教师强制得分 `fw_*` 及 top-1 诊断列。
- `patch.csv`：全部 KV 缓存替换（含 `WC→SC`、`SC→WC`、`RC→SC`、`WA→SA`、`SC←SC` 恒等、`subj_keepi` 与逐 KV 头替换）在末位的 `logp_*` 与 `LD`。
- `ablation.csv`：位置 $i$ 方向消融（`{A, C, B, gauss}` × `{zero, mean}` × 起始层 $l_0$）与 POP 式深层冻结（`pred` vs `rand`）结果。
- `logit_lens.csv`：位置 $i$ 在 `SC/WC/RC` 下逐层输出的 `logp_A`、`rank_A` 及辅助 `logp_B`、`logp_Aalt`。
- `attn.csv`：`SC` 与 `WC` 下逐层、逐查询头从末位 `final` 指向位置 $i$（`attn_final_to_i`）与主语跨度之和（`attn_final_to_subj`）的注意力权重。
- `sanity.csv`：恒等性、完备性、反向完备性、原生 HF 前向一致性、batch 形态噪声及中介交叉校验的最大与平均绝对偏差。
- `mediation.csv`：`run_mediation.py` 输出的 $3\times 4$ 析因中介实验逐样本 `logp_A/B` 与 `LD`（每条样本 12 行）。
- `mediation_meta.json`：中介实验运行参数、层窗口定义、hook 顺序、代码哈希与耗时。
- `verify_numerics.json`：`analysis/verify_numerics.py` 输出的 20 条样本结构不变式、CPU fp32 恒等/完备性及与 GPU bf16 的相关性与误差报告。

### 汇总目录 `results/summary/`

- `hypothesis_tests.json`：H1–H4 主检验与次级预注册中介检验的最终判定、效应量、置信区间与 Holm 校正 $p$ 值。
- `behavior.csv` / `behavior_delta.csv`：各行为条件均值及配对差（`SC−WC`、完整词、`SCfar−WCfar`）统计表。
- `patch_effects.csv` / `locality.csv` / `layer_decomposition.csv`：全部 KV patch 效应与恢复比例 $R$、`pred−rand` 局部性差值、中/末层窗口拆解与非加性检验。
- `ablation_contrasts.csv` / `ablation_patch_coupling.csv` / `mediation.csv`：方向消融对比（`A−C/gauss/B`）、消融与窗口替换的逐样本耦合及等价性检验、析因中介指标（$M_w, M_w^C, T_w, I_w$）。
- `redirect.csv` / `aligned.csv` / `freeze.csv` / `h4_correlations.csv`：重定向、一致对照、POP 冻结与 H4 Spearman 剂量-反应汇总表。

## 实测耗时与 GPU 预算

全部 GPU 实验总预算为 **120 分钟**，实际累计使用 **59.6 分钟**（单张 RTX 5090 进程墙钟时间，含模型加载与刺激构造，详录于 [RUN_NOTES.md](results/RUN_NOTES.md)）：

| 阶段 / 模型 | 保留样本数 | 干预行数 | 刺激构造 | 进程墙钟耗时 |
|---|---:|---:|---:|---:|
| Qwen 预实验（×3）+ 数值排查 + 缺片加载失败 | 12 / 24 / 24 | — | — | ≈ 3.1 min |
| `qwen25-7b-inst` 主实验 | 684 | 313,540 | 21.9 s | 12.7 min（1.05 s/item） |
| `llama31-8b-inst` 主实验 | 627 | 407,082 | 20.5 s | 17.0 min（1.56 s/item） |
| `llama31-8b-base` 主实验 | 661 | 429,182 | 21.7 s | 17.9 min（1.56 s/item） |
| 三模型析因中介补充实验（`run_mediation.py`） | 627 / 684 / 661 | 23,664 | — | 8.9 min（4.7 + 2.4 + 1.8 min） |
| **GPU 合计** | | | | **≈ 59.6 min / 120 min** |
