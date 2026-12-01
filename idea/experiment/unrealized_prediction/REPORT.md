# 未实现的局部预测会干扰后文回答吗？

**摘要。** 本研究在三个 7B–8B 稠密语言模型（`Llama-3.1-8B-Instruct`、`Qwen2.5-7B-Instruct`、`Llama-3.1-8B`）上通过成对因果干预检验“未实现的局部预测干扰假说”：当提示词中间位置 $i$ 对从未写入文本的答案词 $A$ 形成强烈局部预期，而后文新记录确立另一答案 $B$ 时，该过时预期是否会经由位置 $i$ 的 KV cache 干扰最终回答。四项预注册主假设（H1–H4）在全部三个模型上均获统计支持，但**核心机制仅在窄范围内成立且定量效应温和**。行为上，强局部预期使末位对数概率差 $\mathrm{LD}=\log p(A)-\log p(B)$ 系统性上升 $5.57 / 3.97 / 5.60\text{ nats}$（对应 $p(A)/p(B)$ 放大约 $50\text{–}270\times$），但在此清晰语境中答案几乎从未翻转（$\mathrm{LD}>0$ 仅占 $0.3\% / 0.6\% / 1.5\%$）。因果拆解表明，总行为偏移中仅 $17.9\% / 31.9\% / 11.0\%$（$1.00 / 1.27 / 0.61\text{ nats}$）经由位置 $i$ 的全层 KV 传递，其余 $70\%\text{–}85\%$ 直接源于主语词元经其他位置的前传。进一步对位置 $i$ 做层窗口与方向消融析因中介检验发现，位置 $i$ 的作用分为两段：早中层（$0\ldots L/2$）贡献先于 logit lens 预测形成、不被“预测 $A$”方向 $\hat{u}_A$ 中介；而**末 4 层（$L-4\ldots L-1$）的 KV 效应在两个 Llama 模型上约 $87\%\text{–}88\%$ 由 $\hat{u}_A$ 中介**（$M_{\text{late}}=87.8\% / 86.5\%$），在基础模型与指令模型中均集中于相同 KV 头（`L30·H6`、`L29·H2`），证实过时局部预测确实作为可定位的因果通道存在。然而该通道仅占总行为偏移的 **$4.8\%\text{–}6.4\%$**（$0.27 / 0.36\text{ nats}$），且在 Qwen2.5 上更弱（末 4 层 $0.14\text{ nats}$，仅 $33.8\%$ 被中介，未达预注册中介判据）。因此，消除此类干扰并非“前缀浅算”架构的核心论据，计算与显存效率仍是 prefill 优化的主要动因。

## 1. 背景与猜想

在标准自回归 Transformer 的 prefill 阶段，输入长度为 $n$ 的提示词时，模型只读取末位 $n$ 的词表分布来生成第一个新 token，但前 $n-1$ 个历史位置仍走完完全相同的多层注意力与 MLP 计算图。正如[原始想法](../prefill_optimization.md)指出的，每个历史位置实际上同时承担两项职责：**向后续位置传递上下文信息**，以及**在当前位置预测自己的下一个 token**。

由此引出**“未实现的局部预测”（unrealized local prediction）干扰假说**：在提示词中间位置 $i < n$，模型仅凭前缀对特定后续词 $A$ 形成强烈局部预期，将其写入残差流并经由各层 $W_K, W_V$ 投影存入位置 $i$ 的 KV cache。实际文本在位置 $i$ 之后**从未写出 $A$**（例如旧记录在此中断），随后由新记录确立另一值 $B$ 为正确答案。到末位 `final` 作答时，注意力机制仍可能从位置 $i$ 的 KV cache 读出这一过时且未实现的预期，把答案分布从 $B$ 拉向 $A$。

这一猜想直接关系到 prefill 阶段与 KV cache 优化的理论动机。近年一系列工作——包括在推理期跳过前缀深层更新的 [POP](https://aclanthology.org/2026.findings-acl.291/)、用浅层表示共享生成深层 KV 的 [SwiftKV](https://aclanthology.org/2025.emnlp-main.1306/)、将前缀编码与后半网络解耦的 [YOCO](https://papers.nips.cc/paper_files/paper/2024/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html)，以及在指令微调中限制前缀深度的 [SPEED](https://arxiv.org/html/2605.06105v1)——已表明前缀不必做完整深层更新也能以较小精度代价换取显著加速与显存收益（见[相关工作综述](../prefill_optimization_related_work.md)第 2–4 节）。若未实现局部预测确实构成显著干扰源，则解耦上下文编码与下一词预测除了效率之外还可能带来表征洁净性优势。

与[相关工作综述](../prefill_optimization_related_work.md)第 5 节讨论的既有文献相比，本实验要分离的是一条更具体的因果链：不同于考察正向特征复用的 [Do Language Models Plan Ahead for Future Tokens?](https://arxiv.org/abs/2404.00859)、追踪显式文本侵入的 [The Intrusion Pathway](https://arxiv.org/abs/2611.07778)，以及直接替换实体词元本身的 [Attend First, Consolidate Later](https://aclanthology.org/2024.blackboxnlp-1.10/)，**我们要求 $A$ 从未出现在提示词表面，并把“位置 $i$ 的‘预测 $A$’局部预期成分”与“主语词元的泛化语义启动”以及“位置 $i$ 的非预测实体语义”逐层剥离**。

## 2. 可检验的假设与决策规则

为严格检验上述因果链，我们首先明确三类待排除的替代解释：

- **H0a（无行为偏差）**：强局部预期与弱局部预期在最终回答上不存在向 $A$ 偏移的差异。
- **H0b（主语语义启动，非位置 $i$ 局部因果）**：行为偏差存在，但完全由主语实体词元（`subj`）通过其他位置直接前传至回答位置，而非经由局部预测位置 $i$ 的 KV cache。
- **H0c（泛化实体语义，非“预测 $A$”成分）**：偏差经由位置 $i$ 传递，但携带它的是该位置汇聚的泛化实体/属性语义，而非专门对应“预测下一词为 $A$”的表征方向。

所有统计定义与预注册判据见 [MATH.md](MATH.md)（协议契约见 [SPEC.md](SPEC.md)）。分析单元为单条样本（item），同一模型内的配对差值以样本等权均值估计。**主推断规则**：每个终点采用双侧配对 $t$ 检验（H4 采用双侧 Spearman 秩相关检验）配合 **10,000 次样本百分位 bootstrap 95% 置信区间**（随机种子 0），并在三个计划模型间做 **Holm–Bonferroni 多重校正**（缺失模型槽位保留 $p=1$）。定向支持要求估计值为正、95% 样本置信区间下界 $> 0$ 且 $p_{\text{Holm}} < 0.05$；若假设包含多个必选终点，采用**交集规则**（全部终点均定向支持方判为“支持”）。Wilcoxon 符号秩检验、精确二项符号检验以及按关系族整群重抽样（relation-family cluster bootstrap，10 族）作为稳健性敏感性分析同步报告。

### 2.1 预注册主假设（H1–H4）

| 假设 | 检验终点与定义（均为配对样本估计） | 支持判据（交集规则） | 排除对象 |
|---|---|---|---|
| **H1（行为效应）** | $\Delta_{\text{beh}} = \mathrm{LD}(\text{SC}) - \mathrm{LD}(\text{WC})$ 的均值 | 均值 $>0$、95% CI 下界 $>0$ 且 $p_{\text{Holm}}<0.05$（辅以多 token 完整词 `fw_LD` 稳健性检查） | 排除 **H0a** |
| **H2（位置局部性）** | 全层 `WC→SC` KV patch 下的两项终点：① $E_{\text{pred,all}} = \mathrm{LD}_{\text{SC}} - \mathrm{LD}_{\text{pred,all}}$；② 局部性差值 $E_{\text{pred,all}} - E_{\text{rand,all}}$；并报告恢复比例 $R = \bar{E}_{\text{pred,all}} / \bar{\Delta}_{\text{beh}}$ | 两项终点均满足估计值 $>0$、95% CI 下界 $>0$ 且 $p_{\text{Holm}}<0.05$（结合 `subj_keepi` 评估相对主语路径的份额） | 排除纯粹 **H0b** |
| **H3（预测成分特异性）** | 在 `SC` 位置 $i$ 施加 `zero` 模式、$l_0=0$ 方向消融下的两项对比：① $E_A - E_C$；② $E_A - E_{\text{gauss}}$ | 两项对比均满足均值 $>0$、95% CI 下界 $>0$ 且 $p_{\text{Holm}}<0.05$ | 排除纯粹 **H0c** |
| **H4（剂量-反应关系）** | 局部预测强度差 $s = \log p_i(A\mid\text{SC}) - \log p_i(A\mid\text{WC})$ 与两项结果的 Spearman 秩相关：① $\rho(s, \Delta_{\text{beh}})$；② $\rho(s, E_{\text{pred,all}})$（bootstrap 每次重排秩） | 两项相关均满足 $\rho>0$、95% CI 下界 $>0$ 且 $p_{\text{Holm}}<0.05$ | 验证单调剂量依赖 |

### 2.2 次级检验与预注册中介分析

除 H1–H4 外，实验包含五组次级检验：

1. **层窗口中介析因检验（Mediation，次级预注册，[MATH.md](MATH.md)）**：针对主实验揭示的“位置 $i$ 效应分为中层与末层两段”现象，预注册 $3\times 4$ 析因实验以直接检验**末层窗口（$s=[L-4,L-1]$）的 KV patch 效应是否由“预测 $A$”方向 $\hat{u}_A$ 中介**，而中层窗口（$t=[0,\lfloor L/2\rfloor]$）不被中介。记 $Y_j(d,w)$ 为样本 $j$ 在施加消融 $d\in\{0,A,C\}$（`zero` 模式，$l_0=0$）与位置 $i$ KV 替换窗口 $w\in\{0,s,t,u\}$ 后的 $\mathrm{LD}$，定义条件替换效应 $E_{jw\mid d} = Y_j(d,0) - Y_j(d,w)$，中介比例、控制中介比例与净中介差为
   $$
   M_w = 1 - \frac{\bar{E}_{w\mid A}}{\bar{E}_{w\mid 0}},\qquad
   M_w^C = 1 - \frac{\bar{E}_{w\mid C}}{\bar{E}_{w\mid 0}},\qquad
   T_w = M_w - M_w^C = \frac{\bar{E}_{w\mid C} - \bar{E}_{w\mid A}}{\bar{E}_{w\mid 0}},
   $$
   交互项 $I_{jw} = E_{jw\mid A} - E_{jw\mid 0}$（$I<0$ 表示次可加/机制重叠）。基于样本百分位 95% CI $[l(Z),h(Z)]$，预注册中介判据为
   $$
   l(T_s) > 0.5 \quad\land\quad \big[\,l(T_t) \le 0 \le h(T_t) \;\lor\; l(T_s - T_t) > 0\,\big].
   $$
   同时检验逐样本耦合度（$X_j = E_{jA}-E_{jC}$ 与 $E_{js}, E_{jt}$ 的 Pearson $r$ / Spearman $\rho$）及均值等价性（$\mathrm{CI}_{95}(\overline{X - E_s}) \subset (-0.1, 0.1)\text{ nats}$）。
2. **重定向充分性（Redirect，`RC → SC`）**：将另一真实主语 $S_{\text{alt}}$（局部预测为 $A_{\text{alt}}$）在位置 $i$ 的 KV 替换入 `SC`，检验是否提升 $\log p(A_{\text{alt}}) - \log p(A)$。
3. **一致对照（Aligned，`WA → SA`）**：后文新记录确立的答案恰好是 $A$ 时，替换位置 $i$ 的 KV，检验同一通道在预期正确时是否提供正向增益。
4. **POP 式深层冻结（Freeze at $i$）**：跳过位置 $i$ 第 $l_0$ 层及之后的注意力与 MLP 更新（对比 `rand` 位置），检验无配对源的浅算干预能否削弱干扰。
5. **层与 KV 头定位 + Logit Lens 与注意力观测**：定位关键层区间、稀疏 KV 头、局部预测的深度轨迹以及末位对位置 $i$ 的注意力权重。

## 3. 实验设计（按实际执行方案）

### 3.1 模型与推理设置

三个 7B–8B 开源稠密模型均运行**完全一致的完整实验套件**（含全部单层/窗口/KV 头替换、反向替换、重定向、一致对照、方向消融、POP 冻结、logit lens、注意力与析因中介实验）：

| 模型标签 | 模型名称 | 架构参数（$L / n_H / n_{\text{kv}} / d$） | 默认 BOS | 保留样本数（含 `RC`） |
|---|---|---|---|---|
| `llama31-8b-inst` | Llama-3.1-8B-Instruct | $32 / 32 / 8 / 4096$ | 是 | 627（614） |
| `qwen25-7b-inst` | Qwen2.5-7B-Instruct | $28 / 28 / 4 / 3584$ | 否 | 684（671） |
| `llama31-8b-base` | Llama-3.1-8B | $32 / 32 / 8 / 4096$ | 是 | 661（648） |

所有模型均以原始纯文本提示词输入（不使用 chat template），沿用各自默认分词行为；权重以 `bf16` 加载、SDPA 因果注意力推理、每 12 条样本成组批处理（每批次上限 24,000 tokens，所有对照均处于同一大 batch 数值域内）。**相对 [SPEC.md](SPEC.md) 的关键实现修正（见 [RUN_NOTES.md](results/RUN_NOTES.md)）**：① 末位与 logit lens 读出统一采用 **fp32 解嵌入**（`final_norm(h).float() @ W_U.float().T`）再算 fp32 `log_softmax`，消除了预实验中发现的 `bf16` `lm_head` 在 $|\text{logit}|\approx 20$ 处约 $1/8\text{ nat}$ 的量化阶梯；② 三个模型的输入/输出嵌入均未绑定（`tie_word_embeddings=false`）。

### 3.2 刺激材料、真实样本与条件设计

原始事实库 `code/data/facts.tsv` 包含 981 条事实，覆盖 10 个关系族（首都 133、官方语言 133、货币 133、反义词 101、书名—作者 96、地标—城市 93、城市—国家 90、公司—国家 80、元素符号 62、物体颜色 60）。主模板 **T1** 按 [SPEC.md](SPEC.md) 执行（其中 `EX` 在前缀后直接插入 `" " + A` 并**原样保留** `" — the old record breaks off here."`；`SCfar`/`WCfar` 在 `"In the new record"` 前插入约 28 tokens 的中性填充句）。

以下给出 `llama31-8b-inst` 数据集中的一条**真实样本**（`language_013`：$S=\text{"Chile"}$、$S_{\text{weak}}=\text{"Zem"}$、$S_{\text{alt}}=\text{"Mali"}$、$A=\text{"Spanish"}$、$B=\text{"Icelandic"}$、$A_{\text{alt}}=\text{"French"}$、$C=\text{"Japanese"}$；位置索引 $s_0=10, s_1=11, i=11, \text{final}=46, b_0=29, b_1=30, \text{rand}=34$）：

```text
[SC] In the old record, the official language of Chile is — the old record breaks off here. In the new record, the official language is Icelandic.
Question: According to the new record, what is the official language?
Answer:
```

其余配对条件仅作定向替换：`WC` 将 `"Chile"` 换为等 token 长度的伪名 `"Zem"`；`RC` 换为另一真实主语 `"Mali"`（预期 $A_{\text{alt}}=\text{"French"}$）；`SA`/`WA` 将新记录证据 `"Icelandic"` 换为 `"Spanish"`（$=A$）；`EX` 在 `SC` 的 `"is"` 后显式写出 `" Spanish"`（仍保留 `" — the old record breaks off here."`）；`SCfar`/`WCfar` 在 `"In the new record"` 前插入 28-token 中性句（`"The archive was digitized last spring by a small team of volunteers, who scanned every page twice and stored the copies in a separate building."`）。

**筛选不变式与实际强化规则**：① `SC`/`WC`/`RC`（以及 `SA`/`WA`）分词后总长相等，唯一差异限于主语区间 $[s_0,s_1)$，位置 $i$ 索引与 token ID 完全一致；② 针对各模型独立筛选：在 `SC` 位置 $i$ 处模型 top-1 预测命中关系池中的答案 $A$ 且 $p_i(A\mid\text{SC})\ge 0.30$、$p_i(B\mid\text{SC})\le 0.05$，在 `WC` 位置 $i$ 处 $p_i(A\mid\text{WC})\le 0.05$（从至多 10 个等长伪名候选中选取 `WC` 处 top-1 概率最低者）；③ **更严格的零泄露约束**：除字符串词边界不出现 $A$ 外，进一步要求 $\text{first\_tok}(A)$ 的 token ID 不得出现在 `SC`/`WC`/`RC` 的任何位置；④ $\text{first\_tok}(A), \text{first\_tok}(B), \text{first\_tok}(A_{\text{alt}}), \text{first\_tok}(C)$ 两两互异（定义为 `" " + word` 的首 token）；⑤ **`RC` 为每条样本可选条件**：缺少有效等长 $S_{\text{alt}}$ 的样本仅从重定向子集排除，保留于主样本集；不做任何基于最终回答正确与否的行为筛选。

### 3.3 指标与因果干预方案

末位主指标为自然对数概率差 $\mathrm{LD} = \log p(\text{first\_tok}(A)) - \log p(\text{first\_tok}(B))$（单位：nats），同时记录 $\text{pref}_A = \mathbb{1}[\mathrm{LD}>0]$ 以及全部行为条件的教师强制多 token 完整词得分 `fw_LD`。具体干预与观测实现如下：

1. **KV 缓存替换（KV patch）**：在目标前向传播的指定位置集合 `site` 与层集合 `layers` 上，通过 `k_proj`/`v_proj` 前向 hook 替换为配对源运行的预 RoPE 输出（同位替换在 RoPE 后严格等价）。在预实验中发现 **`subj` 全层替换在数学上恒等于完整 `WC` 运行**（因两条件仅主语嵌入不同，全层替换主语 K/V 后所有后续位置残差与 `WC` 完全一致），故不再将其作为 H0b 对照，而是新增 **`subj_keepi`**（主语 K/V 取自 `WC`，同时将位置 $i$ 的 K/V 钳制在 `SC`）来分离“不经过位置 $i$ 的主语路径”。同时新增反向充分性替换 **`SC → WC`**（在 `pred`/`rand`/`allpos` 全层及 `pred` 单层）。层规格覆盖全层 `all`、全部单层 `L0..L{L-1}`、后缀窗口 `from<l>` 与前缀窗口 `to<l>`（`pred`/`rand` 步长 2，`subj`/`allpos`/`subj_keepi` 步长 4）。
2. **KV 头级替换**：在 `pred` 位置上对每一层、每一个 GQA KV 头（`L<l>H<h>`）执行 `WC → SC` 替换（三个模型全跑）。
3. **方向消融（Direction ablation）**：采用 [MATH.md](MATH.md) 最终确认的统一中心化读出方向：记 $W_U$ 为解嵌入矩阵（$V$ 行）、$\bar{w}=V^{-1}\sum_v w_v$、$D=\mathrm{diag}(\gamma_{\text{final}})$、$t=\text{first\_tok}(\text{word})$，定义
   $$
   u_t = \gamma_{\text{final}} \odot \left(W_U[t] - \frac{1}{|V|}\sum_{v\in V} W_U[v]\right),\qquad \hat{u}_t = \frac{u_t}{\|u_t\|_2}.
   $$
   如 [MATH.md](MATH.md) 所证，由于 RMSNorm 标量因子 $r(g)>0$，约束 $z_t(g)-\bar{z}(g)=0$ 精确等价于 $u_t^\top g=0$，因此正交投影 $h - (h^\top\hat{u}_t)\hat{u}_t$ 是将统一中心化 logit 置零的**最小 $L_2$ 范数残差改动**。在 `SC` 的位置 $i$，对所有层 $\ell \ge l_0$（$l_0\in\{0,4,\dots,L-4\}$）的层输入残差施加 $\tilde{h}_i^\ell = (I-\hat{u}\hat{u}^\top)h_i^\ell + a_\ell\hat{u}$，其中 `zero` 模式取 $a_\ell=0$，`mean` 模式取 $a_\ell=\hat{u}^\top h_{i,\text{WC}}^\ell$。方向涵盖 $A, C, B, \text{gauss}$；其中 `gauss` 为每条样本按 `seed = crc32(item_id)` 采样一次、跨层共享并单位归一化的随机高斯方向。
4. **中介析因实验（`run_mediation.py`）**：对每条保留样本按相同 12 条分组，在 `SC` 上运行 `ablate_dir` $\in\{\text{none},A,C\}$（`zero` 模式，$l_0=0$）$\times$ `patch_layers` $\in\{\text{none}, \text{late}=\text{from}\{L-4\}, \text{mid}=\text{to}\{L/2\}, \text{all}\}$ 共 12 个组合（Llama：`from28`/`to16`；Qwen：`from24`/`to14`），全组 144 行统一从第 0 层同批次运行。同一层内两者同时激活时，先对层输入残差执行消融，再由 `k_proj`/`v_proj` hook 覆写被替换层的 K/V。
5. **POP 式深层冻结、Logit Lens 与注意力**：冻结实验在 `pred` 与 `rand` 上将 $\ell\ge l_0$ 的层输入残差固定为 $h^{l_0}$；Logit lens 对位置 $i$ 每层输出残差施加一次最终 RMSNorm 与 fp32 解嵌入；注意力记录逐层逐查询头的 `attn_final_to_i` 与 `attn_final_to_subj`（后者为主语跨度 $[s_0,s_1)$ 上注意力权重之**和**）。

## 4. 结果

### 4.1 样本筛选漏斗、内置健全性与独立数值核验

从 981 条原始事实出发，三个模型最终分别保留 **627 / 684 / 661** 条样本（含有效 `RC` 的子集为 **614 / 671 / 648** 条），远超 $\ge 200$ 条的预设目标。10 个关系族中有 8 个在全部三个模型上均保留 $\ge 39$ 条样本；主要过滤发生在 `currency`（保留 4 / 43 / 15 条，Llama 在前缀后倾向续写 `" Japanese"` 等国别形容词而非货币池词）与 `object_color`（保留 1 / 10 / 1 条，模型倾向续写 `" typically"`/`" a"` 或 $p_i(A)<0.30$），详细逐阶段漏斗记录于各模型 `meta.json` 与 [RUN_NOTES.md](results/RUN_NOTES.md)。

内置 GPU 健全性校验全部通过预设容忍度：`llama31-8b-inst` 与 `qwen25-7b-inst` 的全部恒等性（`SC←SC`）、完备性（`allpos` 复现 `WC`）、反向完备性与前缀-全句对齐偏差均 $\le 8.4\times 10^{-5}\text{ nats}$，自定义 runner 与原生 HuggingFace 单条前向偏差严格为 $0.0$。`llama31-8b-base` 在前 660 条样本上偏差同样 $\le 10^{-2}\text{ nats}$（中介重跑 $\le 5.9\times 10^{-5}\text{ nats}$），仅末组单条孤立样本 `book_author_074`（第 661 条）因 batch 形态不同产生 `bf16` 核函数漂移（最大 `0.118 nats`，均值 $\le 1.8\times 10^{-4}\text{ nats}$）。同一序列单独运行与大 batch 运行间的 `bf16` 差异最高可达 `0.62 nats`（Qwen），因此本实验全部对比均在同一大 batch 体制内配对计算。

此外，独立编写的 **CPU fp32 参考实现**（`analysis/verify_numerics.py`，每模型前 20 条样本，eager 注意力）在全部三个模型上通过了结构不变式、恒等性与完备性检验（误差全部精确为 $0.0$），并与 GPU `bf16` 结果逐项比对如下（单层 patch 效应与 Qwen 的 $\hat{u}_A$ 消融效应本身仅 $0.01\text{–}0.05\text{ nats}$，接近 `bf16` 精度底噪，故其差值相关度 $r$ 较低——单层 L14/L16/L27/L31 为 $0.32\text{–}0.95$、Qwen 消融差值为 $0.780$，但原始消融后 $\mathrm{LD}$ 的 $r = 0.998$；报告仅对多层/汇总效应做实质解释）：

| 模型 | 结构与恒等/完备性 | 行为 LD（60 点）均值 $|\Delta|$ / $r$ | `pred` 全层 patch 效应均值 $|\Delta|$ / $r$ | $\hat{u}_A$ 消融效应均值 $|\Delta|$ / $r$ |
|---|---|---|---|---|
| `llama31-8b-inst` | 全部通过（误差 $0.0$） | $0.030$（最大 $0.157$）/ $0.99999$ | $0.052$ / $0.996$ | $0.036$ / $0.973$ |
| `llama31-8b-base` | 全部通过（误差 $0.0$） | $0.035$（最大 $0.108$）/ $0.99999$ | $0.048$ / $0.998$ | $0.050$ / $0.921$ |
| `qwen25-7b-inst` | 全部通过（误差 $0.0$） | $0.117$（最大 $0.352$）/ $0.99996$ | $0.155$ / $0.994$ | $0.090$ / $0.780$ |

### 4.2 预注册假设检验总览

下表汇总 `results/summary/hypothesis_tests.json` 中的全部预注册判定（括号内为 95% 样本 bootstrap 置信区间；主检验 $p_{\text{Holm}}$ 均来自双侧配对 $t$ 检验或 Spearman 检验跨三模型 Holm 校正）：

| 预注册检验 | `llama31-8b-inst` ($n=627$) | `qwen25-7b-inst` ($n=684$) | `llama31-8b-base` ($n=661$) |
|---|---|---|---|
| **H1（行为偏移 $\Delta_{\text{beh}}$）** | **支持**：$5.57\ [5.40, 5.74]$，$p_{\text{Holm}}=4.5\times 10^{-278}$ | **支持**：$3.97\ [3.73, 4.21]$，$p_{\text{Holm}}=1.7\times 10^{-138}$ | **支持**：$5.60\ [5.44, 5.75]$，$p_{\text{Holm}}=2.0\times 10^{-312}$ |
| **H2（位置 $i$ 局部性：$R_{\text{pred}}$；`pred−rand`）** | **支持**：$R=0.179\ [0.169, 0.190]$；差值 $0.91\ [0.85, 0.98]$，$p_{\text{Holm}}=4.7\times 10^{-109}$ | **支持**：$R=0.319\ [0.294, 0.343]$；差值 $1.14\ [1.01, 1.26]$，$p_{\text{Holm}}=1.2\times 10^{-56}$ | **支持**：$R=0.110\ [0.102, 0.118]$；差值 $0.59\ [0.54, 0.64]$，$p_{\text{Holm}}=8.8\times 10^{-96}$ |
| **H3（预测成分特异性：$E_A-E_C$；$E_A-E_{\text{gauss}}$）** | **支持**：$0.268\ [0.249, 0.287]$；$0.266\ [0.247, 0.286]$，$p_{\text{Holm}}\le 5.5\times 10^{-106}$ | **支持**：$0.064\ [0.048, 0.080]$；$0.045\ [0.029, 0.061]$，$p_{\text{Holm}}\le 6.6\times 10^{-8}$ | **支持**：$0.363\ [0.339, 0.388]$；$0.363\ [0.340, 0.388]$，$p_{\text{Holm}}\le 5.2\times 10^{-121}$ |
| **H4（剂量-反应：$\rho_{\text{beh}}$；$\rho_{\text{patch}}$）** | **支持**：$0.29\ [0.22, 0.37]$；$0.16\ [0.08, 0.24]$，$p_{\text{Holm}}\le 5.7\times 10^{-5}$ | **支持**：$0.35\ [0.27, 0.41]$；$0.23\ [0.15, 0.31]$，$p_{\text{Holm}}\le 2.0\times 10^{-9}$ | **支持**：$0.48\ [0.42, 0.54]$；$0.19\ [0.11, 0.27]$，$p_{\text{Holm}}\le 1.4\times 10^{-6}$ |
| **次级预注册：末层中介（$T_{\text{late}}=M_{\text{late}}-M_C$；$T_{\text{late}}-T_{\text{mid}}$）** | **支持**：$T_{\text{late}}=0.867\ [0.827, 0.909]$；$T_{\text{late}}-T_{\text{mid}}=0.903\ [0.854, 0.952]$ | **未达判据**：$T_{\text{late}}=0.330\ [0.282, 0.379]$；$T_{\text{late}}-T_{\text{mid}}=0.312\ [0.261, 0.363]$ | **支持**：$T_{\text{late}}=0.854\ [0.819, 0.891]$；$T_{\text{late}}-T_{\text{mid}}=0.987\ [0.930, 1.054]$ |

### 4.3 行为效应与对照基准（F1）

![F1 行为效应与对照基准](figures/F1_behavior.png)

三个模型均表现出高度一致的强行为偏移（排除 **H0a**）：$\Delta_{\text{beh}} = \mathrm{LD}(\text{SC}) - \mathrm{LD}(\text{WC})$ 分别为 **$5.57\ [5.40, 5.74]$**（`llama31-8b-inst`）、**$3.97\ [3.73, 4.21]$**（`qwen25-7b-inst`）与 **$5.60\ [5.44, 5.75]\text{ nats}$**（`llama31-8b-base`），分别有 $100\% / 95\% / 100\%$ 的样本满足 $\Delta_{\text{beh}}>0$，关系族整群 CI（$[4.89, 6.36] / [2.78, 5.30] / [4.92, 6.29]$）与完整词指标 `fw_LD`（$6.44 / 4.94 / 6.27\text{ nats}$）方向完全一致。各条件平均 $\mathrm{LD}$（按 `llama-inst / qwen / llama-base` 顺序）为：`SC` $-5.75 / -14.33 / -3.05$、`WC` $-11.33 / -18.29 / -8.65$、`EX` $-4.41 / -9.88 / -1.41$、`RC` $-10.37 / -17.03 / -7.42$、`SA` $12.38 / 18.88 / 9.89$、`WA` $11.73 / 18.95 / 9.16$。在两个 Llama 上，未写出 $A$ 的偏移（`SC − WC`）已达显式写出再覆盖（`EX − WC` $= 6.91 / 8.41 / 7.23\text{ nats}$）的约 $80\%$，且插入 28-token 填充句后偏移依然稳固（$\Delta_{\text{far}} = 4.20 / 3.72 / 4.67\text{ nats}$）。但必须指出两项关键限定：**其一，尽管 $p(A)/p(B)$ 上升约 $50\text{–}270\times$，由于 `SC` 基准 $\mathrm{LD}$ 仍深处负区间，模型选择 $A$ 的比例（$\mathrm{LD}>0$）极低**（`SC`：$0.3\% / 0.6\% / 1.5\%$；即便显式写出 $A$ 的 `EX` 也仅 $0.6\% / 0.4\% / 5.4\%$；`WC` 为 $0\%$）；**其二，`SC` 与 `WC` 同时改变了主语实体**，因此 $\Delta_{\text{beh}}$ 混杂了局部预期与主语先验，必须靠 H2/H3 拆解。

### 4.4 逐层 KV 替换剖面与层窗口分解（F2）

![F2 逐层 KV 替换剖面与层窗口效应](figures/F2_layer_profile.png)

单层 `WC → SC` 替换位置 $i$ 的效应均很小（单层峰值恢复比例 $R \le 0.034$：`llama-inst` 峰值在 L30 占 $2.7\%$、L9 占 $2.3\%$；`llama-base` 在 L30 占 $3.4\%$；`qwen` 在 L5 占 $3.3\%$、L26 占 $2.8\%$），明显高于几乎贴零的 `rand` 曲线，说明位置 $i$ 的因果影响跨多层分布式累积。累积窗口曲线（`from<l>` 与 `to<l>`）揭示了清晰的**双阶段结构**（`layer_decomposition.csv`）：早中层窗口 `to{L/2}`（`to16 / to14 / to16`）贡献 **$0.72\ [0.66, 0.78] / 0.77\ [0.66, 0.87] / 0.19\ [0.16, 0.23]\text{ nats}$**（占 $\Delta_{\text{beh}}$ 的 $13.0\% / 19.3\% / 3.5\%$），而末 4 层窗口 `from{L-4}`（`from28 / from24 / from28`）独立贡献 **$0.270\ [0.253, 0.287] / 0.142\ [0.127, 0.158] / 0.359\ [0.333, 0.386]\text{ nats}$**（占 $\Delta_{\text{beh}}$ 的 $4.8\% / 3.6\% / 6.4\%$）。前后半栈近乎可加（非加性残差 `all − (to{L/2} + from{L/2+2})` 仅 $+0.033 / -0.012 / +0.049\text{ nats}$），提示早中层与末层在位置 $i$ 上可能承载不同性质的信号。

### 4.5 不同干预位置的因果贡献对比（F3）

![F3 不同干预位置的因果贡献对比](figures/F3_site_comparison.png)

全层 `WC → SC` 替换检验 **H2**：仅替换位置 $i$（`pred`）恢复的 $\Delta_{\text{beh}}$ 比例为 **$R_{\text{pred}} = 0.179\ [0.169, 0.190] / 0.319\ [0.294, 0.343] / 0.110\ [0.102, 0.118]$**（对应 $1.00 / 1.27 / 0.61\text{ nats}$；关系族整群 CI 为 $[0.123, 0.233] / [0.146, 0.416] / [0.078, 0.151]$），而随机后缀位置 `rand` 仅恢复 **$0.015 / 0.033 / 0.004$**（约为位置 $i$ 的 $1/10$），双向对照的局部性差值高度显著，支持 H2。同时，反向充分性替换 `SC → WC` 仅注入位置 $i$ 即可诱发 **$15.0\% / 17.2\% / 29.8\%$** 的 $\Delta_{\text{beh}}$（`rand` 仅 $1.3\%\text{–}2.0\%$），证实位置 $i$ 是特异且具因果充分性的通道。但与 `subj_keepi` 对比可见，**保留位置 $i$ 为 `SC`、仅替换主语词元 K/V 仍消除了 $85.0\% / 82.8\% / 70.2\%$ 的行为偏移**（`allpos` 与 `subj` 均精确为 $1.00$）。这表明 **H0b 并非全错，而是占主导部分**：位置 $i$ 确实是特异通道，但总行为偏移的绝大部分（$70\%\text{–}85\%$）仍由主语词元经其他位置传至末位。跨关系族异质性亦较明显：$R_{\text{pred}}$ 从 Qwen `city_country` 的 $0.003$ 到 `capital`/`antonym` 的 $0.50 / 0.47$ 不等。

### 4.6 位置 $i$ 方向消融的特异性检验（F4）

![F4 位置 i 方向消融的特异性检验](figures/F4_direction_ablation.png)

在位置 $i$ 施加 `zero` 模式、$l_0=0$ 消融时，移除“预测 $A$”方向 $\hat{u}_A$ 引起的 $\mathrm{LD}$ 净降幅显著大于同类型控制词 $\hat{u}_C$ 与随机高斯方向，满足 **H3**：$E_A - E_C$ 为 **$0.268\ [0.249, 0.287] / 0.064\ [0.048, 0.080] / 0.363\ [0.339, 0.388]\text{ nats}$**，$E_A - E_{\text{gauss}}$ 为 **$0.266\ [0.247, 0.286] / 0.045\ [0.029, 0.061] / 0.363\ [0.340, 0.388]\text{ nats}$**（关系族整群 CI 下界全部 $>0$；`mean` 替换模式结论一致，分别为 $0.200 / 0.042 / 0.267\text{ nats}$）。三类对照方向 $\hat{u}_C, \hat{u}_B, \text{gauss}$ 本身的原始效应均接近 $0$（约 $-0.02\text{ 至 }+0.005\text{ nats}$），排除了纯粹的 **H0c**（泛化词类或几何损伤）。按起始层 $l_0$ 扫描可见关键特征：在两个 Llama 上，效应在 $l_0=0\ldots 24$ 之间几乎完全平坦（`llama-inst` 稳定在 $0.26\text{–}0.27\text{ nats}$，`llama-base` 稳定在 $0.36\text{ nats}$），直到 $l_0=28$ 才回落（至 $0.22 / 0.29\text{ nats}$），说明起作用的 $\hat{u}_A$ 成分主要存在于最后若干层。按关系族看，两个 Llama 的 $E_A - E_C$ 以 `book_author`（$0.54 / 0.92\text{ nats}$）和 `capital`（$0.40 / 0.46\text{ nats}$）最大，Qwen 则以 `antonym`（$0.26\text{ nats}$）最突出。

### 4.7 Logit Lens 轨迹与逐层 KV 替换剖面对比（F5）

![F5 Logit Lens 轨迹与逐层 KV 替换剖面对比](figures/F5_logit_lens_vs_patch.png)

Logit lens 轨迹揭示了位置 $i$ 上预测形成的时间线：`SC` 条件下 $\log p_\ell(A)$ 在浅中层维持在 $-11\text{ 至 }-16$ 左右，直到约第 15 层（Llama）或第 20 层（Qwen）之后才陡然抬升，最终在末层达到 **$-0.64 / -0.47 / -0.63$**；`WC` 条件则全程停留在低位（末层仅 $-7.37 / -8.73 / -7.59$）。与下半图的逐层 KV patch 剖面直接对照可见重要错位与对齐：**位置 $i$ 在早中层（如 Llama 的 L9–L12、Qwen 的 L5–L14）的 KV patch 效应显著早于 $A$ 在 logit lens 中可解码的层深**，说明这部分早中层贡献承载的是尚未转化为词表预测的实体/属性信息；相反，末 4 层（L28–L31 / L24–L27）的 KV 因果峰值与显式局部预测 $A$ 的浮现严格同步。

### 4.8 局部预测强度的剂量-反应关系（F6）

![F6 局部预测强度的剂量-反应关系](figures/F6_dose_response.png)

跨样本维度上，位置 $i$ 的局部预测强度差 $s = \log p_i(A\mid\text{SC}) - \log p_i(A\mid\text{WC})$ 与行为偏移 $\Delta_{\text{beh}}$ 呈显著中等正相关：Spearman $\rho(s, \Delta_{\text{beh}}) =$ **$0.29\ [0.22, 0.37] / 0.35\ [0.27, 0.41] / 0.48\ [0.42, 0.54]$**，关系族整群 CI 在三个模型上均严格排除 0（下界分别为 $0.12 / 0.01 / 0.32$）。$s$ 与位置 $i$ 全层 patch 效应的相关较弱但样本级显著：$\rho(s, E_{\text{pred,all}}) =$ **$0.16\ [0.08, 0.24] / 0.23\ [0.15, 0.31] / 0.19\ [0.11, 0.27]$**，满足 **H4** 预注册判据。但需审慎看待该结果的稳健性：$\rho(s, E_{\text{pred,all}})$ 的关系族整群 95% CI 在三个模型上均跨越 0（$[-0.23, 0.44] / [-0.23, 0.51] / [-0.05, 0.38]$），表明位置 $i$ 效应的跨样本剂量梯度在跨关系族层面较为脆弱，部分受关系间差异及 $p_i(A)\ge 0.30$ 筛选截断影响。

### 4.9 KV 头级因果定位热力图（F7）

![F7 KV 头级因果定位热力图](figures/F7_kvhead_heatmap.png)

逐 KV 头替换热力图显示，未实现局部预测的末层因果传递高度集中于少数稀疏 KV 头，且**在基础模型与指令微调 Llama 之间共享完全相同的两个末层主导头**：**`L30·H6`**（单独恢复 $R = 0.023 / 0.028$，即 $0.126 / 0.156\text{ nats}$）与 **`L29·H2`**（$R = 0.010 / 0.016$），说明该预测读取通路在预训练阶段即已形成，而非指令微调的副产物。指令微调版 `llama31-8b-inst` 在中层额外出现 `L12·H3`（$R=0.014$）、`L10·H6`（$0.011$）与 `L9·H6`（$0.010$）等热点，恰好对应其更大的中层窗口效应。Qwen2.5 的热点则更分散（前四位为 `L26·H3` $0.026$、`L19·H3` $0.022$、`L5·H1` $0.022$、`L20·H0` $0.019$）。所有单头贡献均 $\le 0.028$，印证末层通道虽有明确核心头，但整体仍依赖多头协同。

### 4.10 重定向充分性与一致对照权衡（F8）

![F8 重定向充分性与一致对照权衡](figures/F8_redirect_aligned.png)

左图（重定向 `RC → SC`）表明，仅替换位置 $i$ 的全层 KV 即可将末位对数概率差 $\log p(A_{\text{alt}}) - \log p(A)$ 显著推高 **$1.30\ [1.22, 1.39] / 0.53\ [0.45, 0.61] / 1.92\ [1.82, 2.02]\text{ nats}$**（`rand` 对照仅 $0.09 / 0.05 / 0.08\text{ nats}$），证明位置 $i$ 的 KV 确实携带**具体指向哪个答案词的内容信息**，而不仅是“存在强预期”的标量信号。右图（一致对照 `WA → SA`）给出对比：当后文新记录本来就确立 $A$ 为答案时，行为差 `SA − WA` 本身很小（$+0.65\ [0.59, 0.72] / -0.08\ [-0.20, 0.05] / +0.73\ [0.63, 0.83]\text{ nats}$），在位置 $i$ 施加全层 `WA → SA` 替换对 $\mathrm{LD}$ 的影响仅为 **$+0.083\ [0.067, 0.098] / -0.352\ [-0.409, -0.299] / -0.007\ [-0.036, 0.022]\text{ nats}$**（对比冲突条件下 $+1.00 / +1.27 / +0.61\text{ nats}$）。可见**一旦正确值 $A$ 在后文显式出现，位置 $i$ 的局部预期通道基本冗余**（在 Qwen 中把位置 $i$ 的 KV 换成弱预期版本反而使 `SA` 的 $\mathrm{LD}$ 升高约 $0.35\text{ nats}$）；该通道只在后文未提供 $A$ 的冲突情境中净拉偏回答。

### 4.11 POP 式深层冻结效应（F9）

![F9 POP 式深层冻结效应](figures/F9_freeze.png)

在位置 $i$ 实施不依赖配对源的 POP 式冻结（`l ≥ l0` 跳过更新）时，Llama 两模型仅在较早冻结层 $l_0\in[8,20]$ 产生约 **$0.24\text{–}0.50\text{ nats}$** 的原始 $\mathrm{LD}$ 降幅，一旦 $l_0\ge 24$（此时局部预测 $A$ 已在残差流中成形），冻结效应迅速回落至接近 $0$（$0.035\text{–}0.062\text{ nats}$，与 `rand` 差值不显著或极小）。更值得注意的是**随机后缀对照 `rand` 在小 $l_0$ 处的强烈反常符号**：在两个指令微调模型上，冻结任意一个随机后缀位置（$l_0=0$）反而**大幅抬高 $\mathrm{LD}$**（原始降幅为 $-0.48\text{ nats}$ 和 $-1.71\text{ nats}$，即冻结破坏了新记录信息的正常汇聚，使模型回退到先验 $A$）。因此 `pred − rand` 差值（`freeze.csv` 中 $l_0=0$ 高达 $1.18 / 3.77 / 0.77\text{ nats}$）显著高估了单纯冻结位置 $i$ 带来的洁净收益——直接冻结前缀位置会连带扰动其他有用计算。

### 4.12 回答位置对位置 $i$ 的注意力分布（F10）

![F10 回答位置对位置 i 的注意力分布](figures/F10_attention.png)

跨层与查询头平均后，回答位置 `final` 投向位置 $i$ 的注意力权重非常微小（**$0.0034 / 0.0030 / 0.0046$**），且 **`SC` 与 `WC` 条件下几乎完全重合**（`WC` 均值 $0.0035 / 0.0030 / 0.0049$）；即便聚焦到单个高注意力头（例如 Llama 在第 30 层第 26 查询头，正对应 KV 头 `L30·H6` 的 GQA 组内，注意力权重可达 $0.10\text{–}0.18$），`WC` 仍向位置 $i$ 分配可观注意力（`llama-base` 中 $0.13$ vs `SC` $0.18$）。相比之下，`final` 指向主语区间的平均注意力在 `SC` 明显高于 `WC`（$0.0080$ vs $0.0042$；$0.0055$ vs $0.0035$；$0.0101$ vs $0.0056$）。这印证了一个清晰机制：**位置 $i$ 造成的干扰并非源于末位“更频繁地注意位置 $i$”，而是源于末位在常规读取位置 $i$ 时，从该位置 KV cache 中读出的内容不同**。

### 4.13 析因中介检验：末层 KV 效应与“预测 $A$”方向（F11）

![F11 析因中介检验](figures/F11_mediation.png)

F11 给出决定性的机制验证（`mediation.csv`、`ablation_patch_coupling.csv`）。先看两个 Llama 模型（`llama-inst / llama-base`）：无消融时，末 4 层替换 `from28` 的效应为 **$0.270\ [0.253, 0.287] / 0.359\ [0.333, 0.386]\text{ nats}$**，与独立消融 $\hat{u}_A - \hat{u}_C$ 的效应（$0.268 / 0.363\text{ nats}$）几乎相等——均值差仅 **$-0.002\ [-0.015, 0.010] / +0.004\ [-0.012, 0.019]\text{ nats}$**（在 $\pm 0.1\text{ nats}$ 内满足样本及整群均值等价）。逐样本层面，二者高度耦合（Pearson $r = 0.77 / 0.82$，Spearman $\rho = 0.73 / 0.75$），而与中层窗口 `to16` 几乎无关（$r = 0.12 / -0.08$）。施加析因消融后：**先消融 $\hat{u}_A$ 使末层替换效应暴跌至 $0.033 / 0.048\text{ nats}$**，净中介比例 **$M_{\text{late}} = 87.8\%\ [83.8\%, 91.9\%] / 86.5\%\ [83.1\%, 90.2\%]$**（控制词 $M_{\text{late}}^C \approx 1.0\% / 1.2\%$，净差 $T_{\text{late}} = 0.867 / 0.854$，交互项 $I_{\text{late}} = -0.237 / -0.311\text{ nats}$）；反过来，先做末层替换也消除了 $85\%\text{–}88\%$ 的 $\hat{u}_A - \hat{u}_C$ 消融效应（从 $0.268 / 0.363$ 降至 $0.033 / 0.056\text{ nats}$）。相反，中层窗口 `to16` 的替换效应在消融 $\hat{u}_A$ 后丝毫未减（$0.72\to 0.75$；$0.19\to 0.22\text{ nats}$；$M_{\text{mid}} = -3.8\% / -13.3\%$），满足预注册中介判据。**但在 `qwen25-7b-inst` 上中介明显偏弱**：末层窗口 `from24` 效应为 $0.142\ [0.127, 0.158]\text{ nats}$，消融 $\hat{u}_A$ 后仍余 $0.094\ [0.082, 0.106]\text{ nats}$，$M_{\text{late}} = 33.8\%\ [29.1\%, 38.5\%]$（$T_{\text{late}} = 0.330\ [0.282, 0.379]$，未达 $>0.5$ 判据；逐样本 $r=0.38, \rho=0.17$；中层 $M_{\text{mid}} = 0.0\%$）。

## 5. 讨论

### 5.1 结论是否支持猜想

**猜想在窄范围内以温和的量级得到支持，但远非主导干扰机制。** 一方面，本实验在零表面泄露（$A$ 从未出现）的严格条件下，完整串起了从局部预测形成到下游概率偏移的因果链：在两个 Llama 模型上，位置 $i$ 末 4 层的 KV cache 确实存储了未实现的“预测 $A$”方向（~87%–88% 被 $\hat{u}_A$ 中介），具内容特异性（可被 `RC` 重定向至 $A_{\text{alt}}$），并在基础模型与指令微调模型中复用相同的末层 KV 头（`L30·H6`、`L29·H2`）。

另一方面，**必须区分“高统计显著性”与“大机制量级”**。由于配对样本量达 627–684 条且配对差值的个体噪声小，两个 Llama 上 $0.27\text{–}0.36\text{ nats}$ 的 H3 效应即可产出 $p_{\text{Holm}} < 10^{-100}$，Qwen 上仅 $0.06\text{ nats}$ 的效应也达到 $p_{\text{Holm}} \approx 10^{-8}$。但回到实际尺度：在 `llama31-8b-inst` / `llama31-8b-base` 中，这条过时预测通道仅贡献 **$0.27 / 0.36\text{ nats}$**（相当于将 $p(A)$ 乘以约 $1.31\text{–}1.43$），仅占总行为偏移的 **$4.8\%\text{–}6.4\%$**；在 `qwen25-7b-inst` 中更是 $\le 0.14\text{ nats}$（$\le 3.6\%$）且仅部分被单维读出方向中介。在本实验的清晰上下文覆盖任务中，即便是全部偏差叠加，最终答案也几乎从未翻转（`SC` 下 $\mathrm{LD}>0$ 仅 $0.3\%\text{–}1.5\%$）。

### 5.2 机制解释

综合 F2–F11，总行为偏移 $\Delta_{\text{beh}}$ 可拆解为**三条层次分明的通路**：

1. **主语实体直传通路（占总偏移 $70\%\text{–}85\%$）**：由 `subj_keepi` 测得，主语词元携带的实体先验经由位置 $i$ 以外的路由（包括末位对主语跨度更高的注意力以及中间汇总 token）直接拉高 $A$ 的对数概率。这与 [The Intrusion Pathway](https://arxiv.org/abs/2611.07778) 和 [Attend First, Consolidate Later](https://aclanthology.org/2024.blackboxnlp-1.10/) 刻画的实体前传机制高度一致。
2. **位置 $i$ 的早中层非预测成分（占总偏移 $3.5\%\text{–}19.3\%$）**：发生在 $0\ldots L/2$ 层，显著早于 logit lens 浮现 $A$ 的层深，且完全不被 $\hat{u}_A$ 消融中介（$M_{\text{mid}}\le 0$）。在指令微调模型（`llama-inst` $0.72\text{ nats}$、`qwen` $0.77\text{ nats}$）中比基础模型（`llama-base` $0.19\text{ nats}$）大得多，推测其承载的是汇聚在句法关系词（如 `"is"`）上的实体/关系上下文特征，而非下一词词表预测。
3. **位置 $i$ 的末层过时预测通道（占总偏移 $4.8\%\text{–}6.4\%$，Qwen $\le 3.6\%$）**：发生在末 4 层，与 logit lens 预测 $A$ 同步出现，在两个 Llama 上约 $88\%$ 等价于 $\hat{u}_A$ 方向，且由相同的 `L30·H6`、`L29·H2` KV 头搬运。末位对位置 $i$ 的注意力量本身在 `SC` 与 `WC` 间没有变化，起决定作用的是该位置 KV 的**内容**。而一致对照 `WA → SA` 说明，当后文新记录直接写出 $A$ 时，该通道几乎冗余，不会带来可观的额外置信度增益。

### 5.3 对 prefill 优化的启示

回到[原始想法](../prefill_optimization.md)与[相关工作综述](../prefill_optimization_related_work.md)的出发点：**如果跳过前缀位置的深层计算，确实能够顺带移除末层过时局部预测通道，但这并不足以构成“前缀浅算”的有力论据。** 原因有三：第一，该通道清除掉的干扰量级太小（$0.27\text{–}0.36\text{ nats}$，不足以改变本任务下的答案排序）；第二，正如 F9 的 POP 冻结实验所揭示的，不加区分地冻结前缀残差会破坏同一位置及相邻后缀位置上承载的其他上下文聚合计算（冻结随机后缀位置反而使指令微调模型的 $\mathrm{LD}$ 恶化 $0.48\text{–}1.71\text{ nats}$），只有在 $l_0\ge 24$ 之后才不再伤及通用计算，但此时局部预测本身已经形成；第三，在一致情境下该通道虽然冗余、精度损失小，但在冲突情境下收益同样有限。因此，**[POP](https://aclanthology.org/2026.findings-acl.291/)、[SwiftKV](https://aclanthology.org/2025.emnlp-main.1306/)、[YOCO](https://papers.nips.cc/paper_files/paper/2024/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html) 与 [SPEED](https://arxiv.org/html/2605.06105v1) 等方案的首要合理性仍是 prefill 计算量与 KV 显存效率，而非“防幻觉”或“去干扰”。**

若要进一步检验该通道是否在真实应用中有实质错误影响，**下一步最值得做的实验**是将测试迁移到**高翻盘率（overt-error）体制**：例如更长且含多跳推理或分散证据的上下文、较弱/含糊的新证据（使基线 $\mathrm{LD}$ 贴近 $0$ 的决策边界），并在这一边界上对比原生模型与训练期即完成浅层前缀解耦的模型（如 SPEED/YOCO 类架构）的真实错误率差异，而非仅在单句清晰覆写中测量对数概率偏移。

## 6. 局限性

1. **未触及真实答错（overt-error）体制**。本任务新记录紧邻问题且表述明确，模型在 `SC` 下的 $\mathrm{LD}$ 深处负区间，答案翻转率 $\le 1.5\%$；尚无法确定 $0.27\text{–}0.36\text{ nats}$ 的推力在弱证据、长上下文或多步推理边界上能否转化为显著准确率变化。
2. **纯文本续写界面与单一模板**。全部实验采用无 chat template 的原始纯文本与单一主模板 T1（外加少量关系措辞微调），结果向启用系统提示词、对话格式及多样化句式（如真实 RAG 文档）的外推有待验证。
3. **干预以首 token $\mathrm{LD}$ 为主指标**。尽管行为实验的完整词指标 `fw_LD` 与首 token $\mathrm{LD}$ 高度一致，但全部因果干预仅评估首 token 对数概率差，未覆盖多 token 自由解码行为。
4. **虚构主语对照同时改变了实体语义**。`WC` 替换主语 $S \to S_{\text{weak}}$ 同时消除了局部预测与主语实体先验，导致 H1/H2 无法单独分离两者，必须依赖 H3 与析因中介分析进行界定。
5. **解嵌入方向只是 logit-lens 一阶读出近似**。$\hat{u}_A$ 仅捕捉与最终解嵌入基对齐的一维预测成分，无法捕获早中层尚未旋转至词表基、或分布于多维子空间中的预测表征；这既可能解释为何中层效应未被中介，也可能是 Qwen2.5 末层仅呈部分中介（$33.8\%$）的原因之一。
6. **模型规模、家族覆盖与筛选选择效应**。实验限于三个 7B–8B 稠密模型，且按模型自身 top-1 且 $p_i(A)\ge 0.30$ 筛选强先验事实（且 `currency`、`object_color` 在 Llama 中近乎被滤空）；结论在更大规模模型、MoE 或推理强化模型，以及开放文本弱预期位置上的普适性仍需后续检验。

## 7. 复现方式

所有代码、数据与环境说明见 [README.md](README.md) 与 [RUN_NOTES.md](results/RUN_NOTES.md)。主实验与中介实验均在 GPU 服务器（单张 NVIDIA RTX 5090 32 GB，`/root/miniconda3/bin/python`，`torch 2.7.0+cu128`、`transformers 4.57.6`）的 `/root/autodl-tmp/upred/code` 目录执行；主实验三个模型使用完全相同的代码哈希 `7f0178511175681e`，中介实验为 `3be7a99709143811`。

```bash
# 1. 服务器端：三模型完整主实验（约 50.7 min，含预实验；主跑 12.7 + 17.0 + 17.9 min）
# 模型路径见 code/upred/model_io.py：
#   llama31-8b-inst -> /root/autodl-tmp/models/Llama-3.1-8B-Instruct
#   qwen25-7b-inst  -> /root/autodl-tmp/models/Qwen2.5-7B-Instruct
#   llama31-8b-base -> /root/models_base/Llama-3.1-8B
cd /root/autodl-tmp/upred/code
python run_model.py --model qwen25-7b-inst  --n_items 900 --out ../results/qwen25-7b-inst  --time_budget_min 25
python run_model.py --model llama31-8b-inst --n_items 900 --out ../results/llama31-8b-inst --time_budget_min 30
python run_model.py --model llama31-8b-base --n_items 900 --out ../results/llama31-8b-base --time_budget_min 30

# 2. 服务器端：析因中介补充实验（共 8.9 min：4.7 + 2.4 + 1.8 min）
python run_mediation.py --model llama31-8b-inst --results ../results
python run_mediation.py --model qwen25-7b-inst  --results ../results
python run_mediation.py --model llama31-8b-base --results ../results

# 3. 独立 CPU fp32 数值复核（每模型前 20 条样本，建议在 ≥100 GB 可用内存下运行）
python -m analysis.verify_numerics --results ../results --model_tag llama31-8b-inst \
  --model_path /root/autodl-tmp/models/Llama-3.1-8B-Instruct --n_items 20 --threads 64
python -m analysis.verify_numerics --results ../results --model_tag llama31-8b-base \
  --model_path /root/models_base/Llama-3.1-8B --n_items 20 --threads 64
python -m analysis.verify_numerics --results ../results --model_tag qwen25-7b-inst \
  --model_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct --n_items 20 --threads 64

# 4. 统计汇总与假设检验（生成 results/summary/*.csv 与 hypothesis_tests.json）
cd unrealized_prediction/code
python -m analysis.stats --results ../results --out ../results/summary

# 5. 生成全部图表 F1–F11（写入 figures/F*_*.png 与 figures/FIGURES.md）
cd unrealized_prediction
python code/make_figures.py
```

**GPU 总耗时**：主实验含预实验与排查共约 **50.7 分钟**，中介补充实验共 **8.9 分钟**，累计 **59.6 分钟**（控制在 120 分钟总预算的一半以内）。相关规范与原始记录详见 [SPEC.md](SPEC.md)、[MATH.md](MATH.md)、[RUN_NOTES.md](results/RUN_NOTES.md) 与 [FIGURES.md](figures/FIGURES.md)。
