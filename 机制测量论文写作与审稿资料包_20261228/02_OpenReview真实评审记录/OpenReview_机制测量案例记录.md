# OpenReview 真实评审记录：4 个机制／测量录用案例 + 1 个在审回应 + 1 个拒稿警示

2026-12-28 查 OpenReview 公共检索接口（`api2.openreview.net/notes/search`）所得；逐条评分、评审原话见各案例。**评审正文只在检索接口返回时抄录；没拿到的写“未取到”，不补写。**
使用方式：把每个案例的“攻击清单”当作自己稿子的预审问题；“一句话教训”写进写作清单。

---

## 0 评分总表

| 案例 | venue | 评审数 | 评分 | 其他分项 | 结论 |
|---|---|---:|---|---|---|
| A. LLMs Get Lost In Multi-Turn Conversation | ICLR 2026 **Oral** | 4 | 8 / 10 / 8 / 6 | soundness 3/4/4/2；confidence 3/5/4/4 | 录用（Oral） |
| B. Attention Sinks Induce Gradient Sinks | NeurIPS 2026 **poster** | 3 | 5 / 4 / 5 | quality 4/3/3；originality 4/3/3；significance 3/3/3；confidence 4/3/4 | Accept (poster) |
| C. Towards Understanding Massive Activations in Attention Sink Mechanism | ICML 2026 **regular** | 4 | overall 4 / 4 / 4 / 5 | soundness 3/2/3/3；confidence 3/4/2/2 | Accept (regular) |
| D. Attention Sinks in VLMs Are Borrowed, Not Seen | ICLR 2027 在审 | 3 | 3 / 3 / 2（confidence 2/2/3） | Meta Review：rebuttal 后 AC 认为已回应 | 在审（非录用证据） |
| E. Query-Agnostic Visual KV Compression at Matched Memory Budgets | ICLR 2027 在审 | — | — | Meta Review：**建议 reject** | 警示 |
| F. Periodic Weak Spots | ICLR 2027 在审 | 评审正文未取到 | — | 官方回应可见（reviewer mLo1、utTm 提问） | 现象/机制范文 |

NeurIPS 的 `rating` 为 1–6 制、ICML 的 `overall_recommendation` 为 1–6 制、ICLR 为 1–10 制，跨会不能直接比。

---

## A. LLMs Get Lost In Multi-Turn Conversation（ICLR 2026 Oral；forum `VKGTGGcwl6`；arXiv:2505.06120）

**论文类型**：纯测量 + 概念分解。没有算法，没有 SOTA 表。

### 四条评审

| 评审 | rating | soundness | confidence | 主评/主攻 |
|---|---:|---:|---:|---|
| 5aNr62pcAo | 8 | 3 | 3 | 夸 “Novel Decomposition of Performance into Aptitude and Reliability”；攻“全是合成模拟，真实对话未见此碎片化” |
| FzoUKtbhUA | 10 | 4 | 5 | 夸 “very clean experimental protocol”“15 models”“很好的图表与 6 节给多类利益相关者的建议”；攻“根因埋在附录”“loss-of-middle-turns 不令人信服” |
| ilBMdf4Q2U | 8 | 4 | 4 | 夸 “key insight, pinpointing consistency, not capability”；攻“用户模拟太简化”“只测分析型任务” |
| er53KlGBlQ | 6 | 2 | 4 | 夸“重要且未被充分探索”“框架定义清楚”；攻“答案抽取/打分不清”“提前答对怎么算”“sharding 不真实” |

### 攻击清单（可直接搬到我们的预审）

1. **外部效度**：合成模拟能否代表真实分布？（我们的对应：新 96 文档是同一公开分片的另一个父源，不是“真实部署”；要写清“单文件单问”是该现象的最小可控设定。）
2. **机制/根因放附录**：审稿人说 “It’s a pity the root causes … are buried in the appendix.”（我们的 α/m 分区必须放主文。）
3. **评测口径歧义**：答案抽取、早期正确如何计分。（我们的口径：单文件单问、视觉塔在读取进程移除、按父文档配对；必须写清。）
4. **“不真实”**：sharding 是人工的。（我们的“冻结位置后换来源”同样是受控操纵，要承认并说明为什么这是因果所需的。）
5. **泛化**：只测分析型任务 / 6 任务。（我们只测 DocVQA / ChartQA 两类；要写。）

### 一句话教训

**测量文能拿 Oral，靠的是：一个干净可复现的操纵环境 + 15 模型 200k 对话的规模 + 把总分分解成两个命名成分 + 给多类人的建议。** 它的“结果表”就是测量本身，没有一家 SOTA 被击败。

---

## B. Attention Sinks Induce Gradient Sinks（NeurIPS 2026 poster；forum `c49EUKrp1G`；arXiv:2603.17771）

**论文类型**：机制 + 理论 + 因果干预。**录用理由（Meta Review 原话）**：“This interpretation predicts that attenuating sink-induced gradients should weaken massive activations, and the authors test that prediction with V-scale…”——即“预测 → 干预 → 验证”被完整认出。

### 三条评审

| 评审 | rating | quality | originality | significance | confidence | 主评/主攻 |
|---|---:|---:|---:|---:|---:|---|
| LxAf6fjHNz | 5 | 4 | 4 | 3 | 4 | “Notation is clear”“Theorems concise”“The authors do not overclaim their intervention to provide superior language modelling per-se”；**未指出重大方法/实验弱点** |
| hnhPcnthY3 | 4 | 3 | 3 | 3 | 3 | 夸设置现实（Pre-norm、RoPE、十亿级模型）；攻“V-scale 是不是 solution asking for a problem”——基线架构已能调控梯度，干预是否必要 |
| S5jimm6DxK | 5 | 3 | 3 | 3 | 4 | “story quite compelling”；夸“empirical + mathematical + causal intervention”三位一体；攻“图少”“V-scale 的因果干预逻辑略瑕” |

### 攻击清单

1. **干预有没有必要**：若基线已会自我调节，你的 V-scale 价值是什么？——回答方式是“它是检验假设的工具 + 在量化/NIAH 有次要价值”，而不是“我们更强”。
2. **过度声称**：评审专门夸了 “do not overclaim”。反向说：**claim 每多一句“we outperform”，这一条就不成立。**
3. **因果逻辑链是否闭合**：V-scale 同时改了值尺度，审稿人问“这算不算只改了一个变量”。
4. **配图/可视化不足**、量化收益放附录——形式问题也会被打。

### 一句话教训

**机制文的干预可以是“一个可证伪的阀门”，不必是 SOTA；但你必须把它写成“预测的检验”，并且明确说“不声称语言建模更好”。**

---

## C. Towards Understanding Massive Activations in Attention Sink Mechanism（ICML 2026 regular；forum `rvCehcts1v`）

**论文类型**：机制（理论 + 干预）。**审稿人原话概括结构**：“well structured: motivating experiments → theory → intervention analysis → implications for KV biases/gating/normalization”。

### 四条评审

| 评审 | overall | soundness | confidence | 主评/主攻 |
|---|---:|---:|---:|---|
| hx4VhPxIK5 | 4 | 3 | 3 | 夸“timely”“theoretical analysis + empirical intervention”；攻证据的泛化（模型规模/架构/训练设置） |
| cKUz8tOXEX | 4 | 2 | 4 | 夸 Theorem 5.1 把 Jacobian 上界拆成三块可解释项、并用它解释多个观察；攻“没有直接的 mixing 指标”“定理常数没在真实模型上量”“h=0 不能区分 q/k/v 哪一路” |
| owsKzv9UtV | 4 | 3 | 2 | 夸“clear, targeted interventions（zero top-k、scale sink hidden、zero sink V）”；夸结构；攻“过度依赖 BOS”“更深层的无效放附录” |
| FjfwSMSdRx | 5 | 3 | 2 | 夸理论严谨、intervention 隔离归一化作用；攻“只盯 BOS”“图注太简”“更深的讨论放附录” |

### 攻击清单

1. **泛化**：只在一个规模/几个模型上成立？
2. **直接指标缺失**：理论量（Jacobian 块）没有在真模型上直接测。
3. **干预不唯一**：把 h=0 改掉不能分辨是 q、k 还是 v 在起作用。
4. **过度依赖单 token（BOS）**：我们的对应是“过度依赖 4 个 Gemma 检查点”。
5. **重要讨论放附录**：审稿人两次提“deeper layers 的讨论应进主文”。

### 一句话教训

**机制文必须做“多项收敛证据”**：一个理论 + 一组干预 + 一组复现；而且**主文要报自己的不唯一性**（作者主动写了 “v=0 结果不唯一诊断”，评审仍追问，但没因此拒）。

---

## D. Attention Sinks in VLMs Are Borrowed, Not Seen（ICLR 2027 在审；forum `My2EDuC1YH`；arXiv:2610.15855）

**论文类型**：机制发现 + 轻量方法。**初评只有 3/3/2**，靠 rebuttal 大幅补控制与统计；Meta Review 倾向接受但把条件写得很硬。**这是机制文投稿的现实门槛样本。**

### Meta Review 记录的初评与攻点

- 初评：ratings **3, 3, 2**（confidence 2, 2, 3）。
- 初评主要关切（Meta Review 原话归纳）：missing controls、baselines、computational cost、statistical support。
- 审稿人 nUTz（2 分）保留的两点：(i) **增益主要来自 re-look 而不是 sink 清理**；(ii) **模型依赖**。
- 审稿人 LeWA（3 分）在 rebuttal 后确认大部分问题已解决；AC 认为作者后续回应“adequately resolves both”。

### Rebuttal 里补的东西（原话数字）

- **控制**：crop 与 trigger 的对照——cleaned attention window 优于 random window 与 full-image re-insertion；entropy trigger 与 always-trigger 持平但 pass 更少。
- **基线**：对比 ViCrop 与 ZoomEye——“outperforming both on 3 of 4 settings with a single forward pass plus crop block versus 2–129 passes”。
- **规模**：把因果干预扩到 **100 images × 6 layers × 3 models**（含 Mistral 系 Pixtral-12B）；单规则在 7 个模型上重跑（4 个有 sink、3 个无 sink），精度变化至多 .02。
- **统计**：95% bootstrap CI、多 seed、Benjamini-Hochberg / Holm 校正。
- **工程**：FlashAttention 兼容性（仅 prefill）；端到端开销 **−19% 到 +15% wall time、+0.7–3.3 GB peak VRAM**。
- **范围措辞**：Meta Review 明确要求把 controls / stats / scope 写进 camera-ready，并强调 title/abstract 的 scope 措辞。

### 对我们的直接映射

| 他们被问的 | 我们会怎么被问 | 我们现有的答案 |
|---|---|---|
| 增益来自 re-look 不是 sink 清理 | 增益来自“结构先验”还是选位器（DivPrune）？ | 固定 DivPrune 仍 +37.09–49.59；24 格 ≥45.96；等覆盖/轮换控制 |
| 模型依赖 | 只有 Gemma 3n/4 两条近亲 | ✔ 自报；LCKV 纯文本反例；六模型全局层预判放附录 |
| 计算开销 | 有没有加速/显存收益 | 自报“无吞吐结论，投影重算是强对手” |
| 统计支持 | 区间是否跨零/是否多重校正 | 50,000 次配对重抽 + 11/15 项调整；主动写 79.84 vs 79.80 跨零 |
| 范围措辞 | title/abstract 是否过宽 | 题目带 “Shared-KV Vision–Language Models”；摘要带 3 个限定词 |

### 一句话教训

**机制文初审被打到 3/3/2 很正常；“控制 + 基线 + 统计 + 范围措辞”四项补齐，AC 才可能翻。** 这四项目前我们在 R7 里都已有材料，缺的是“以审稿人会逐条查的形式写出来”。

---

## E. 警示案例：Query-Agnostic Visual KV Compression at Matched Memory Budgets（ICLR 2027 在审；forum `H32vOZB00e`）

**论文类型**：公平比较 / 测量稿（“在相同内存分配下系统比较 query-agnostic 视觉 KV 压缩”），与我们的“问题未知的视觉 KV”最同题。**Meta Review 原话（建议 reject）：**

> "The paper addresses a relevant problem in query-agnostic visual KV cache compression, and the matched-memory evaluation and negative results provide some useful insights. **However, several important query-agnostic compression baselines are missing, the merging baseline is relatively weak, and most comparisons lack statistical significance.** The reviewers also raise concerns about quantization configurations, memory accounting, and the limited practical speedup attributable to compression rather than prefix reuse. … Unfortunately, the authors did not provide a rebuttal to address these issues. **I recommend rejection** and encourage the authors to strengthen the baseline comparisons."

**教训（四条，逐条对照我们）**

1. **“公平比较”也要有强基线**：若只比弱合并基线，会被说“基线太弱”。→ 我们必须把 DivPrune、TailKeep、BatonKV、逐源平分、前一份全局源、全局均分、从深到浅、12 页读者/整份校准全放同一张表。
2. **多数比较缺统计显著性**：→ 我们的每个差都带 50,000 次配对重抽区间与 11/15 项校正；把“跨零的差”明确写成打平。
3. **量化/内存核算被质疑**：→ 我们的报告必须写清“逐字节等费、文件大小 1,032,552–3,383,792 B、12 页固定、投影重算成本”，并承认 4,992 文件共 12.06 GB 只是审计总量不是部署内存。
4. **实际加速有限**：→ 不写加速主张；把“为什么现在没有速度结论”写进 Limitations。
5. **没写 rebuttal**：→ 投出去就要准备逐条回。

**结论**：测量类论文被拒的常见原因不是“没有方法”，而是**基线不全、显著性缺失、核算不清**。这三项恰好是我们过去几轮里做得最重的地方；写的时候要把它们放在主文，不是放附录。

---

## F. Periodic Weak Spots（ICLR 2027 在审；forum `2dhoYgHiC2`；arXiv:2609.36322）

**论文类型**：现象发现 + 受控预训练复现 + KV-head knockout + toy theory + 评测协议。截至 2026-12-28 的检索只返回投稿与 3 条官方回应（未返回评审正文），但官方回应本身极有写作参考价值。

### 官方回应暴露的评审要求（每个机制文都会遇到）

1. **“只有目标相位变了才算”**：reviewer mLo1 要求做 In-sequence Padding（目标位置分布各相位相同、query 位置与长度固定）。作者补做：DeepSeek V4-Flash-Base 仍有 28.9 pp、V4-Pro-Base 20.7 pp 的相位差。
2. **“换一个模型还在吗”**：作者补 GLM-5.3-Flash（其稀疏注意力 indexer 按 4 token 分块压 key）：22.7 pp、周期 4、最弱相位在边界前（phase 3）。
3. **“能不能给一个部分补救”**：作者补“跨层移动压缩边界”。
4. **“knockout 有没有身份/随机对照”“能不能把压缩记忆和局部记忆分开”**：作者补 identity 与 matched-random 对照，并用 open-tail 变体把局部记忆缩到最小（相位差仍 −32.0 / −46.6 pp）。
5. **“没有稀疏性现象还在吗”**：作者说受控 0.6B 模型不用 top-k，仍出现 phase sensitivity；full-attention 基线都没有。
6. **“把已考虑的变量列表放主文”**：作者给出 11 行变量表（compression、window/stride、compression operator、KV heads、位置编码、局部窗口、top-k、跨层边界、padding、seed、model）。
7. **“要不要给 phase-resolved 评测协议 / 训练期修法”**：作者承诺在下一回应给协议，标题只写 “a training-time fix (Question 1)”。

### 一句话教训

**现象文的每一个攻击都指向同一件事：“是不是测量 artifact？”** 回应方式不是辩解，而是“再做一组把替代解释掐死的实验”（固定相位分布、换模型、消掉稀疏、缩掉局部记忆、加随机对照），并把变量清单放主文。

---

## G. 没上 OpenReview 的最近邻（只记事实，供 Related Work 用）

- **Who Should Score the Cache? Mid-Depth Layers Are the Best Judges of KV-Cache Eviction**（arXiv:2611.02230；摘要自述 21 模型、18 个 per-layer；结论 “on larger models the default is already close to the best mid-depth layer”）。本篇没有查到 venue，**不是评审证据**；但它把“共享缓存时谁打分”与“writer vs mid-depth reader”讲出来了，是我们在 Related Work 必须正面处理、且不能声称“首次区分写者与读者”的原因。
- **A Single Layer to Explain Them All**（ICML 2026 regular，`qAqp0k2SBP`）、**The risk of KV cache compression**（NeurIPS 2026 poster，`IxNf37GZip`）、**The Pitfalls of KV Cache Compression**（ACL 2026，`dxlErcp6fA`）：检索到提交/评审字段但不含逐条评审正文，因此只作为体例样本（见 `02_样本档案`），不作为评分证据。

---

## H. 交叉对照：我们会被问什么（把 A–F 的攻击清单合并）

| # | 审稿问题 | 来源案例 | 我们 R7 的答案 | 状态 |
|---|---|---|---|---|
| 1 | 这是不是测量 artifact？ | F、A | 同字节、同排序、同位置覆盖、视觉塔移除、逐文件校验 | 有 |
| 2 | 是不是选位器太弱？ | E、B | 六种强选位 × 四模型 24 格最小 45.96；固定 DivPrune 仍 +37.09–49.59 | 有 |
| 3 | 是不是“最后一层/写者自身/读者数量”？ | D、C | 单读者恢复、局部共享交换 +0.48、等覆盖；逐条排除 | 有 |
| 4 | 机制是不是相关性？ | B、C | 单读者恢复 + α/m 分区 + 错开配对 | 有 |
| 5 | 强基线打平了怎么说？ | G、B | 自报 79.84 vs 79.80；价值是免校准；不写 SOTA | 有 |
| 6 | 泛化到别的家族？ | C、D、F | 只有 Gemma 3n/4；LCKV 纯文本反例；六模型全局层预判 | 弱（自报） |
| 7 | 统计支持？ | D、E | 50,000 次配对重抽、按父文档、11/15 项校正 | 有 |
| 8 | 计算开销/加速？ | D、E | 无速度结论；投影重算是强对手 | 自报边界 |
| 9 | 根因/重要讨论是否在附录？ | A、C | 把 α/m、单读者、强对照全部放主文 | 写作时保证 |
| 10 | 真实部署/多问？ | A | 单文件单问主口径；同图多问列为下一步 | 缺口（见骨架 §6） |
| 11 | 口径是否混用？ | E | 新 96 / 旧 384 分开；单条 / 批量分开；R5/R7 文件分开 | 有（写作时写清） |
| 12 | 有没有过度声称？ | B | 列 “What we do not claim” | 写作时加 |

**读法**：12 个问题里 9 个我们已有直接材料；**第 6（家族泛化）与第 10（同图多问）是真正的缺口**，第 8 是诚实的边界。把 9 个有的写进主文、2 个缺口写进下一步与 Limitations、1 个写进 “don’t claim”，就是一份“审稿人查得到答案”的稿子。