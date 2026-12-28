# 样本档案：11 篇机制／测量／诊断论文的 venue、摘要与主文骨架

2026-12-28。这个文件只回答三件事：**它们靠什么在什么会议站住、摘要第一句是谁、主文按什么顺序排节。**
所有 venue／录用状态来自 OpenReview 公共 API 与 arXiv 元数据（2026-12-28 查询）；评分只抄录检索到的 review note；没检索到评审正文的，不补写。

---

## 0 总表

| # | 论文 | venue / 状态 | 类型 | 评审证据 | 一句话骨架 |
|---|---|---|---|---|---|
| 1 | **LLMs Get Lost In Multi-Turn Conversation** | ICLR 2026 Oral | 测量 + 分解 | 4 条，rating 8/10/8/6 | 造一个可复现的测量环境 → 大范围测 → 把掉分分解成 aptitude / reliability → 给四类人含义 |
| 2 | **Attention Sinks Induce Gradient Sinks** | NeurIPS 2026 poster | 机制 + 理论 + 干预 | 3 条，rating 5/4/5 | 观察 → 理论 → 用可证伪的干预（V-scale）验证 |
| 3 | **Towards Understanding Massive Activations in Attention Sink Mechanism** | ICML 2026 regular | 机制（理论 + 干预） | 4 条，推荐 4/4/4/5 |  motivate → 理论 → 干预 → 对 KV bias／gating／norm 的含义 |
| 4 | **A Single Layer to Explain Them All** | ICML 2026 regular | 机制 + 轻量方法 | 未取到评审正文 | 找到 ME Layer → 拆 RMSNorm/FFN 成因 → 一个缓解方法 → 对 attention sink 的新解释 |
| 5 | **The risk of KV cache compression** | NeurIPS 2026 poster | 理论 + 算法 | 未取到评审正文 | 把问题形式化 → minimax 上下界 → 设计原则 → 一个算法实例 |
| 6 | **The Pitfalls of KV Cache Compression** | ACL 2026 main | 经验诊断 + 简单修法 | 未取到评审正文 | 发现被平均分掩盖的失效 → 系统刻画 → 案例（prompt leakage）→ 轻量修法（fair eviction） |
| 7 | **Periodic Weak Spots** | ICLR 2027 在审（Submission） | 纯现象 + 机制 + 理论 | 在审（有官方回应） | 真实模型现象 → 受控重训复现 → 因果干预 → 玩具理论 → 评测协议含义 |
| 8 | **Attention Sinks in VLMs Are Borrowed, Not Seen** | ICLR 2027 在审（Submission） | 机制 + 轻量方法 | Meta Review：初评 3/3/2，rebuttal 大幅补控制 | 定义 → 找来源 → 检测器 → 移除不变 → 方法（re-look） |
| 9 | **Who Should Score the Cache?** | arXiv 2611.02230（预印本） | 分析 + 方法 | 未上会 | 问一个没人问的变量“哪一层来打分” → 21 模型深度曲线 → 机制模型 → 共享缓存的特例 → 实践建议 |
| 10 | **Interpretability in the Wild（IOI circuit）** | ICLR 2023 | 经典机制 | 未取正文 | 找电路 → 逐头归因 → 三项定量验证（完整／最小／基线） |
| 11 | **Massive Activations in LLMs** | COLM 2024 | 现象 + 机制 | 未取正文 | 定义现象 → 哪层／哪维／与 outlier 的区别 → 作用（偏置）→ 对注意力影响 → ViT 也成立 |

补充一个**反面教材**：ICLR 2027 在审的 **Query-Agnostic Visual KV Compression at Matched Memory Budgets**（与我们最近邻的“公平比较／测量”稿），Meta Review 建议拒稿，理由是没有补齐关键 query-agnostic 基线、合并基线弱、多数比较缺统计显著性。说明**测量／公平比较类论文的基线与统计门槛一点都不低**。

---

## 1 LLMs Get Lost In Multi-Turn Conversation

- **venue**：ICLR 2026 Oral（OpenReview `VKGTGGcwl6`，arXiv:2505.06120）。
- **类型**：纯测量 + 概念分解；没有提出新算法。
- **摘要骨架**：多轮对话是真实交互方式（场景）→ 但评测几乎都是单轮 fully-specified → 我们做大规范模拟：把单轮指令切成 shards 逐轮揭示 → 平均掉 39%（单轮 90% → 多轮 65% 左右）→ 把退化分解为 aptitude 小降、unreliability 大增 → 我们称之为 *lost in conversation* 现象 → 归因到 prematurely answer、assume、over-rely 等行为。
- **主文节**（PDF 书签）：
  1. Introduction
  2. Background and Related Work
  3. Simulating Underspecified, Multi-Turn Conversation（Sharding Process；Simulating Sharded Conversations；Simulation Types）
  4. Task and Metric Selection（Task Selection；Metric Selection）
  5. Simulation Scale and Parameters
  6. Results（Average Performance Findings；Aptitude vs. Reliability Analysis；Gradual Sharding Experiment）
  7. Implications（System/Agent Builders；LLM Builders；NLP Practitioners；Users）
  8. Conclusion；9. Limitations
- **可学**：① 把“测量工具”抬成方法节（第 3–5 节不是实验，而是 instrument）；② 先给总分再分解成两个可命名的成分；③ 最后一节按利益相关者写“所以呢”；④ 200k 模拟对话、15 模型、6 任务的规模就是它的“证据强度”。
- **评审看到**：审稿人最强的正评是 “Novel Decomposition of Performance into Aptitude and Reliability” 和 “clean experimental protocol”；最强的攻击是“合成模拟能否代表真实对话”（外部效度）。这一攻一防就是这类论文的命门。

## 2 Attention Sinks Induce Gradient Sinks

- **venue**：NeurIPS 2026 poster（OpenReview `c49EUKrp1G`，arXiv:2603.17771）。
- **类型**：机制 + 理论 + 因果干预。没有把“刷 SOTA”当目标。
- **摘要骨架**：attention sink 与 massive activations 是反复出现的伴生现象；前人从 forward pass 解释；我们从 backward pass 看 → 有因果掩码时 attention sink 会产生梯度集中（命名 *gradient sinks*）→ RMSNorm Jacobian 让 massive activations 成为梯度压力的调节器 → **可证伪预测**：削弱 sink 诱导梯度应削弱 massive activations → 用 V-scale（值路径梯度阀）验证；sink 保留、MA 被抑制。
- **主文节**：
  1. Introduction
  2. Setup
  3. Empirical Evidence（From attention sinks to gradient sinks；Massive activations align with gradient reshaping）
  4. Theoretical Mechanism（Attention weights route gradients backward；Sink statistics control localized gradient pressure；RMSNorm turns activation scale into gradient regulation）
  5. Mechanistic Intervention and Validation（V-scale: a value-path gradient valve；Experiments）
  6. Conclusion；Related work；附录
- **贡献列表原样**（三段粗体标签）：
  - **Gradient sinks.** “We identify gradient sinks as a backward-pass counterpart of attention sinks…”
  - **Mechanism.** “We provide an empirical and theoretical account of massive activations as adaptive regulators…”
  - **Intervention.** “We propose V-scale, a value-path gradient valve that attenuates sink-induced gradients…”
- **可学**：“观察 → 理论 → 预测 → 干预 → 验证”的五段式；贡献栏用“现象名／机制／干预”三个标签；审稿人明确说“作者没有过度声称自己的干预更强的语言建模能力”（不 overclaim）。
- **评审看到**：3 条 review 给 5/4/5；攻点是“V-scale 是不是 solution in search of a problem”、“量化收益的验证被放到附录”、“个别设置退化”。支撑点是 notation 清楚、理论—干预咬合紧。

## 3 Towards Understanding Massive Activations in Attention Sink Mechanism

- **venue**：ICML 2026 regular（OpenReview `rvCehcts1v`）。
- **类型**：机制（理论 + 干预），主问题“两个现象的关系究竟是什么”。
- **摘要骨架**：attention sinks 与 massive activations 共同出现但关系不明 → 我们重新审“MA 是 sink 的主因”的主流观点 → 理论 + 经验：两者共同防止自注意力里过度的 token mixing（sink 抑制非 sink 之间；MA 抑制 sink 与非 sink 之间）；理论解释 KV-bias、gating、norm 为何能去 MA 保 sink → 干预发现 value vector 移除可恢复 sink。
- **主文节**（评审概述 + 摘要）：motivating experiments → 理论（Theorem 5.1 的 Jacobian 上界分解）→ 干预分析（zero top-k、scale sink hidden、zero sink V）→ 对 KV biases／gating／normalization 的含义。
- **可学**：它的理论是一个“上界分解”，然后逐项和可测现象对齐；审稿人夸 “well structured: motivating experiments → theory → intervention analysis → implications”。同一批审稿人仍攻“泛化到不同模型规模／架构”“常数没有实测”“不是唯一诊断”。所以机制文也必须做到**多项收敛证据**，不能只有一条。

## 4 A Single Layer to Explain Them All

- **venue**：ICML 2026 regular（OpenReview `qAqp0k2SBP`，arXiv:2605.08504）。
- **类型**：机制 + 轻量缓解方法。
- **摘要骨架**：研究 massive activations 的来源 → 发现跨模型族稳定的 **Massive Emergence Layer（ME Layer）**，MA 从这里出现并沿 residual 传播 → 在 ME Layer 内 RMSNorm 与 FFN 参数共同造成 MA → 提出一个简单方法降低 MA token 的“刚性” → 在 instruction following／math 上稳定提升，并解释对 attention sinks 的启示。
- **主文节**（据摘要与贡献；PDF 未带书签）：引入 ME Layer（定位）→ 拆成因（RMSNorm + FFN）→ 发现 MA token 跨层几乎不变 → 方法（放松方向刚性）→ 多模型任务结果 → attention sink 视角。
- **贡献列表原样**（4 条 bullet）：① 找到 ME Layer 与 residual 传播；② 拆 RMSNorm/FFN 成因与跨输入一致性；③ 方法缓解方向刚性、多族多任务提升；④ 给 attention sink 一个新解释。
- **可学**：机制发现后面接一个“简单、有预测依据”的改动，可以同时是“贡献”和“验证”；**命名一个具体对象**（ME Layer）比“我们分析了 massive activations”更有记忆点。

## 5 The risk of KV cache compression

- **venue**：NeurIPS 2026 poster（OpenReview `IxNf37GZip`，arXiv:2607.01520，v2 注释 “Accepted at NeurIPS 2026”）。
- **类型**：理论（minimax 风险）+ 算法实例；属于“理论驱动的分析文”。
- **摘要骨架**：KV cache compression 被经验驱动 → 理论上只知道 worst-case 不可能 → 我们刻画 minimax risk 与 intrinsic compressibility 的关系 → 结论：一旦 attention 能精确检索单 token，query-agnostic 压缩无法一致优于随机采样，除非利用未来 query 信息（不管缓存多冗余）→ 得到因果掩码下的设计原则 → 实例化一个算法。
- **主文节**：
  1. Introduction；2. Related work；3. Problem setup（KV compression as sparse approximation of a probability measure；Capturing the intrinsic compressibility；Characterizing achievable error）
  4. Minimax rates for KV compression（reduces to sparse balancing；bounds；compressors cannot beat the spectral barrier）
  5. Efficient KV compression algorithms with minimax-optimal risk；6. Experiments；7. Conclusion；附录（长证明）
- **可学**：**理论文也有一条“所以呢”**——设计原则 + 算法实例 + 实验；如果只交定理没有实例，它就不会是现在这个写法。
- **对我们的提示**：R7 的 §5 供给公式 \(k=[B-m(P-Gb)-Nb]/[(G-1)b]\) 可以写成这种“先算清一个量，再解释不同模型为何不同”的节，但不要把它抬成定理主线。

## 6 The Pitfalls of KV Cache Compression

- **venue**：ACL 2026 main（OpenReview `dxlErcp6fA`，arXiv comment: “In Proceedings of … ACL 2026”）。
- **类型**：经验诊断 + 简单修法（fair eviction）。
- **摘要骨架**：KV 压缩号称“显著吞吐收益、几乎不掉分”→ 我们在 multi-instruction prompt 下发现掉分并不均匀：某些 instruction 快速退化、被模型静默忽略（“selective amnesia”）→ 系统评估 5 个压缩方法 × 2 模型（IFEval）→ 以 system prompt leakage 为具体案例 → 指出 compression method、instruction order、eviction bias 三因子 → 提出 fair eviction 做缓解。
- **主文节**：
  1. Introduction
  2. KV Cache Compression（Preliminaries；KV Eviction Policies；Offline vs Online Compression）
  3. The Two Facets of Degradation in Compression
  4. A Case Study on System Prompt Leakage
  5. Towards Eviction Policies that...（Better Capture Semantics；More Fairly Evict Entries）
  6. Evaluating Fair and Whitelist Eviction
  7. Conclusion；8. Limitations；9. Ethical Considerations；附录
- **贡献原样**：(1) 识别并刻画 multi-instruction 下的 failure modes 与 prompt leakage；(2) 说明 method / order / eviction bias 三因子的影响；(3) 提出 fair eviction 并证明高压缩比下恢复 instruction-following。
- **可学**：诊断文也可以有一个**具体的“受害场景”案例**（system prompt leakage）——它把抽象指标变成读者能代入的后果。我们的对应案例是 Gemma 4 E2B 的 source 14（写者 2.25 vs 读者 63.59；等费交换 85.07→17.91）。

## 7 Periodic Weak Spots

- **venue**：ICLR 2027 在审（OpenReview `2dhoYgHiC2`，arXiv:2609.36322）。**不是已录用样本**，但它是与我们最同构的“纯机制”范文，且在你桌面参考文献里。
- **类型**：现象发现 → 受控复现 → 因果干预 → 玩具理论 → 方法论结论。
- **摘要骨架**（4 步）：
  1. 给现象命名：*phase sensitivity*——“the same information can be easy to retrieve at one phase and difficult at another”；
  2. 量级 + 被掩盖的东西：“up to 40 percentage points … average benchmark scores can conceal”；
  3. 证据分层：受控预训练复现 → KV-head knockout 的 *phase specialization* → idealized retrieval model 的梯度流解释；
  4. 收在“以后怎么测”：评测分块压缩必须跨 phase 测。
- **主文节**：
  1. Introduction
  2. Stride-Periodic Behavior in DeepSeek-V4 and DeepSeek-V4.1（A Periodically Flipping Code-Completion Example；Measuring Phase Sensitivity in Retrieval）
  3. Controlled Pretraining Studies（A Family of KV Compression Kernels；Phase Sensitivity across the Kernel Family）
  4. Phase Specialization（Probing … KV-Head Knockouts；A Case Study of Emerging Gate Preferences）
  5. Theory: Emergence of Phase Specialization in Compression（Concentration in Optimal Solutions；Static Concentration under Gradient Flow）
  6. Related Works；7. Conclusion and Discussion；附录
- **可学**：它是**完整模板**：现象（真实模型里的一个翻转例子）→ 测量 → 自己训小模型复现 → knockout 找机制 → toy theory → 结论只落在 “measure across phases”。没有一处写“我们比 SOTA 高”。审稿回应也只补机制与 generality（DeepSeek 内、GLM 等）。

## 8 Attention Sinks in VLMs Are Borrowed, Not Seen

- **venue**：ICLR 2027 在审（OpenReview `My2EDuC1YH`，arXiv:2610.15855）。**在审，不作用录用证据**；用它的 Meta Review 看“机制文会被问什么”。
- **类型**：机制发现 + 轻量方法（training-free re-look）。
- **摘要骨架**：VLM 的 visual attention sink 定义 → 前人用 massive activation 维度检测、重分配注意力，但没人回答“什么让一个 token 成为 sink” → 比较 6 个检测器 × 10 个 VLM × 4 族 → 只有“image key 与 text-sink key 的中心化 cosine 相似度”能检测（AUC ≥ 99）→ 把 sink 的 key 沿该方向移到 median：注意力回到 text-sink（Borrowed），答案几乎不变（Not Seen）→ 由此做 re-look，+4.3 平均。
- **主文节**：
  1. Introduction
  2. Related Work（Attention sinks；Visual Tools in Multi-modal Reasoning）
  3. Attention Sinks in VLMs Are Borrowed, Not Seen（Definitions；Visual attention sinks come from the language model；A sink is an image key aligned with the text-sink key；Removing the sinks leaves the model unchanged）
  4. Method（Selecting the window；Triggering and inserting the crop）
  5. Experiments（Setup；Results）
  6. Conclusion；附录
- **Meta Review 说的初评与攻点**：初评 3/3/2；攻点=缺 controls、缺 baselines、计算成本、统计支持、模型依赖、“增益来自 re-look 而不是 sink 清理”、scope 措辞；rebuttal 补了 crop/trigger controls、ViCrop/ZoomEye 基线、100 图×6 层×3 模型、95% bootstrap CI、BH/Holm、FlashAttention 兼容、墙钟与显存。**这就是机制文投稿的现实门槛清单。**

## 9 Who Should Score the Cache?

- **venue**：arXiv 2611.02230（2026-11-01，预印本；未查到录用 venue）。
- **类型**：分析 + 方法（最近邻！It is “which layer scores” not “which source to keep”）。
- **摘要骨架**：KV eviction 每层给自己缓存打分；**据我们所知没人问“哪一层该来打分”** → 21 个模型上发现打分层的深度决定 eviction 质量：浅层崩塌、0.4–0.75 深度峰值、最后一层回落 → 机制：层要先用问题找到答案才有资格评判 → 用 top-k cut 模型算 answer survival 复现曲线 → 用 calibrated prompts 选一层；18 个模型中 16 个胜过 own-layer default（7 个显著）→ 对 shared-cache 模型：writer 默认打分，Gemma-4-E2B 上 writer 比 mid-depth reader 低 28 分（10% 预算）。
- **主文节**：
  1. Introduction；2. Related Work；3. Setup
  4. The Depth of the Scoring Layer（Against the existing methods）
  5. The Model: Eviction as Top-k Selection（The mechanism；Where the advantage holds and where it ends）
  6. Shared Caches: When the Architecture Picks the Scorer
  7. Practical Guidance, Cost, and Limitations；附录
- **可学**：它证明了“**允许自己只问一个未问过的变量**”也能成文：变量是 scoring layer depth；它有 21 个模型、曲线、模型、实践指引、共享缓存特例。**这也是我们的“最危险近邻”**——不能宣称“首次区分写者与读者”，差异必须落在：问题未知／冻结位置后的来源预算／单读者因果恢复／α vs m／按读者记账修复校准／零标号结构先验。

## 10 Interpretability in the Wild（IOI circuit，ICLR 2023）

- **类型**：经典机制解释文（不是 KV 文，但它是“mechanism paper”的标准体例）。
- **摘要骨架**：机制可解释性要么简单行为小模型、要么大模型泛泛描述 → 我们解释 GPT-2 small 做 IOI 任务：26 个 attention head、7 类 → 方法=因果干预（path patching、knockout）→ 用三项定量标准检验 explanation：faithfulness、completeness、minimality → 承认仍有 gap。
- **主文节**：1 Introduction；2 Background（Circuits and Knockouts）；3 Discovering the Circuit（3.1 Name Mover Heads；3.2 S-Inhibition Heads；3.3 S-Inhibition values；3.4 Backup Name Movers）；4 Experimental validation（Completeness；Minimality；Comparison with a baseline circuit；Designing adversarial examples）；5 Discussion；appendix。
- **可学**：机制文的“验证”不是跑 benchmark，而是**三项判据**：完整吗（completeness）？最小吗（minimality）？换一个基线电路会更好吗？能不能主动构造让它失败的对抗样本？我们的对应物：单读者恢复（谁必要）、α vs m 分区（哪部分必要）、等费交换（最小性）、反面对照（无共享模型/错配）。

## 11 Massive Activations in Large Language Models

- **venue**：COLM 2024（arXiv:2402.17762）。
- **类型**：现象文（定义 → 定位 → 区分 → 作用 → 普适性）。
- **主文节**：1 Introduction；2 Massive Activations（Which Layers?；Which Feature and Sequence Dimensions?；Difference from Outlier Features）；3 Massive Activations Act as Biases in LLMs；4 Effects on Attention（Attention is Concentrated on Massive Activations；Impose Implicit Attention Biases；Explicit Attention Biases Eliminate Massive Activations）；5 Massive Activations in Vision Transformers；6 Related Work；7 Conclusion and Discussion。
- **可学**：现象类论文最早的一节要把现象**测准**：在哪层、哪个特征维、哪个序列维、与已有 outlier feature 有什么区别。我们 §3 的对应：哪份来源、哪些读者、与“最后一层/写者自身/注意力总量”的区别。

---

## 12 这些样本带给 VisContract R7 的 4 个直接结论

1. **机制/测量文不需要 SOTA 表，但必须有“主表”——只是主表的列不同**：不是 method vs baseline，而是“同字节下的布局 / 单读者恢复 / α 与 m 分区”。LLMs Get Lost 的主表是 15 模型 × 6 任务；Who Should Score 的主表是 18 模型的 depth curve。我们的主表是：等价源交换、单读者恢复、α/m、新文档分配。
2. **每个样本都有“一句能被复述的名字”**：lost in conversation、gradient sinks、phase sensitivity、ME Layer、sink Borrowed not Seen、mid-depth scoring。我们的名字必须是 **reader dependence**（或 reader amplification / writer–reader mismatch），不要只叫“source allocation”。
3. **每个样本都有边界句，而且边界句是加分项**：Who Should Score 直说“大模型上 default 已经接近最好”；LLMs Get Lost 在 Limitations 承认合成模拟；Gradient Sinks 的审稿人夸它没 overclaim。我们的边界句（与强校准打平、无共享模型无效、无速度收益、只有 Gemma 3n/4）必须进主文，不是只放附录。
4. **测量文的审稿门槛是“控制 + 统计 + 外推”**：反面教材 Query-Agnostic Visual KV Compression 就是缺基线和显著性被拒。R7 的 11 项 / 15 项调整、50,000 次配对重抽、4,992 份文件校验，是我们比它强的地方；最弱的仍是外推（家族数）。