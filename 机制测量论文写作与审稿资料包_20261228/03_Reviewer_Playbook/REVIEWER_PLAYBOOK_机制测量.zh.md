# Reviewer Playbook：机制／测量论文的审稿人怎么打分、会问什么、怎么回

2026-12-28。为 VisContract R7 写。材料：同包 `02_OpenReview真实评审记录/OpenReview_机制测量案例记录.md` 的 4 个录用/在审案例 + 11 篇样本结构。
用法：写作前通读 §4、§5；投前对 §8 清单逐项打勾；收到 review 后按 §9 模板组 rebuttal。

---

## 1 一页结论

1. **机制/测量论文的录用公式**：\( \text{录用} \approx \text{一个人们相信存在、但没人量过的量} \times \text{可复现的测量} \times \text{排除 artifact 的操纵} \times \text{边界诚实}\)。**不含“比 SOTA 高”。**
2. **审稿人不是按“方法强不强”打分，而是按“这个现象/主张有多可信、有多重要”打分**：LLMs Get Lost 的 4 个评分（8/10/8/6）没有一条问“你和 SOTA 比呢”；问的是“合成模拟真不真”“根因在哪”。
3. **初审给的分数会偏低**（Attention Sinks in VLMs 初评 3/3/2；Gradient Sinks 4/5/5；LLMs Get Lost 6/8/8/10）。机制文的 rebuttal 空间很大，但**能补的东西必须在投稿前就备好**。
4. **测量/公平比较稿被拒的典型理由不是“没有方法”，而是“基线不全 + 统计不显著 + 核算不清”**（Query-Agnostic Visual KV Compression 的 Meta Review）。这三点我们已有材料，必须写进主文。
5. **VisContract R7 在 12 个常见质疑里已有 9 个直接证据**；真正缺口两个：**非 Gemma 视觉家族**、**同图多问**。写作策略 = 把 9 个证据放主文，2 个缺口放 Limitations/下一步，1 个（无加速）放 “What we do not claim”。
6. **不要过度声称**：Gradient Sinks 的评审专门夸 “The authors do not overclaim their intervention to provide superior language modelling per-se”。我们每多一句“outperform”，就少一分可信度。
7. **当前形态的评分预期（估计，非承诺）**：如果现在投，现象/机制新意 + 控制强度足以拿到“有意思、但泛化存疑”的分化评分；**决定上限的是家族泛化与多问**，不是再补一个百分点。
8. **一句话**：机制/测量论文的 rebuttal 不是“我们更强”，而是“这个现象不是 artifact，而且它能改写你以后怎么测/怎么设计”。

---

## 2 评分是怎么形成的（按 OpenReview 字段）

| 维度 | 审稿人在机制文里实际看什么 | 我们的自评（R7 现在） | 证据/缺口 |
|---|---|---|---|
| Soundness | 控制是否排除 artifact；统计是否成立；因果链是否闭合 | 强 | 同字节、同排序、等覆盖、单读者、α/m、50k 重抽；弱项：家族少 |
| Originality | 变量是不是新的、有没有命名、最近邻是否被正确区分 | 中（最近邻 Who Should Score 已做 writer vs reader） | 差异要写在 Related Work：问题未知 + 冻结位置 + 来源预算 + 单读者 + α/m + 零校准 |
| Significance | “所以呢”：以后怎么测/怎么设计；影响谁 | 中（决策价值清楚，但实际加速没有） | §5 读者记账 / 结构先验 / 强选位救不回 |
| Presentation | 有没有一个能记住的名字、一张能看懂的图、边界是否写清 | 待做 | 需要按骨架写；名字 reader dependence |
| 泛化/scope | 几个家族、几个任务、单问还是多问 | **弱** | Gemma 3n/4 两条近亲；DocVQA 单问；Chart 弱 |

NeurIPS 用 quality / originality / significance；ICML 用 overall_recommendation；ICLR 用 rating（1–10）。**三套表都不直接问“是否击败 SOTA”。**

---

## 3 六个案例解剖：为什么过、为什么挂

### A. LLMs Get Lost（ICLR 2026 Oral）：过了，因为“测量本身就是贡献”

- 它没有算法；它的“方法”是 sharded simulation（测量环境）。
- 让审稿人给高分的四件事：**概念分解**（aptitude vs unreliability，一个新命名 + 两个可测指标）、**规模**（15 模型、6 任务、200k 对话）、**控制**（single / concat / shuffle-concat / recap / snowball / temperature / gradual sharding）、**含义**（给用户、系统构建者、LLM 构建者、NLP 实践者四类人的建议）。
- 它被打的五件事：合成模拟的外部效度、只测分析型任务、答案抽取口径、sharding 的真实性、根因放附录。
- **映射我们**：我们的“测量工具”不是造对话，而是“冻结位置后单读者恢复 + α/m 分区 + 等费交换”；我们的“分解”是写者 vs 读者、α vs m；我们的“含义”是给做查询未知的视觉 KV 压缩/校准的人。

### B. Gradient Sinks（NeurIPS 2026 poster）：过了，因为“预测 → 干预 → 验证”闭合

- 三条评审 5/4/5；一条直接说 “I did not identify any major methodological or experimental weaknesses”。
- 被夸：notation 清楚、定理简洁、分析 motivates intervention、**不过度声称**。
- 被打：V-scale 是否“solution asking for a problem”、部分设置退化、量化收益放附录、图少。
- **映射我们**：我们的干预是“单读者恢复”与“α/m 分区”；我们的“预测”是“若读者依赖成立，恢复峰值读者应比恢复写者/最后层恢复更多”——已完成。要学它：**明确写“这个干预不声称是更好的压缩算法”**。

### C. Towards Understanding Massive Activations（ICML 2026 regular）：过了，因为“结构 + 多项收敛”

- 审稿人原话：motivating experiments → theory → intervention analysis → implications。
- 四评 4/4/4/5；攻点集中在**泛化、定理常数没有实测、干预不唯一、只盯 BOS、重要讨论放附录**。
- **映射我们**：我们“只盯 Gemma 3n/4”就是它的“只盯 BOS”；我们“α/m 是解释不是定理”要主动说；重要讨论（强选位 24 格、强校准打平）必须放主文不放附录。

### D. Attention Sinks in VLMs（ICLR 2027 在审）：初评 3/3/2，靠 rebuttal 拉回

- 初评关切：缺 controls、baselines、计算成本、统计支持；审稿人坚持“增益来自 re-look 而不是 sink 清理”“模型依赖”。
- Rebuttal 补了：crop/trigger 对照、ViCrop/ZoomEye 基线、100 图 × 6 层 × 3 模型（含 Pixtral-12B）、95% bootstrap CI、多 seed、BH/Holm、FlashAttention、−19%～+15% wall time、+0.7–3.3 GB VRAM、7 模型单规则（4 有 sink / 3 无 sink）。
- **映射我们**：我们的“增益来自结构先验还是选位器”已有答案（固定 DivPrune 仍有效）；“计算开销”自报没有；统计已有。**差别是我们这些在投稿前就备好**。

### E. Query-Agnostic Visual KV Compression（ICLR 2027 在审）：被 Meta Review 建议拒

- 原话：重要 query-agnostic 基线缺失、合并基线弱、多数比较缺统计显著性；量化配置/内存核算/实际加速被质疑；无 rebuttal。
- **映射我们**：基线表（7 行 + 选位 6 种）、显著性（50k 重抽 + 校正）、核算（逐字节等费/文件大小/12 页固定/投影重算成本）、加速（不主张）——四条全部写入主文表注与 Limitations。

### F. Periodic Weak Spots（ICLR 2027 在审）：现象文的标准攻防

- 官方回应补的每一项都是一个“替代解释”：目标相位分布固定、换 GLM-5.3-Flash、open-tail 最小局部记忆、identity/matched-random knockout、无稀疏受控模型、11 行变量清单、phase-resolved 评测协议。
- **映射我们**：对应表：
  - “只有换源位置变了”？→ 等覆盖/轮换/等间隔/独立随机。
  - “只是不同预算量”？→ 同字节逐文件等费；同位置控制。
  - “只是选位器”？→ 六选位 × 四模型 24 格。
  - “只是最后一层”？→ 单读者恢复峰值 vs 最后。
  - “只是局部源 vs 全局源”？→ 局部共享/私有交换 +0.48。
  - “变量清单”？→ 把 R7 的 11/15 项调整、三个关口、4,992 文件校验做成 Appendix 表并引用到主文。

---

## 4 18 类审稿质疑：问题 → 真正在问什么 → 弱回应 → 强回应 → 我们的答案

| # | 审稿人可能写 | 真正在问 | 弱回应 | 强回应 | R7 对应（数字） |
|---|---|---|---|---|---|
| 1 | “This is correlational, not causal.” | 你做的只是观察，没有操纵 | “我们的相关性很强” | 操纵一个变量，其他不动，看预测是否成立 | 单读者恢复：同源同位置，只还原一个读者；峰值 − 写者 +20.69–27.09 |
| 2 | “Baselines/selectors are weak.” | 是不是你的选位器太差 | 换更强的选位器但仍是自己实现 | 固定多个强选位器，改的只是来源分配 | 六选位 × 四模型 24 格最小 45.96；固定 DivPrune +37.09–49.59 |
| 3 | “No improvement over strong baseline. Why publish?” | 你的价值是什么 | “我们更简单” | 重新定义评价对象：价值是“免校准”和“诊断”，并承认打平 | 79.84 vs 79.80（整份校准）、79.51（读者校准）；+0.04 / +0.32 |
| 4 | “Only Gemma 3n/4. Not general.” | 现象是不是这两个模型的怪癖 | “我们算了 4 个检查点” | 自报是两条近亲；给独立反例；给一个能预测新模型的规律 | LCKV-W10 纯文本：16 层共享源，压 16 比压 21 多损 5.25 nats；R6 六模型全局层预判 |
| 5 | “Only single-question DocVQA.” | 真实场景是多问 | “多问以后再做” | 承认；把限定写进题目/摘要；给下一步的冻结设计 | 下一步：同图同文件、2–3 个内容不重叠问题、先冻结取样 |
| 6 | “Measurement artifact: budgets/positions not matched.” | 是不是你给了更多行 | “我们大概公平” | 逐字节等费 + 同排序 + 同位置覆盖 + 多选位 | 1,032,552–3,383,792 B 逐文件等费；位置对照 4 种；等覆盖控制 |
| 7 | “Isn’t this just the last layer?” | 可能最后一层最重要 | “不是” | 单读者：峰值 vs 最后 | 峰值 − 最后 +16.55–21.14；写者 2.25 vs 读者 63.59 |
| 8 | “Isn’t this just ‘more readers = more important’?” | 是读者数量 | “不是” | 局部共享源与私有源等费交换 | 局部共享/私有交换 +0.48 [−1.43,2.57] |
| 9 | “Isn’t this about projection recompute?” | 你省的不是计算 | “不是” | 承认投影重算是强对手；报告口径；不写加速 | 写进 Limitations + “What we do not claim” |
| 10 | “The α/m intervention is artificial.” | 分区干预不是自然推理 | “这是受控实验” | 承认它是受控干预；用“可检验解释”而非“因果证明” | 只 α 20.76、只 m 68.89、同 75.24、错开 10.63；标注“解释到哪一步” |
| 11 | “Why m? Where is the theory?” | 有没有理论 | 给不出 | 写清 \(o=t+\alpha(m-t)\) 的分解 + Toy/下界可选；坦承无完整定理 | 见骨架 §4；不要把供给公式写成定理 |
| 12 | “Statistics: CI crosses zero / multiple comparisons.” | 统计不严谨 | “我们显著” | 配对重抽、按父文档 cluster、多重校正、把跨零写为平 | 50,000 次（种子 6122811）；11/15 项；79.84 vs 79.80 跨零 |
| 13 | “Practical value? Speed? Serving?” | 有什么用 | “能省内存” | 写清应用：校准/分配怎么改；速度不主张 | 12 页读者记账 +24.10；结构先验免校准 |
| 14 | “Data leakage / overlap?” | 新旧 96 是不是同一批 | “不是” | 给分片来源、无交集、同问法 | 新 96 另一公开 DocVQA train 分片；图/父文档与旧 384 无交集；四问同文 |
| 15 | “External baselines were re-implemented.” | 适配不公平 | 略过 | 声明非官方完整复现；固定选位；不声称击败原方法 | 外部方法适配声明；六选位 24 格 |
| 16 | “Title/abstract overclaim.” | 范围太大 | 不改 | 题目与摘要带限定词 | 题目 “in Shared-KV Vision–Language Models”；摘要 3 个限定 |
| 17 | “Why sum of reader harms? Is it optimal?” | 分配规则凭什么 | “因为我们验证了” | 说它是对现有校准系数的直接替换，不声称最优；给等对比 | R6 12 页校准损害来自随机低档诊断；读者求和替换后 55.41→79.51；整份来源实测 +0.29 |
| 18 | “Reproducibility / files / code.” | 能不能复现 | 不给 | 给文件校验、环境、随机种子、脚本 | 4,992 文件、12,062,595,712 B、SHA-256、B=14 时 3/3/3/5 |

**强回应的三条铁律**：① 每问先给数字再给解释；② 不反驳“范围”问题，承认并给边界；③ 不把“打平”说成“更好”。

---

## 5 审稿人喜欢什么（加分动作）

1. **给现象命名**：phase sensitivity、gradient sinks、lost in conversation、ME Layer。→ 我们要 “reader dependence”，并把它作为题目的一部分。
2. **一个干净的小例子**：Periodic 的 code-completion 翻转例子；我们的 4 E2B source 14（写者 2.25 vs 读者 63.59）。
3. **把测量仪器当贡献写**：LLMs Get Lost 用三节讲模拟/任务/尺度。→ 我们 §2 独立成节。
4. **明确写“预测 → 干预 → 验证”**：Gradient Sinks 的 “predicts … We test this prediction”。→ 我们的“若读者依赖成立，只恢复峰值读者应恢复更多”已完成并写成预测。
5. **多类利益相关者的含义**：LLMs Get Lost §7。→ 我们写：做压缩的人（改记账）、做校准的人（读者损耗表）、做服务的人（先问：问题是否已知；共享层在哪）、做评测的人（按读者而非写者报）。
6. **自报边界/负面**：Who Should Score 摘要写“大模型默认已近最优”；Gradient Sinks 不 overclaim。→ R7 自报 4 条边界。
7. **控制 > 方法**：等覆盖、轮换、独立随机、同排序、同字节。
8. **统计与可复现**：50k 重抽、4,992 文件校验。
9. **重要东西放主文**：根因 / α-m / 强对照不要放附录（LLMs Get Lost 与 Towards MA 都因此被打）。
10. **一句可复述的“所以以后该怎么做”**：Periodic 的 “requires measuring across compression phases”。→ 我们：“在共享 KV 的 VLM 里，按下游读者而不是写者来给缓存记账与分配预算。”

---

## 6 VisContract R7 逐条映射（卖点 → 审稿人问题 → 证据）

| 卖点 | 回应哪类质疑 | 证据（数字） | 放哪 |
|---|---|---|---|
| 写者 vs 读者差 30 倍 | 新意（变量是什么） | 4 E2B source 14：2.25 vs 63.59（doc） | Abstract / §3.2 / Fig.1 |
| 等费源交换 60.77 分 | 不是无关紧要 | 85.24 → 24.46（85.07→17.91 R6 口径） | §3.3 |
| 强选位救不回 | #2 | 24/24 ≥ 45.96（极薄档）；固定 DivPrune +37.09–49.59 | §3.3 / Table 2 注 |
| 单读者恢复 | #1、#7 | 峰值 − 写者 +20.69–27.09；峰值 − 最后 +16.55–21.14；全 vs 峰值 +14.80–29.34 | §3.4 / Table 3 / Fig.2 |
| α vs m | #10、#11 | 20.76 / 68.89 / 75.24 / 10.63；峰值 m−α +26.81–27.25 | §4 / Table 4 / Fig.3 |
| 读者记账修 12 页 | #3、#13 | 55.41 → 79.51（+24.10 [18.50,29.48]） | §5.1 |
| 结构先验免校准 | #3、#13 | 42.59 → 80.01（+37.42 [31.21,43.71]）；81 胜 4 负 11 平；BF16 90.34 | §5.2 / Table 2 / Fig.4 |
| 强校准打平 | #3、#16 | 79.84 vs 79.80 vs 79.51；区间跨零 | §5.2 / Abstract |
| 无共享无效 | #8、#4 | R6：−3.14 [−6.36,0.03]；Gemma3 −6.21、North −5.01 | §5.3 |
| 局部共享交换 +0.48 | #8 | [−1.43,2.57] | §3.5 |
| 六模型全局层预判 + T | #4 | R5 阈值 T=0.15；R6 六检查点；3 负对照 | Appendix / 一句主文 |
| LCKV 纯文本 | #4 | 16 共享源、17–21 私有；+5.25 nats [4.79,5.70]；writer 0.0876 vs 11 读者均值 0.7018 vs 全 5.2730 | §5.3 或 Appendix |
| 无共享反例 | #8 | 最后层伤害只出现在共享组 | §5.3 |
| 统计 | #12 | 50,000 次、种子 6122811、按父文档、11/15 项 | §2.4 / Table 注 |
| 可复现 | #18 | 4,992 文件；1,032,552–3,383,792 B；12,062,595,712 B | Appendix |

**缺口（如实写，不要造）**：非 Gemma 视觉家族、同图多问、真实加速。→ Limitations + 下一步。

---

## 7 五招（写作时的 pre-rebuttal）

1. **“先写攻击清单再写正文”**：把 §4 的 18 问做成一张表；每写一节，检查是否回答了对应行；没答的，要么补实验，要么在正文写“we do not establish X”。
2. **每段末尾加一句 “what this rules out”**：例如 §3.4 末尾：“Restoring only the writer recovers 40.15 of 75.64; the 35.49-point remainder is not explained by writer importance.”——把替代解释堵在段内。
3. **把“打平”写成一个发现而不是缺陷**：标题句 “A correct strong baseline does not need our prior”——这比藏起来更能防止审稿人“抓包”。
4. **口径表放 §2 末尾**：一个 5 列的“口径对照表”（数据/文件/预算/读法/统计），避免“你数字怎么不一样”的审稿问题。
5. **只留一张“震撼表”**：Table 2 的 7 行对照 + BF16 参考线；其余进附录。审稿人记不住三张表。

---

## 8 投稿前 20 项验收清单

| # | 检查项 | 通过标准 | 现状（R7） |
|---|---|---|---|
| 1 | 摘要首句是现象/变量 | 出现 reader dependence | 待写 |
| 2 | 摘要含量级、机制、含义、边界 | 五句话齐全 | 骨架 §1 |
| 3 | 题目 scope 有限定 | 含 Shared-KV VLM | 有 |
| 4 | 引言 6 段（场景→前提→发现→机制→含义→贡献） | 无 “we outperform” | 待写 |
| 5 | 贡献 4 条 bullet | 方法不是第一条 | 骨架 §2 |
| 6 | 现象节：定义/测量/复现/区别 | 4 小节齐全 | 骨架 §3 |
| 7 | 干净小例子 | source 14 在一页内看懂 | Fig.1 |
| 8 | 机制：干预 + 预测 + 验证 | α/m + 单读者 + 错开 | 有 |
| 9 | 方法只作第 3/4 贡献 | 读者记账 + 结构先验 | 有 |
| 10 | 对照表含强校准、逐源平分、前一份全局源、全局均分、从深到浅 | 7 行以上 | 有（Table 2） |
| 11 | 强选位 24 格 | 最小 ≥45.96 写明档位（极薄） | 有 |
| 12 | 等覆盖/轮换/等间隔/独立随机 | 主表或附录 | 有 |
| 13 | 统计三件套 | 重抽、校正、cluster 声明 | 有 |
| 14 | 阴性对照 | 无共享 / Phi-3 | 有 |
| 15 | 边界 4 条进主文 | 打平/无共享/无速度/两近亲 | 有 |
| 16 | “What we do not claim” 段 | 4 条 | 待写 |
| 17 | 口径表 | 单条 vs 批量、新旧 96、R5/R7 文件 | 待写 |
| 18 | Related Work 单独处理 Who Should Score | 写“不是首次区分 writer/reader” | 骨架 §6 |
| 19 | Limitations 写具体不利 | 7 条 | 骨架 §7 |
| 20 | 数据/文件/校验/环境/种子 | Appendix | 有 |

---

## 9 Rebuttal 模板（按审稿人问题的三种类型）

**类型一：要求补控制/统计（“缺基线、缺控制、不显著”）**

> We agree that [X] is the key control. We now report: (1) existing control in §[n]: [number]; (2) new control we ran: [what, how many, result, interval]; (3) the conclusion is bounded to [scope]. These additions do not change the main effect ([main number]) but they narrow it to [boundary].

**类型二：质疑机制/因果（“只是相关性”“为什么要 m”）**

> The claim is a controlled-intervention claim, not a universal causal proof. If reader dependence is the mechanism, then restoring only the peak reader should recover more than restoring the writer or the last layer; this is what we test: [numbers]. The α/m partition is a testable account, not a theorem: [numbers]. Where it stops: [what we do not establish].

**类型三：质疑范围/价值（“只有 Gemma”“没有加速”“强基线已打平”）**

> We agree and state it in the abstract/limitations: [quote]. The contribution is [diagnosis + zero-calibration prior]; the value is that a correct strong calibration does not need it (79.84 vs 79.80). Generality across families and multi-question serving is the next step and we do not claim it here.

**不要做的三件事**：① 用“统计上我们更高”回应跨零的差；② 在 rebuttal 里第一次提出新方法/新卖点；③ 把攻击归因为审稿人误解（先说“我们写得不够清楚”，再给事实）。

---

## 10 该做与不该做的实验（按 ROI 排序）

**该做（投稿前）**

1. **同图同文件、多次不重叠自然提问**（R7 自列最有价值；先冻结取样规则）：测最坏 1–2 次正确率。做成了，直接回应 #5 与 #13。
2. **再找一个共享-KV 视觉模型或非末位视觉共享源**（时间盒一周）：回应 #4。
3. **一个小的 Toy 解释/分析**（可选）：把 \(o=t+\alpha(m-t)\) 写成两三项的方差/误差分解，回应 #11；不要为它拖半年。

**不该做**

1. 不要为了“方法论文”去刷一个新算法、追 SOTA——现有强校准打平说明这条路的收益/风险比最差。
2. 不要再堆更多 DivPrune 选位器或更多位置规则——24 格已够。
3. 不要加更多同义指标（nats、LL、准确率三个都报只会分散）。
4. 不要在已有四个检查点上再找两个 gemma 变体冒充泛化。

---

## 11 会议适配与审稿预期（只按本次样本，不外推）

| 场 | 依据 | 适配度 | 备注 |
|---|---|---|---|
| ICLR | LLMs Get Lost（Oral）、在审的 Periodic、Sinks VLM | 高 | 喜欢“命名 + 大范围测量 + 边界”；OpenReview 公开，rebuttal 空间大 |
| NeurIPS | Gradient Sinks、risk of KV | 高 | 喜欢“理论 + 干预 + 验证”或“形式化 + 设计原则” |
| ICML | Towards MA、Single Layer | 高 | 喜欢“机制 + 理论 + 干预”（4/4/4/5 录用） |
| ACL/EMNLP | Pitfalls of KV Cache Compression | 中高 | 喜欢“经验诊断 + 简单修法 + 受害者案例”；需要更贴 NLP 任务 |
| CV 会（未验证） | 本次样本无 | 不确定 | 纯机制/测量是否受欢迎未考察；不建议作为首投判断依据 |

**可能的分化**：机制/理解类审稿人会喜欢（命名 + 强对照）；系统/效率类审稿人会问“没有加速、没有新方法、为什么不是已有校准”；应用类会问“只有 Gemma 的 DocVQA”。→ 所以**把“为什么不是新方法”写进 Introduction 最后一段**：本文的贡献是诊断 + 可检验解释 + 零校准先验，不是压缩器竞赛。

---

## 12 边界与提醒

- 本手册的所有“审稿人会怎样”来自 4 个录用/在审案例 + 1 个拒稿警示；**样本量小，不是录用概率预测**。
- 引用评分与评审原话时不要改写数字；NeurIPS/ICML/ICLR 的制式不同，别横向相加。
- 在审论文（Periodic、Sinks VLM、Query-Agnostic）**不能写成“已被某会录用”**；只能写“在审”。
- Who Should Score 是 arXiv 预印本，无 venue；不能当评审证据。
- 2026-12-28 之后评审可能更新；投稿前重查 OpenReview。
- **最后一句**：这 11 篇里没有一篇是靠“比 SOTA 好”站住的；它们靠的是“把一个说不清的东西说清楚，并且说清它在哪不成立”。R7 的材料正好够写这样一篇。