# 机制测量论文写作与审稿资料包（VisContract R7 · 2026-12-28）

## 用途

回答三个问题，并给出一套可仿写的材料：

1. **机制／测量型（非方法型）论文到底怎么写，能不能发 CCF-A / A 会？** → 能，本次核到 ICLR 2026 Oral、NeurIPS 2026 poster、ICML 2026 regular、ACL 2026 main 等真实录用样本（见 §01 样本档案）。
2. **VisContract R7 按这个体例怎么写？** → 五句话摘要、4 条贡献、逐节骨架、4 图 3 表、口径与边界（见 `01_机制测量论文写作统计/03_VisContract_R7_五句话与章节骨架.md`）。
3. **“咱们是只能写机制／测量论文而不是方法论文吗？”** → 不是“只能”，是当前证据自然长成机制/测量；要写方法论文需要重新开一轮满足 4 个条件的新研究（见本文件 §5 与骨架 §7）。

体例与 `D:\VLA_QWEN\TrajKV\docs\顶会写作与审稿资料包_20261209\` 同构：**样本统计 → OpenReview 真实评审 → Reviewer Playbook → 清单**；只是把“方法论文”换成“机制／测量论文”。

---

## 目录

```
机制测量论文写作与审稿资料包_20261228\
├── 00_README.md                                ← 本文件
├── 01_机制测量论文写作统计\
│   ├── 01_机制测量论文_逐节对照_20条规则.md      ← 他们怎么写 / 我们怎么写 / 差在哪 / 可套用句式（14 节）
│   ├── 02_样本档案_venue与主文骨架.md            ← 11 篇 + 1 负面案例的 venue、摘要、主文节
│   └── 03_VisContract_R7_五句话与章节骨架.md     ← 可直接照着写的稿子骨架
├── 02_OpenReview真实评审记录\
│   └── OpenReview_机制测量案例记录.md            ← A–F 六案例：评分表、攻击清单、回应动作、教训 + 12 问自检
├── 03_Reviewer_Playbook\
│   └── REVIEWER_PLAYBOOK_机制测量.zh.md          ← 12 节：评分形成、案例解剖、18 类质疑、加分动作、20 项验收、rebuttal 模板
└── SOURCE_MANIFEST.json                        ← 每个文件字节数 + SHA-256
```

---

## 三块材料分别是什么

| 目录 | 是什么 | 怎么用 |
|---|---|---|
| `01_机制测量论文写作统计` | 11 篇样本（10 篇已录用/在审机制测量文 + 1 篇经典 IOI）+ 1 篇拒稿警示的体例审计。每篇：venue、摘要骨架、主文节、“可学”。外加 20 条规则、VisContract 的摘要/贡献/章节/图表骨架、数字口径表 | 写初稿时按 §3–§7 逐节对照；写每一节前看对应的“他们怎么写 / 我们怎么写” |
| `02_OpenReview真实评审记录` | 4 个已录用/在审机制文（ICLR 2026 Oral、NeurIPS 2026 poster、ICML 2026 regular、ICLR 2027 在审）+ 1 个 ICLR 2027 拒稿警示 + 1 个在审现象文官方回应。逐条抄录评分、原话、攻击点、回应动作与数字 | 投稿前拿“攻击清单”当预审问题；rebuttal 时查“他们回应了什么” |
| `03_Reviewer_Playbook` | 把评审记录压缩成可操作的审稿人模型：评分怎么形成、18 类质疑的“真问题/弱回应/强回应/我们的答案”、10 条加分动作、20 项投稿前验收、3 类 rebuttal 模板、该做/不该做的实验 | 写作前读 §4–§6；投前对 §8 打勾；收 review 后按 §9 套模板 |

---

## 原始来源（2026-12-28 检索）

**本地**
- `D:\VLA_QWEN\VisContract_再研究\R7\README.md`、`R7\证据与边界.md`、`R7\复核.md`、`R7\读者机制.md`、`R7\补充对照.md`、`R7\非末位预案.md`、`R7\LCKV\README.md`
- `D:\VLA_QWEN\VisContract_再研究\R2\`、`R6\README.md`、`R5\README.md`（R6 的六模型全局层预判与 12 页校准口径）
- `D:\VLA_QWEN\TrajKV\docs\顶会写作与审稿资料包_20261209\`（体例来源）
- `D:\VLA_QWEN\科研工作手册\从零开始做一篇高水平论文.md`（§18 五句话、§19 四类论文重心、§20 投稿停止条件）
- `C:\Users\LENOVO\Desktop\参考文献\`（用户提供；部分论文在此）

**OpenReview（`api2.openreview.net/notes/search` 与 arXiv 元数据；forum id）**

| 论文 | venue（检索日） | forum / arXiv |
|---|---|---|
| LLMs Get Lost In Multi-Turn Conversation | ICLR 2026 Oral | `VKGTGGcwl6` / arXiv:2505.06120 |
| Attention Sinks Induce Gradient Sinks | NeurIPS 2026 poster | `c49EUKrp1G` / arXiv:2603.17771 |
| Towards Understanding Massive Activations in Attention Sink Mechanism | ICML 2026 regular | `rvCehcts1v` |
| A Single Layer to Explain Them All | ICML 2026 regular | `qAqp0k2SBP` / arXiv:2605.08504 |
| The risk of KV cache compression | NeurIPS 2026 poster | `IxNf37GZip` / arXiv:2607.01520 |
| The Pitfalls of KV Cache Compression | ACL 2026 | `dxlErcp6fA` / arXiv:2510.00231 |
| Periodic Weak Spots | ICLR 2027 在审 | `2dhoYgHiC2` / arXiv:2609.36322 |
| Attention Sinks in VLMs Are Borrowed, Not Seen | ICLR 2027 在审 | `My2EDuC1YH` / arXiv:2610.15855 |
| A Probabilistic Interpretation of KV Cache Eviction | ICLR 2027 在审 | `7iccUQ2Se9` / arXiv:2608.28293 |
| Query-Agnostic Visual KV Compression at Matched Memory Budgets | ICLR 2027 在审（Meta Review 建议 reject） | `H32vOZB00e` |
| Who Should Score the Cache? | arXiv 预印本（无 venue） | arXiv:2611.02230 |
| Interpretability in the Wild（IOI circuit） | ICLR 2023 | arXiv:2211.00593 |
| Massive Activations in Large Language Models | COLM 2024 | arXiv:2402.17762 |

**访问限制（如实）**：`openreview.net/forum` 页面被 Cloudflare 验证拦；`notes?forum=` / `notes?id=` 返回 403；OpenReview PDF 403；arXiv PDF 可下。评审文本取自 OpenReview 公共检索接口返回的 `content` 字段；`Towards MA`、`Single Layer`、`risk of KV`、`Pitfalls` 只检索到提交元数据与部分字段，逐条评审正文不全，已标注“未取到”。

---

## 使用建议（按顺序）

1. **先读** `01_.../02_样本档案` 的 §0 总表 → 知道有哪 11 种写法。
2. **再读** `01_.../01_..._20条规则` 的 §0 两套骨架对照 → 知道自己写的不是方法论文，不必套方法论文模板。
3. **写稿时** 打开 `01_.../03_VisContract_R7_五句话与章节骨架`：先定 §1 摘要五句话、§2 贡献、§3 主表（Table 2/3），再展开 §4–§7。
4. **投稿前** 用 `03_Reviewer_Playbook/§8 20 项验收清单` 和 `02_..._案例记录/§H 12 问自检` 逐项打勾；缺的写进 Limitations，不硬凑。
5. **收到评审后** 按 `03_Reviewer_Playbook/§9` 的三种类型模板回；每条先给数字再给解释。

---

## 边界与未包含

- **未包含**：完整 PDF 全文；参考文献格式；LaTeX 模板；投稿时间表（会议 deadline 未核实，不写）；论文初稿本身。
- **在审论文不能当录用证据**：`Periodic Weak Spots`、`Attention Sinks in VLMs`、`Probabilistic Interpretation`、`Query-Agnostic` 均为 ICLR 2027 在审稿（截至 2026-12-28）；它们只用来示范“怎么写”与“审稿人会问什么”。
- **评分原话直接抄录**，未做润色；跨会评分制式不同，不能横向比较。
- **所有数字来自 R7 与 R6 文档**，写作时如与更新后的结果冲突，以最新 R 文档为准；本包不引入任何新实验数字。
- **不做录用概率预测**；`03_Reviewer_Playbook/§11` 只按样本给适配度判断。
- **不替用户决定**是否投、何时投；只给“当前证据形状适合什么体裁、缺什么”的判断。
- 生成日期 2026-12-28；之后 OpenReview 状态与 R 文档可能变化。