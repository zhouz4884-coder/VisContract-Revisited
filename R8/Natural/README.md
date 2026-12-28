# VisDial 真实历史中的单个后续问题

**64 张不同实景图，每图取一个官方有 dense 相关度的第 2–6 轮问题。** 共保留 197 组此前真实问答及 64 个原始 caption。按原答极性选出 Yes / No 各 32。只有一个计分轮，属于给定真人历史的后续答题，不能当成独立问题拼接、整段连续生成或同图多轮都答对率。未运行任何 VLM。

**文字捷径实际存在。** 固定回答 Yes 或 No 均得 32/64。若只复用历史中最近一次以 yes/no 开头的回答，找不到就答 no，可以答对 39/64（60.94%）。54 段有可复制的极性。这个探索性基线用 [verify_natural.py](verify_natural.py) 复算，不能替代同一 VLM 去图的测量。9 个目标被标记为可能从文字猜测，7 个有指代歧义，余 48 个未标记也不保证必须看图。

## 数据与用途

依据[原论文的真人双人采集机制](https://arxiv.org/abs/1611.08669)、[官方 v1.0 数据](https://visualdialog.org/data) 和[原挑战说明](https://visualdialog.org/challenge/2020)。val2018 实际含 2,064 张额外 Flickr 图片，每图起始 caption、10 轮问答，每轮有原始回答和 100 个候选，**每图只有一个指定轮次**有稠密候选相关度。采用实际发布文件内的 0、0.2、…、1 相关度，不反推具体有几名标注者。没有提交官方测试或使用付费评委。按项目范围本机研究，未核到原始图像统一的再发布许可，不建议对外分发原图及问答文本。

[旧项目 P182 清单与筛选依据](../../../VisContract_P14_2/docs/p182_continuous_dialogue_data_zh.md) 显示，本机有完整 dense 标注、32 图试验记录及若干旧样例。本次复用原清单中的公开验证集下载地址和原件摘要。仅从公开来源获得对话和图像压缩包，逐件 SHA-256 匹配。20,640 轮原始验证数据位于本目录 source_local，保留给复算。未访问旧计算服务。

- [GuessWhat?!](https://arxiv.org/abs/1611.08481) 有真实连续的二元问句，但回答方知道秘密目标，直接改成一张无指示原图加问句会缺少必要信息。
- [CLEVR-Dialog](https://aclanthology.org/N19-1058/) 有明确依赖结构和短答案，适合作合成补充。旧项目的 [MMDU](https://github.com/Liuziyu77/MMDU) 覆盖多图长答，评委协议不同。同图原生多问的 DocVQA 不应自动包装成对话。
- [Agarwal 等，ACL 2020，§6](https://aclanthology.org/2020.acl-main.728.pdf#page=6) 指出，真实 VisDial 中只有一小部分离开历史就难以回答，天气里的 it 也可能是虚指。他们通过额外独立的人类判断构造了 VisDialConv。本文档的筛查是助手对原始问句、图注和上文的判断，**不是**该论文的人工依赖标注，也没有把原始答题者当作判断是否必须用历史的独立评委。

## 选择流程

[plan.json](plan.json) 在看过来源的候选计数与历史文本后、导出 64 图前定稿。它含入选资格、排除表、对话判读、分组额度和哈希顺序。选择使用人类原答和 dense 标注，未使用模型正确与否。不能声称无标签抽样或代表全部验证分布。

1. 排除 P182 的 32 个 pilot ID 和旧 P192 的 4 个 ID，再限制官方 dense 轮次在 2–6，剩 1,018 图。用明确词表识别 he、they、it、other、else 等，剩 348。原始人类回答经去首尾空白、小写后须以独立 yes 或 no 开头，剩 171。
2. 候选内要求字面 yes、no 均存在，原始人类回答与对应的单词候选相关度均至少 0.6，相反候选至多 0.2，剩 123。检查 caption、以往问答与当前问题，剔除 45 个虚指、摄影天气属性、先行词不清、主观或答案已明显给出的实例，保留 78 个。
3. 先按两项正向相关度的较低者降序，再按相反候选相关度升序、固定哈希顺序选择。分三个判读组，6 个上文对先行词有额外补充、42 个实体代词、16 个 other/else 等集合承接。后两类的指代常能用原始图注或图中主要对象解决。类别与风险标记见 [本地审计清单](natural64.audit.json)。不据此声称 64 问均需对话历史。
4. 总体 32+32，实际第 2、3、4、5、6 轮各 11、14、11、15、13 图。49 个原答恰为 yes/no，另外 15 个含补充内容。所选 yes/no 候选的 dense 相关度分别有 46 个 1.0、14 个 0.8、4 个 0.6；反向选项有 61 个 0.0、3 个 0.2。原答本身的相关度分布与字面候选不同。选择结果按预定图像 ID 哈希重排。
5. 已重开全部 64 张 JPEG，核查公开原件逐字节相同、原尺寸像素去重和题号唯一。仅按已知旧样例 ID 防重，不声称跨其他项目、预训练图或重绘图完全隔离。

## 输入协议与盲读对照

推理只需 [natural64.zip](natural64.zip) 和 [natural64.json](natural64.json)。ZIP 中图像成员按原始图号加 .jpg 命名。index.json 每行有 id、sha、qs，内含目标题号与原题。外部 JSON 另有 index，qs 的唯一条目包含 id、q、round_id、caption、history。history 为原来所有更早轮的 round_id、q、a，原顺序不变。构建图像缓存时只见图像和固定模板，不读取目标题文、caption、过去问答或密集标注。无图条件也不能复用任何图像 KV。文字接口的提示词格式见 [natural_prompt.py](natural_prompt.py)，原始问题在拼接时补问号，未改原 JSON。

| 输入条件 | 给图 | 提示中的上下文 | 回答的问题 |
|---|---|---|---|
| full | 是 | 图注与完整此前问答 | 给定同样的真实历史，哪种文件更可靠 |
| blind | 否 | 与 full 完全相同的文字 | 不看图能否从措辞和历史猜到 |
| caption_only | 是 | 只保留图注与当前问 | 已有图注时，早轮问答是否另有用处 |
| question_only | 是 | 只有当前问 | 完全去掉图注和历史的结果 |
| history_only | 是 | 早轮问答与当前问 | 去掉 caption 的敏感性 |
| questions_only | 是 | 图注、早轮问题及当前问 | 历史答案文字是否提供捷径 |

建议同图逐题报告 full−blind、full−caption_only、压缩−完整，并同时报告各自正负翻转，不按目标模型是否答对再筛题。先报完整 64 题，再复核预先标记的 48 个无明显文字线索/歧义及 49 个原答只含一词的子组。两子组相互重叠。6 个上文有补充的实例仅作逐例描述。若同模型盲读和给图相近，不能把文件间差异直接解释为视觉证据保留。若只是在同一聊天文本末尾一次预填，须写清没有检验多轮流式状态或错误累积。

[长度检查](token_lengths.py) 使用哈希锁定的 Gemma 3n E2B 与 Gemma 4 E2B、E4B 公共 tokenizer.json，3n E4B 与 3n E2B 文件摘要相同。full 文字 29/54/101 个空白分词单位，词元 42/78/150，均为最小/中位/最大。caption_only 最多 41，question_only 最多 19。只计提示文字，不含图像、系统提示、聊天模板、生成预算。配 256 或 280 图像行时理论剩 106 或 82 个位置，仍须在模型实际处理器上逐例验证完整逻辑长度，不可默默截掉最早问答。

## 本地评分

[score_natural.py](score_natural.py) 仅需 Python 标准库。标签及候选原序只存于本机 natural64.labels.json、natural64.options.json。模型可生成 yes/no 文本，或在不使用任何标签索引时用两种答案的条件概率比较。若比较序列概率须明确分词和终止符，勿假设所有词表只占一词。统一使用同一答案规则，不得按方法改解析器。

- `label_id(key)` 返回该题本地极性。`score_id(key,text)` 为主二分类 0/1，允许首尾空白、大小写和单个 .!? 终止符，附解释或不合格式得 0。`score_prefix_id` 仅作首词敏感性。`dense_binary_id` 返回该字面 yes/no 在官方候选中的稠密分，非 NDCG。二分类是本子集自定义口径，不能冒称官方排名指标。
- `ranking_id(key,scores)` 输入按原候选顺序的 100 个有限实数，越大越好。对同分按原序，另报 ties。按[官方挑战](https://visualdialog.org/challenge/2020)及[作者评分代码](https://github.com/batra-mlp-lab/visdial-challenge-starter-pytorch/blob/master/visdialch/metrics.py) 用 K=非零相关度数（本批 3–28），将前 K 项原始相关度除以 log2(名次+1) 求和，再除理想排序相同计算的结果。另算 MRR、Recall@1/5/10、Mean Rank。每图仅一个指定轮，不能据此报告完整官方测试。
- 整批文本为每行 id 和 pred 字符串的 JSONL，运行 `python -I -B score_natural.py --pred predictions.jsonl`。排名将 pred 换成 scores 列表并加 --rank。按顺序子集可限定 --start、--stop，采用半开区间。重复、缺失或额外题号均拒收。

## 复算

在本目录执行。原数据由 [fetch_source.py](fetch_source.py) 按 P182 公开清单下载或核对。其余流程离线。已有文件只接受完全相同的内容。

```powershell
python -B fetch_source.py
python -B prepare_natural.py
python -B verify_natural.py
python -I -B score_natural.py --self-test
python -B natural_prompt.py
```

| 文件 | SHA-256 |
|---|---|
| plan.json | `9a4aa7804c0dbded418ad091cb613096cf1aac675beff3486095dbd67a2c0d3c` |
| natural64.zip | `a9216ad315be425ebad833962cb0d87e8dfb246f6ec263d67d7a976087097700` |
| natural64.json | `eba72bb6e0c183c27f3e8daf8131e3600082464878268be7be19d8dd65434167` |
| natural64.audit.json | `4c8b10344516214389e5cef7cb817ebc4639d5046e8797abc1e55b43ed4aa024` |

