# DocVQA 新文档双问 · 2026-12-27

本机两个公开 train 分片共筛出 106 个候选父文档。按事前固定散列顺序取前 32 页开发，接着 72 页独立评估，其余两页未用。每页两问、每父文档一页，两个集合的父来源、页、原始图像、RGB 像素和题目 ID 均无交叉。先写入 [来源锁](docnew.lock.json)，验证两份 ZIP 后才导出对应标签。未根据问题内容、答案、预测或模型行为选样。无模型调用或服务器操作。

| 用途 | 页数 / 题数 | 无标签输入 ZIP 的 SHA-256 | 本地标签的 SHA-256 |
|---|---:|---|---|
| [开发输入](docnew_dev32.zip) / [开发标签](docnew_dev32.labels.json) | 32 / 64 | `6c3321bf84ed13103c8524125df99778720657915815b36796b547af25e15118` | `87e63975e1de6ddad74b8ee8f4be0e2d86cdd418ea6bba016edad7aeb01739b8` |
| [确认输入](docnew_confirm72.zip) / [确认标签](docnew_confirm72.labels.json) | 72 / 144 | `ccd1a90bd41d6c22acd52f773e3f31bd84e1fea014062f21efd1221d1a2ae33d` | `b766514570b66782e0ea6d6605d322ba57bfd2a4458f0e2e2436ec84ce7103bd` |

来源锁 SHA-256 为 `9ecefe1230df58ef8a6426bc0233575a46ab6885e65afcd4c1ff0f47372a0da9`。推理只需目标 ZIP。两份 ZIP 均不做压缩，分别为 3,296,163 与 5,692,944 字节。每份含 `index.json` 与从 0 开始的 `id.jpg`。图像均保留原始 PNG 字节，扩展名仅适配旧读取器。索引项为 `{"id":"0","sha":"原图摘要","qs":[{"id":"docnew:原题号","q":"问题原文"}, ...]}`。不同 ZIP 的页号会重复，关联结果用完整题号。两组最短边下限分别为 1692 与 1653 像素，最小原图面积均为 3,715,440 像素。开发组 26 号为 5382×7161 的大图，应遵循相同预处理规则并记录真实视觉 token 数。原图像素数不是模型输入 token 数。

## 排除范围

数据来自 [本机公开分片身份登记](../../TrajKV/audit/a2/round7_doc_confirm128_candidate_pool_v1.json)，版本 `539088ef8a8ada01ac8e2e6d4e372586748a265e`，分片 1、2 的原始 SHA-256、文件长度、来源计数已核验。未读取任何封存题目、答案或预测记录，父来源排除只用已有脱离题目内容的 ID 投影。

| 筛选条件 | 剩余父文档 |
|---|---:|
| 6,578 题，以 ucsf_document_id 聚类 | 1,135 |
| 在这两个分片中整个父文档恰有两条且对应相同 docId 和页号 | 158 |
| 排除官方验证集全部 938 个父来源 | 151 |
| 排除旧 P179 登记 4,000 条的 661 个父来源 | 131 |
| 排除 R18 的 11 份仅身份投影覆盖的历史、校准、预留和候选 | 127 |
| 排除 R7 旧确认 128 个父来源 | 110 |
| 比对 validation 图像摘要、历史材料原始摘要 | 110 |
| 比对 P179 事先形成的 280 个旧图 dHash，距离≤2 的一页剔除 | 109 |
| 候选之间若 RGB 相同或 dHash 距离≤2，排除关联双方 | 106 |

[旧 P166](../../VisContract_P14_2/results/p166_docvqa_hash_grouped_inputs/p166_docvqa_hash_grouped_manifest.json) 的原始 1,000 条记录来自旧本地样本，181 组中含封存 61 组。本次通过官方验证父来源和 [旧内容指纹](../../VisContract_P14_2/results/p179_data/exclusion_hashes.json) 在整个旧样本范围排除，[旧课题再选题](../../旧课题再选题/机会验证/probe_vision.py) 取自 P166 校准页，同样排除。未进入封存目录。R10 只使用 [既有身份审计说明](../../baseline_matrix_v3/data/round18_doc_source_audit_v1/DOC_CANDIDATE_SOURCE_AUDIT_SPEC_v1.json) 指定的 parent-only 防重文件，内容只有来源标识，没有样本题目或答案。

限定两个分片父文档恰有两题，是为了主动避开 [旧 C128 的同页三问选择](../../TrajKV/docs/abc_20261212_v1/C128/prepare_C_v2.py)，避免反查其冻结结果。此为数量条件规避，不能替代对其他分片或远端所有既往清单的完整交叉核对。近重复排除仅按所列 dHash 和精确哈希规则，不保证无语义重复、模型训练未见或跨所有项目绝对全新。这里的独立评估只针对本次开发组及可识别的旧来源。只覆盖官方训练分片内恰好双问的文档，不能当作公开榜单 test 得分。

## 复算

运行 `python -B verify_docs.py` 会离线重做筛选、锁和导出字节比对，独立校验题号、图片与评分口径。已通过两套计分各 1,664 次控制与 11 项异常输入拒绝。所有复算拒绝改写内容不一致的既有文件。打包依赖 PyArrow 和 Pillow，本地评分仅用 Python 标准库。

- [准备脚本](prepare_docs.py) 使用 `python -B prepare_docs.py --freeze --export both`，不读取答案列。
- [评分脚本](score_docnew.py) 用 `python -B score_docnew.py --split confirm72 --labels` 复核确认标签，开发集将参数换成 `dev32`。
- 命令行 `python -B score_docnew.py --split confirm72 --pred predictions.jsonl` 每行需要 `{"id":"docnew:题号","pred":"原始回答"}`。Python 入口为 `score_id(qid,prediction)`、`exact_id(qid,prediction)` 和 `evaluate({qid:prediction})`。完整评估拒绝混入两份集合或缺失题号。

主指标沿用 [原问答评分](../../旧课题再选题/机会验证/score_vision.py)，对预测和答案 casefold 与折叠空白后取最佳归一化编辑相似度，严格大于 0.5 时保留，另报精确匹配。返回 0 至 1。仅用于兼容比较的 `vendor_rawlen` 对齐 [另一历史口径](../../baseline_matrix_v3/code/metrics.py)，分母和阈值规则不同。固定候选之前不要查看确认分数。按页比较同图两次独立提问的均值，配对统计单位为 72 个父文档，不能把 144 道题当成独立来源。
