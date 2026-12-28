# R5 · 新 DocVQA 单问面板与旧面板父文档复算

2026-12-28。96 个不同父文档，各取一页一题。没有使用模型预测、正确率、标签、题型或人工难度挑样。没有连接 GPU 或上传任何数据。此面板支持比较预先冻结的六套模型，六套重复使用同样 96 个来源，不增加独立样本数。

## 使用

推理侧只送 [doc_fresh96.zip](doc_fresh96.zip) 和 [doc_fresh96.json](doc_fresh96.json)。压缩格式为 ZIP_STORED，内含原始 PNG 字节，按旧读取器约定命名为 `0.jpg` 至 `95.jpg`。索引 `index.json` 为数组，每项含字符串页号 id、原图 sha 和一个元素的 qs 列表，题号为 `docfresh:官方题号`，q 为原问题。外部 JSON 在同项中增加从 0 起的整数 index。使用 Doc 提示模式和唯一问题索引 0。页号只在本面板内有效。原始面积最小 431,469、中位 3,798,540、最大 25,583,295 像素，真实视觉位置数按各模型预处理另记。

[标签](doc_fresh96.labels.json) 只留本机。[score_freshdoc.py](score_freshdoc.py) 支持 `score_id(key,text)`、`exact_id(key,text)` 和 `evaluate({qid:raw_answer})`。按旧项目口径 casefold、折叠空白，取多个标注中最佳 ANLS，严格大于 0.5 才给分，返回 0–1。命令行 `python -B score_freshdoc.py --pred predictions.jsonl` 每行含 id 和 pred，拒绝缺题、重复和额外题。失败或截断保留原分母，按既定规则处理，不按是否答对筛除。

| 文件 | SHA-256 |
|---|---|
| 无标 ZIP，38,062,532 字节 | `2a17bdb8e32dd701794f618dfe965fe4ea5943ddeabcf6949920234a7dd801d4` |
| 无标问题 JSON | `fc7a1e4dc187853c54f03c8956d679715ef94261c6d75dc576d085a1602fdfb7` |
| 本地标签 | `6b632ef88c5afb287fd57eb238dfb3305c46f63bf7030755c77daa3a40eb8c79` |
| [来源锁](doc_fresh96.lock.json) | `930a47ca59966466d8377e7f7f6ea5deeebfe6fa9459b6f93dbf6fa220ed6fd3` |
| [旧面板匿名父文档对照](old_doc_parent.json) | `89e941b2779bbcfc8ca317d5164d59d8551264d0ec36a73f1bc466891bcb4d93` |

## 新来源如何隔离

本机原有分片 1、2 在排除旧父文档和可能进入三问研究的来源后仅剩 82 个，故不混搭。根据[旧数据发布登记](../../../TrajKV/audit/a2/round7_doc_extra_official_metadata_v1.json)，从[同一公开版本](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e/DocVQA)选体积最小的额外分片 10，核对公开文件元数据与本地原件一致。原始 train-00010-of-00012.parquet 为 309,937,202 字节，SHA-256 为 `66ce2781f362621ca0bf32e55ba39a384708c76331b31aaee67a3bae19c5927d`。该文件含同分片其他记录和标签，仅供本地重建，不能放进推理输入。

- 全片 3,288 题、638 个 ucsf_document_id。先排除旧 validation 全部 938 父源，余 561 个。再排除旧训练分片 1、2 涉及的全部 1,135 父源，余 464 个。其中包含 [R4 新文档 32+72](../../新文档样本/docnew.lock.json) 全部 104 父源。
- 按 [R18 历史与预留防重投影](../../../baseline_matrix_v3/data/round18_doc_source_audit_v1/DOC_CANDIDATE_SOURCE_AUDIT_SPEC_v1.json) 排除 11 份身份清单中的 993 个父源，余 415 个。仅使用与标签正文分离的身份清单，未访问封存集原始内容。再排除 P179 最早 4,000 行的 661 个父源，余 402 个。
- 先按种子 `VisContract/R5/doc_fresh96/v1/20261228` 与父文档匿名字串排序，再在文档内按页编号的种子哈希决定一页，最后按问题 ID 的种子哈希决定一题。编码 SHA、RGB 哈希和 64 位 dHash 作为额外防重手段。与旧 280 个图像指纹、R4 104 图及本次已入选图要求 dHash 汉明距离大于 2，同时核对既有编码摘要。前 96 个候选未发生额外图片排除，入选集合先锁定后取问题，标签最后独立导出。
- 这里的“新”相对于上述可核清单。数据来自公开训练分片，不能推断预训练未见、其他机器所有历史绝对无交叉、无语义近重复或官方测试集成绩。

## 为什么旧 Doc-B 需要少算三页

[旧映射脚本](old_parent_map.py) 只取本项目 Base32/Base27 的首列页号和六模型 Cal/Val 的 qid、image 元数据。59 张图对应的是 P166 公开给旧研究的 validation，R5 称 Cal 指本次用途，不等于 P166 原名 calibration。用旧每页三道题的准确原文哈希，在官方验证索引中求三个哈希各自命中的 (父文档，原图 SHA) 集合的交集。59/59 页交集均唯一。另用旧 JPEG 文件名末尾的零基行号，对齐官方索引与旧的六个公开验证 Parquet 逐行投影的原生父文档 ID，177/177 条相符。没有使用预测值或导出题目、答案。匿名父源的定义是对原始 ucsf_document_id 的 UTF-8 字节取 SHA-256，与 R4 相同。

Doc-A 的 32 页来自 28 份文档，Doc-B 的 27 页来自 26 份，合并去重只有 52 份。六模型本次校准 12 页恰属 12 份文档。校准与 Doc-B 页号交集为 0，父文档交集为 2，涉及 Doc-B 的 3 页。按 [旧面板映射](old_doc_parent.json) 的 drop_val_qids 剔除 `docvqa_a54342e958de676c_q2`、`docvqa_dc8c21bca34dd5a2_q2`、`docvqa_e424616a4557cf1a_q2` 后剩余 24 页、24 份父文档。保留旧结果，并列事后父源隔离敏感性分析，不可追认原设计已经父源隔离。

对照表的 qid_to_parent 覆盖全部 177 旧题，page_to_parent 覆盖全部 59 页，image_to_parent 覆盖本次六模型共用的 Cal 与 Val 39 张图。重抽按来源聚类，先在源内汇总成对差值，再按父源有放回抽样。若保留原页均值为主估量，抽中的父源须携带全部页并按页权重求均值。不要静默换成文档等权。新 96 每源仅一页，页均值与父文档均值相同。

## 复核

本地从本目录运行 `python -B verify_freshdoc.py`。缺少公开分片时可先运行 `python -B fetch_freshdoc.py`。使用 Python 3.11+、requests、PyArrow 和 Pillow。[准备脚本](prepare_freshdoc.py) 与 [复核脚本](verify_freshdoc.py) 重建身份、样本锁、ZIP、问题和标签，已有同名文件如有差异会拒绝改写。本次通过独立父源核对、图像像素与归档核对、768 项 ANLS/精确匹配交叉检查及 5 项错误输入拒绝，未运行模型。
