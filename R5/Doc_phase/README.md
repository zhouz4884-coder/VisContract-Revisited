# Doc_phase · 接续原固定顺序的 96 个父文档

2026-12-28。在本机复用 [原来源锁](../Doc_holdout/doc_fresh96.lock.json) 和同一份 [train 第 10 分片](../Doc_holdout/train-00010-of-00012.parquet)。未运行模型、读取实验结果、连接服务器、下载或上传。新面板按原来 402 个合格父文档的固定顺序，取 **第 97–192 个，未跳项**。每个父文档一页、一道题。与前 96 个在父文档、页编号、原题号、原始图片摘要和 RGB 摘要上均无交集。此为同一公开 train 分片上按父来源分离的接续样本，不是官方测试集或分布外验证。

## 输入和本地评分

仅 [doc_phase96.zip](doc_phase96.zip) 和 [doc_phase96.json](doc_phase96.json) 用于推理。ZIP_STORED，内含 `index.json` 与 0.jpg 至 95.jpg，各图保留 PNG 原始字节。页号 id 为字符串，sha 是图像 SHA-256，qs 仅一条，含 id 和 q。外部 JSON 同内容并附整数 index。题号为 `docphase:原题号`，与旧包不能按裸页号连接。原图面积最小 581,532、中位 3,798,540、最大 8,844,696 像素。

[本地参考](doc_phase96.labels.json) 与 [score_phase.py](score_phase.py) 分开使用。函数 `score_id(key,text)`、`exact_id(key,text)`、`evaluate({qid:raw_prediction})` 与旧包一致。命令行 `python -B score_phase.py --pred predictions.jsonl`，每行一个 id 和 pred。使用 casefold、合并空白、在全部参考中取最高归一化编辑相似度，严格超过 0.5 才计分，范围 0–1。比较按 96 个父文档配对，模型和重复运行不增加来源数。

| 文件 | SHA-256 |
|---|---|
| ZIP，36,954,650 字节 | `83605dea573ea3ddc802211f6e922d7c5e24896acc99bcdb4ea11e02580212aa` |
| 无标问题 JSON | `1bf9d050d55cb70fc858c63a1eaa5467f29c3bcfa2edc1c33d7f945ac0f5ea4b` |
| [登记锁](doc_phase96.lock.json) | `d35b47cff41e6245e3b015d702b9187bf63543c1e85d937999a5f6141b61c62a` |
| 本地标签，4,447 字节 | `b62e8dee2cbb7dfa35dd12fc42a315409d9d1c48d39c92561f695b75ef46d1c3` |

## 排除与复算

[准备脚本](prepare_phase.py) 核验原脚本、原匿名父文档映射、原成员锁、原始分片 SHA 和历史投影。只读分片元数据，按原始 ucsf_document_id 去重，3,288 题计 638 个父源。排除旧验证父源后 561 个，排除旧训练 1、2 分片后 464 个，排除 R18 的 11 组仅身份投影后 415 个，排除 P179 旧登记后 402 个。旧 Doc-A、Doc-B 的 52 个父文档和 R4 104 个独立父文档均包含在上述排除范围。未读取封存原件或重跑旧面板映射。其余边界同 [原协议](../Doc_holdout/README.md)。

按原种子和相同的父文档、页、原题号散列规则，保留原图、RGB 与 64 位 dHash 汉明距离不大于 2 的排除逻辑。先从第一名复算，逐项比对旧锁前 96 条，再继续选取下一组。两个 96 之间未清空任何去重集合。锁定前没有读取题目正文、参考答案或模型输出。先完成输入 ZIP 和问题清单，再按锁单独提取参考。没有更改原批次文件。

在本目录运行 [verify_phase.py](verify_phase.py) 可重做上述核查。已重建数据逐字节一致，以独立的页及问题联合排序核对 192/192 条，逐图复核原始和解码后 RGB 摘要，并通过 768 项 ANLS/EM 计分对照和 5 项异常输入拒绝测试。脚本默认遇到原记录或输出内容变化会中止。
