# R6 Doc_test 的 96 个新父文档

**固定候选排序第 291–386 名，连续 96 个。** 复用 R5 的同一公开 DocVQA train 分片与原有 402 个候选父源的顺序。第 290 名与原第 265 名（Doc_ring 下标 71）父源、原图字节、RGB 摘要均不同，但 64 位 dHash 完全相同，按原汉明距离 ≤2 的排除规则跳过整份父文档。之后 96 名未再跳项。更早的第 217 名已在 R5 因与第 178 名距离 2 被排除，本轮复算也触发了这项排除。

新批包含 96 个不同父文档，各取 1 张图、1 个原始问题。与 R5 三批合计 384 个不同父源、页编号、原题号、图像 SHA-256 和 RGB 摘要。新批内部最小 dHash 距离为 8，与 R5 三批最小距离为 3。新批和旧批按父文档隔离，仍来自同一分片。用于同分布的新父文档检验，不能代表官方测试集成绩。未查看模型预测或 R6 实验输出，未接触服务器，未上传任何文件。

## 推理和评分

只使用 [doc_test96.zip](doc_test96.zip) 与 [doc_test96.json](doc_test96.json) 做推理。ZIP 未压缩，含 `index.json` 和 `0.jpg` 至 `95.jpg`。全部图片保留原始 PNG 字节，扩展名沿用加载接口。面积最小 318,990，中位 3,798,540，最大 4,152,486 像素。内置索引每项为 `id`、`sha` 和仅含一问的 `qs`，题号为 `r6doc:原题号`。外部清单多一个整数 `index`。包中不含标签。

[score_r6doc.py](score_r6doc.py) 在本地提供 `score_id(key, text)`、`exact_id(key, text)` 和 `evaluate({qid: prediction})`。首次调用时，评分器核验两份输入、[原始分片](../../R5/Doc_holdout/train-00010-of-00012.parquet)、固定行号、父源和参考映射的 SHA-256，仅在进程内缓存 96 问的参考。使用[既有 ANLS](../../新文档样本/score_docnew.py)，casefold 并合并空白，在所有参考中取最大的归一化编辑相似度，严格超过 0.5 计分，范围 0–1。完整批评分拒绝遗漏和额外题号。模型、策略或重复次数不能增加独立父源数。

在本目录执行以下检查。第二条命令接收每行一个 id 和 pred 的 JSONL 文件。

```powershell
python -B score_r6doc.py --verify
python -B score_r6doc.py --pred predictions.jsonl
```

## 去重与复算

沿用 [第一批锁](../../R5/Doc_holdout/doc_fresh96.lock.json)、[第二批锁](../../R5/Doc_phase/doc_phase96.lock.json)、[第三批顺序与行号](../../R5/Doc_ring/score_ring.py) 和 [原排除实现](../../R5/Doc_phase/prepare_phase.py)。源分片共 3,288 个问题、638 个父源。依次排除旧验证集、旧训练 1/2 分片、R18 的身份投影、P179 后剩 561、464、415、402 个。旧 A/B 52 个父源和 R4 104 个父源均在排除范围内。只读取历史登记的身份投影，没有读取封存原件。

父源、页与题号依次使用原哈希顺序。先用父源及页号、题号元数据和原图去重，校验前 288 条。原种子为 `VisContract/R5/doc_fresh96/v1/20261228`。本次候选登记摘要在读取问题和答案前固定为 `5fda73e286a6af2da8f00263478016fd57f9a11b49ea383d90119ead1f4082c5`，范围为按顺序使用原脚本 enc 编码的 index、eligible_rank、parent、row、docId、page、qid、sha、rgb、dhash64、wh、format、bytes。输入导出后才读取参考。评分器中的 `RANKS` 和 `ROWS` 分别是从 1 计的父源候选排名及从 0 计的原分片行号。

已执行 `--verify`，从原分片按固定行号重建 ZIP、JSON，逐字节相同。另与旧计分实现比较 768 组 ANLS 与 EM，5 类异常输入均被拒绝。独立读取以下 10 个历史无标图包参与图像对照，无原图 SHA 或解码 RGB 完全相同的图片。dHash 对近重复的识别有限，距离 3 的候选按冻结规则保留。

| 旧图包 | 图片数 | 新批对该包的最小 dHash 距离 |
|---|---:|---:|
| Doc_holdout / Doc_phase / Doc_ring | 96 / 96 / 96 | 3 / 4 / 3 |
| Docnew 开发 / 确认 | 32 / 72 | 8 / 3 |
| ChartQA 验证 / 后续 | 128 / 192 | 9 / 10 |
| TextVQA 开发 / 确认 | 48 / 96 | 9 / 9 |
| InfoVQA 开发 | 48 | 12 |

| 文件或元数据 | SHA-256 |
|---|---|
| ZIP，39,365,907 B | `2d20f835ee2a2d4a05cb6e4ae488e05bcc7bc08d9db66f0254f9a6f863f412c4` |
| 问题 JSON，16,868 B | `b90bc3f28e07b2982a5f64f6f020415e2144f99095b415c481e6b194e9cff9b2` |
| 原候选 402 个父源顺序 | `83d1ebff9c030be82838cb68e82805d04d15eae7286291c0265d3d2ee32373d0` |
| 96 个父源摘要的顺序 | `f403af7b5a55c656d55678208f4194c448e5d309b5452a85af266a83e4c45636` |
| 参考映射 | `80496aae2b13aef371a9523e59667f7fd2de9a73c0911f7ff519faee18209dbb` |
| 评分器 | `bc8ba091f9c1879c1c00430fec852f41c4a1747aa896214cb0cacc77b8146ae6` |
