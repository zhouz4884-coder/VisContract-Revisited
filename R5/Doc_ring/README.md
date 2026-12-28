# Doc_ring 的 96 个新父文档

**原候选第 193–289 名，排除第 217 名。** 在原 402 个父源的固定排序上，按原去重规则合格的第 193–288 个父文档各取 1 张原图和 1 道题，共 96 问。与前两批合计 288 个不同父源、页编号、原题号、图片 SHA-256 和解码后 RGB 摘要。新批和前两批间最小 64 位 dHash 汉明距离为 4。与旧训练及验证材料的隔离以已登记的历史来源和身份投影为限。它属于同一公开 DocVQA train 分片，未检验跨来源分布迁移。

**为什么补第 289 名。** 原候选第 217 名与第 178 名（第二批下标 81）父源不同，原始字节、RGB 摘要均不同，dHash 汉明距离恰为 2。原规则排除距离不大于 2 的可疑近重复，触发后跳过整份父文档，不在该父文档内另选题或页面。第 218 名对应新批下标 24，第 289 名对应下标 95。这是按原阈值的保守排除，不能断定两图实际相同。第 217 名是本次唯一跳过的候选。成员在读取题文与答案前锁定，选择过程未用模型输出。

## 交付与接口

推理只需 [doc_ring96.zip](doc_ring96.zip) 和 [doc_ring96.json](doc_ring96.json)。ZIP 不压缩，内含 `index.json` 和 `0.jpg` 至 `95.jpg`。96 张图沿用原始 PNG 字节，文件扩展名为既有加载器约定。面积最小 624,608，中位 3,798,540，最大 5,380,956 像素。内置索引每项只含 `id`、`sha`、`qs`。外部 JSON 多一个整数 `index`。问题 ID 为 `docring:原题号`。按完整题号或图像摘要匹配，不能跨批按裸下标配对。

[score_ring.py](score_ring.py) 只在本地运行，提供 `score_id(key, text)`、`exact_id(key, text)`、`evaluate({qid: prediction})`。首次评分核验输入和 [train 第 10 分片](../Doc_holdout/train-00010-of-00012.parquet)，按固定行号从本地读参考后在进程内缓存。目录里没有单独的参考文件。评分复用[既有实现](../../新文档样本/score_docnew.py)，按 casefold 与合并空白归一化，取多个参考中最大的编辑相似度，严格超过 0.5 计入 ANLS，返回值 0–1。

在此目录运行以下命令。第二条接收每行含 `id` 和 `pred` 的 JSONL 文件。

```powershell
python -B score_ring.py --verify
python -B score_ring.py --pred predictions.jsonl
```

## 固定顺序和核验

沿用 [Doc_holdout 锁](../Doc_holdout/doc_fresh96.lock.json)、[Doc_phase 锁](../Doc_phase/doc_phase96.lock.json) 和 [原排除实现](../Doc_phase/prepare_phase.py)。原始 3,288 题有 638 个父源，依次排除旧验证、训练 1/2 分片、R18 身份投影与 P179 后剩 561、464、415、402 个。旧 A/B 的 52 个父源与 R4 的 104 个父源都在排除范围内。复核过程只读已有元数据与排除投影，没有打开封存原件。以 `VisContract/R5/doc_fresh96/v1/20261228` 为种子，父源哈希排序、页与题号选择均用原规则。按前两批锁核对前 192 个位置后，继续沿用历史图片去重集合。评分器的 `RANKS`、`ROWS` 和摘要常量构成此批登记。

| 核验项 | SHA-256 |
|---|---|
| ZIP，34,385,408 B | `f3a789177accc7e8d08e33d9388499ef4f224f4a54d67234d44b61fb67f3ae49` |
| 问题 JSON，16,628 B | `0c045a641075d6ce5d88e64796e50b9c2996bfbbafac08849dd5fae71c913f0c` |
| 402 个父源的原始顺序，按原脚本 enc 编码 | `83d1ebff9c030be82838cb68e82805d04d15eae7286291c0265d3d2ee32373d0` |
| 96 个父源摘要的顺序，按 enc 编码 | `e970c395777fbf42febc0f95e7ff33fdd83126df5f7e4cb99f95be3dfdf29c87` |
| 参考映射，按 enc 编码 | `089ad83c3a42bf1edb2967b754a745c1dff205400f8ed96b226243e2832fb256` |
| 本地评分器 | `2bf88f21df02f6be542e1ebc2892f0bbb1ba33696ddfbcac1d72b1bede6bba12` |

已执行 `--verify`，另从原分片按锁定行号重建 ZIP 和 JSON，逐字节相同。与旧评分代码独立对照 768 组 ANLS、EM，拒绝 5 类异常输入。验证只用合成预测和本批参考。未运行模型或连接服务器。
