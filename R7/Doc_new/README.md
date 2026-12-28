# R7 · DocVQA 新父文档单问留出

**共 96 个父文档、96 页、96 问。** 与 R5 三批和 R6 一批合计 480 个不同父文档、页面 docId、题号、图像 SHA-256 和 RGB 摘要。跨新旧批次图像最小 dHash 汉明距离为 6，新批内部为 3，与已登记全部历史 dHash 的最小距离为 4。选取未使用问题内容、参考答案或模型输出。这是从公开训练分片独立留出的项目确认材料，不能宣称官方测试集，不能排除开放模型预训练已见过其内容。

## 两个推理输入

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| [doc_new96.zip](doc_new96.zip) | 55,696,688 | 4b82a4e97bdbff20f6a781574fe7e60a0208193f61dcadc542dc72a1f58b173c |
| [doc_new96.json](doc_new96.json) | 16,253 | e5bd8cfb4a86dba7722480e0268d599901445317e0a64f02e1a9773f047992e2 |

推理端仅需这两份无标签文件。ZIP 内只有未压缩的 index.json 与 0.jpg 至 95.jpg，原始 96 张 PNG 保留原始字节，扩展名遵循旧接口。每图条目只有 id、sha、qs，单问只含 id、q，外部 JSON 每条多一项整数 index。题号为 `r7doc:原题号`。图像面积最小 1,452,712、中位 3,784,767.5、最大 37,967,016 像素，最大为索引 22 的 5282×7188 图像。

[原读取函数](../../R6/engine4.py)需要映射 `e.SETS['new']=('doc_new96','doc')` 后调用 `e.iterate('new',0,96)`。本地通过 AST 提取未修改的 iterate 函数，在这个目录实测完成全部 96 张图的解码、SHA 和 ID 对齐。尚未做服务器或模型执行。

## 本地生成、封存与验证

[公开 DocVQA 固定版本](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e/DocVQA) 的 train-00003-of-00012.parquet 共 327,482,106 B，SHA-256 为 9f05b9bb30aa9467178d7505757cd7582d07cb44d421e31556f8d27334642e42。该原分片含标签，只用于本地离线复算。不要将目录整体作为推理输入。

1. [fetch_new.py](fetch_new.py) 复用 R5 下载器，校验版本、长度和完整散列。本地已有正确分片时不下载。
2. [prepare_new.py](prepare_new.py) 依赖 [R5 已锁定的历史排除实现](../../R5/Doc_phase/prepare_phase.py)，用身份字段和图像选取。新分片 3,289 问、473 个父文档，去旧验证后剩 415，再排训练 1/2 后 403，R18 身份投影、P179 和整个旧训练 10 号分片未再剔除父文档。与旧四个输入归档逐图核对 SHA、RGB 和 dHash，排除图像完全相同、像素相同或与先前已登记 dHash 距离不超过 2 的候选。
3. 将父源标识先取 SHA-256，以种子 `VisContract/R7/doc_new96/v1/20261228` 按父源、页号、题号进行确定性散列排序。候选排名 41 与本批已接纳的排名 9 图片字节相同，跳过 41，取得 1–40 与 42–97。先写入 [selection.lock](selection.lock) 导出成员身份，其 SHA-256 为 5875f6f6aa84464938ed66d8c07a58c1c912e536ee7f33540aa28f3949e72511。随后才读取问题导出两份推理输入，禁止覆盖内容不同的既有文件。脚本不读取参考答案。
4. [score_new.py](score_new.py) 校验两份输入和成员锁后，从固定本地原分片按行号读取参考、核对父文档与问题，参考仅在进程内缓存，不写标签文件。沿用 [既有 ANLS](../../新文档样本/score_docnew.py)，大小写折叠并合并空白，对全部参考取最高的归一化编辑相似度，严格大于 0.5 才计分。`score_id(key, text)` 返回 0 至 1，`evaluate(predictions)` 要求 96 个完整题号。供本地实验使用时先锁定预测，再评分。

在本目录执行 `python -B score_new.py --verify`，可从候选组成、输入绑定和评分参考完整复核。自检已通过。评分 CLI 为 `python -B score_new.py --pred predictions.jsonl`，每行应含 id 和 pred，不接受漏题、重复 ID 或多余题号。没有在本次封存时评估模型成绩。
