# R6 图表问答留出样本

[chart_test96.zip](chart_test96.zip) 含 96 个图像成员与 index.json，[chart_test96.json](chart_test96.json) 单独保留题文。每张图一问，人工与机器生成各 48，偶数图号为人工，奇数为生成。**来源为 ChartQA validation，文件名中的 test 仅指项目内部留出用途。** 未使用正在运行的实验、预测、分数或任何模型结果，未连接 GPU 或服务器。

## 身份隔离与选择

使用 [作者原始验证分片](https://huggingface.co/datasets/ahmed-masry/ChartQA/tree/af8b6f5c08c95085271561c2a3f9d15f2b5a9031/data) 与 [M4 公开镜像](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5/data) 在 [R5/ChartQA](../../R5/ChartQA/README.md) 的原有本机副本。以该目录原始 128 图与 [R5/ChartQA_holdout](../../R5/ChartQA_holdout/README.md) 的 192 图共同作为排除表。

1. 在读取候选图之前固定 [plan.json](plan.json)，包含两个原始分片及两份旧 ZIP 与锁的不可变哈希、两组顺序和哈希排名规则。先投影 image、imgname、来源组，旧包只使用身份信息。
2. 对图像尺寸按宽高两个大端 32 位无符号整数编码，后接解码 RGB 像素行优先字节，再取 SHA-256。只要候选原始行号、原图名、原始图像字节哈希或像素哈希之一与任一旧包匹配就排除。1,920 条题图中排除 632 行，含 320 张旧图的另 312 道问题。剩 1,288 行、735 张不同图。人工池 295 图、生成池 488 图，交集 48 图。
3. 固定前缀 `chartqa|val|r6chart96|v1`。按组对图像哈希做固定哈希排序，交错选取时全局去重。组内同图多题按前缀、组、像素哈希和原始行号的哈希排序取首题。先落盘 [抽样清单](chart_test96.lock.json)，后读取原题。独立程序在验证冻结清单和两个输入文件后投影所选题的标签，仅保存到本机。
4. [校验脚本](verify_r6chart.py) 重新打开三个包的 416 张图，核对公开原分片逐行图像字节、原尺寸像素、题文、来源、类别和全局唯一性。两份旧包彼此无重叠，新包与旧包并集的题号、原始行号、图名、像素及文件字节交集也全为零。未检验重绘近重复、相似题文或预训练重叠。

## 输入与评分

ZIP 根目录为 0.jpg 到 95.jpg 及 index.json。沿用旧容器命名，保留原 PNG 字节，PIL 从内容解码。index.json 为列表，成员保留 id 字符串、sha 和 qs，后者仅一项 id。题号 `r6chart:XXXX` 以零起始原始分片行号编码。独立题目清单按同一顺序提供 index 整数、id 字符串和含 id、q 的 qs。这样图像包不带题文，两个推理输入均无标签。跨包不要用从 0 重置的图号作为源图身份。

**本地评分**使用 [score_r6chart.py](score_r6chart.py) 中的 `score_id(key, text)`，key 为完整题号，text 为预测字符串，返回 0 或 1。整批输入每行一个 JSON 对象，id 为题号，pred 为预测，执行 `python -I -B score_r6chart.py --pred predictions.jsonl`。mean、human 和 generated 的分数为 0 至 1，另报 exact 和 qwen_strip。主口径沿用 [ChartQA 论文 §5.1](https://aclanthology.org/2022.findings-acl.177.pdf) 及 [lmms-eval 实现](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/chartqa/utils.py)。非零数值相对容差不超过 5%，百分号转换成比例，参考为 0 或解析失败时按小写文本相等。核心评分函数语法树与原包一致。标签只存 chart_test96.labels.json，不送入推理。

## 复算

在本目录执行。重建需要 PyArrow、Pillow，独立评分只用标准库。重复构建先比对原文件，如有差异即停止，原件不覆盖。

```powershell
python -B prepare_r6chart.py
python -I -B verify_r6chart.py
python -B export_r6refs.py
python -I -B score_r6chart.py --self-test
```

| 文件 | SHA-256 |
|---|---|
| plan.json | `7a880c9b1825085f0115e34cabedfde0b3d9aae5056b3d4358bdd5a87b1da937` |
| chart_test96.lock.json | `f1b0d7ae9e025b822d869029572f677aa3825818dc0fecbc00eb1c0223124a4c` |
| chart_test96.zip | `f0930cbe34d9ff3a8a2793483d44babb7d4aee1e572bc811814161e237e642ba` |
| chart_test96.json | `468af404ba6c8cba7fa2e0bf30a24ed5e2a32628d37f3a347059434ab9297957` |
| chart_test96.labels.json | `812d0de99fd6ae6c989bd2ca9c7d87c22b44cba14a72952485a59cf7f9343515` |

公开数据卡标注 GPL-3.0，见[作者许可证](https://github.com/vis-nlp/ChartQA/blob/main/LICENSE)。内部研究使用，未核验第三方原图再发布权。论文请注明 [Masry 等，Findings of ACL 2022](https://aclanthology.org/2022.findings-acl.177/) 及本子集的抽样口径。

