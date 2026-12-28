# ChartQA val 新留出 192 图

**推理只用 [chart_fresh192.zip](chart_fresh192.zip) 和 [chart_fresh192.json](chart_fresh192.json)。** 每图一问，人工和自动生成各 96 题，顺序交错，偶数图号为人工。标签文件仅供本机 [score_fresh.py](score_fresh.py) 使用，不进入模型输入。没有运行模型或调用远端服务。

## 与先前样本的隔离范围

沿用[原先的来源与评分口径](../ChartQA/README.md)，复用已核验的 [作者 val 分片](https://huggingface.co/datasets/ahmed-masry/ChartQA/tree/af8b6f5c08c95085271561c2a3f9d15f2b5a9031/data) 与 [M4 镜像](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5/data)。两个 Parquet 是完整的公开候选池。排除范围为原目录唯一的样本包 chartqa_val128.zip 及其所有同图别名。既有图像和校准、推理、任务结果均不参与排名，旧样本身份仅用于排除。

- 总计 1,920 条题图记录，按 RGB 像素去重后 1,055 张原图。原包 128 张图关联 264 条记录，其中 136 条为同图的其他问题。全部排除后剩 1,656 行、927 张不同像素图。
- 剩余人工组可选 401 图，生成组 600 图，有 74 张图同时出现在两组。交错取图时全局去重。新包内部有 192 个不同的源行号、图名、字节摘要、像素摘要及问题 ID。
- 独立核查重开新旧包的所有成员，并核对作者分片的对应行。新旧样本在上述五项的交集大小全为零。两个输入包的图号各自从 0 开始，图号是包内索引，跨包连接应使用题号和源身份。
- 这里只排除确切同图和同名来源。未判定重绘、相近图表或预训练内容。该分层子集来自作者 validation，不能作为官方 test 分数。

## 冻结与复现

[plan.json](plan.json) 先于新样本选择写入，锁定原包、旧清单、两份公开分片的 SHA-256 及排序规则。按图像原尺寸的两个 32 位大端整数和原图 RGB 像素字节计算 SHA-256，逐组按固定前缀、组名及像素摘要的哈希排序。每幅图内部根据同一排序规则和原始行号选择一题。先保存 [chart_fresh192.lock.json](chart_fresh192.lock.json)，才加载题文。标签由独立程序在验证已冻结的三个文件后单独导出。全程不读任何模型输出。

ZIP 根目录为 index.json 及 0.jpg 到 191.jpg，图像沿用作者原始 PNG 字节，后缀沿用 R5 的读取约定，使用 PIL 按内容解码。内部数组每项是 id、sha、qs，独立问题 JSON 每项是 index、id、qs，均按同一顺序。题号形如 `chart:fresh192:XXXX`，末尾四位为原始行号，图号是数字字符串，index 是整数。

| 文件 | SHA-256 |
|---|---|
| plan.json | `547e603087f2013713f23426564cb0b296e01205ed043051678eb2ff67735b3b` |
| chart_fresh192.zip | `7ea2e1f48775cbe35ae5158ef9104121f8af850649b639f05fba6b6785362b78` |
| chart_fresh192.json | `84075d25f359c9480ddb52c06b705bfe374977789ce368cf80766f89c684dde9` |
| chart_fresh192.lock.json | `8e93a7c3003f25e2b19033abbf25aad165f661ffa64bd4338d2fce5d6c12f8b6` |
| chart_fresh192.labels.json | `f3241fb24d70ff0c86c64ebfe36c3711e5bb939c649ce556537d4b2e058b681a` |

在本目录运行以下命令。重建只读相邻 ChartQA 目录中的原包、锁及公开分片，验证另读取原评分源码。需要 PyArrow 和 Pillow。已有文件只核对，不覆盖。两次构建字节一致。

```powershell
python -B prepare_fresh.py
python -I -B verify_fresh.py
python -B export_fresh.py
python -I -B score_fresh.py --self-test
```

## 本地评分及使用说明

`score_id(question_id, prediction)` 接受问题 ID 与原始预测字符串，返回 0 或 1。完整评估可用 `python -I -B score_fresh.py --pred predictions.jsonl`。每行须有 id、pred 两个字符串字段，覆盖全部题号且无重复。可用 --start 和 --stop 指定半开区间，仅接受该段的预测。输出 mean 和分组均值是 0 至 1 的宽松准确率，另报严格原串 exact 和 qwen_strip。独立核查比较了 5 个核心函数的 Python 语法树，与原包评分行为一致。

沿用 [ChartQA 论文 §5.1](https://aclanthology.org/2022.findings-acl.177.pdf) 的数值相对容差 5%，具体复用 [lmms-eval 规则](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/chartqa/utils.py)。末尾百分号转小数，无法解析或数值参考为零时回退到小写字符串相等。主口径不额外剥离空白。

作者和 M4 的公开数据卡标注 GPL-3.0，详见[原仓库许可证](https://github.com/vis-nlp/ChartQA/blob/main/LICENSE)。本轮仅本地研究使用，未核实原图所涉第三方再发布权。引用请注明 [Masry 等，Findings of ACL 2022](https://aclanthology.org/2022.findings-acl.177/)。如需对外提供复现信息，优先给出公开来源、排序规则与摘要，并另核许可。

