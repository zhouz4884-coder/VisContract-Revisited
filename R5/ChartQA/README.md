# ChartQA 验证集上的跨模型检查

**可用文件是 [chartqa_val128.zip](chartqa_val128.zip)**。128 张去重图各取一题，人工、机器生成各 64。压缩包共 5,590,065 字节，SHA-256 为 `6f588d6cfe9978a13a52ca5b8691a4de6122b31957b4d6aeed58c5c2881d408d`。无标签包只含 `index.json` 和以序号命名的 128 张原图。**其余文件留在本机，特别是两个原始 Parquet 和独立标签文件。** 未运行任何模型，未向外发送样本。

建议把它用作 ChartQA val 互异图子集，检验其他任务上确定的规则能否迁移。若在此重新做校准，可预先固定前 12 张为校准、后 116 张为检验，每组分别为 6、58。按实际使用的样本划界，切勿把调参或看过结果的图再算作独立验证。本次只抽取官方 val，未核验其与模型预训练、训练集或其他项目数据之间的近重复。抽样分布按图去重，不能当作全量 ChartQA test 榜单成绩。

## 来源与许可

作者在 [ChartQA 仓库](https://github.com/vis-nlp/ChartQA#chartqa-dataset) 链接了 [ahmed-masry/ChartQA](https://huggingface.co/datasets/ahmed-masry/ChartQA/tree/main/data)。本地用其 val 分片为主，另取 [HuggingFaceM4 镜像](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/main/data) 交叉核验。两份公开数据卡均标注 GPL-3.0，仓库也提供 [GPL-3.0 原文](https://github.com/vis-nlp/ChartQA/blob/main/LICENSE)。按第 2 节的内部使用条件，本次只在本机取数和制作评测输入。未核验各上游图表的第三方再发布权利。论文引用 Masry 等人的 [ACL Findings 2022 原文](https://aclanthology.org/2022.findings-acl.177/)，如需公开复现优先提供哈希、选择脚本和原始数据链接。未取 lmms-lab 的 test 分片。

| 来源 | 固定版本 | 字节 | 分片 SHA-256 |
|---|---|---:|---|
| 作者 | [af8b6f5](https://huggingface.co/datasets/ahmed-masry/ChartQA/tree/af8b6f5c08c95085271561c2a3f9d15f2b5a9031/data) | 50,238,778 | `46ee830d03a1f288ef21be3d8d149d307cbf09404f9e056906169e617679fb09` |
| M4 | [b605b6e](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5/data) | 50,225,558 | `de58d649aaac8343e6a3fa5ab362a0458d5b5374f4112a95fea5d1d9253dd86e` |

两份分片共 100,464,336 字节，匿名公开读取。1,920 行图像字节、来源组、题文和参考答案按原顺序完全相同。作者 human 和 augmented 对应 M4 的 0 和 1。每组 960 题，人工组 479 张不同像素图、生成组 680 张，104 张跨组重现。全体有 1,056 个文件名，只有 1,055 张不同像素图，故按文件名去重不够。

## 选择规则与包格式

1. [prepare.py](prepare.py) 排序前只物理读取图像、图名和来源组。用图像宽高的两个大端 32 位无符号整数及解码后 RGB 字节计算 SHA-256。固定前缀 `chartqa|val|128|v1`，组内按前缀、img、组名和像素哈希用竖线连接后的 SHA-256 升序抽取。
2. 从 human 开始与 generated 轮流取图，全局跳过用过的像素。每张图内按同前缀、question、组名、像素哈希、零起始分片行号所组成的哈希取最小者。先写 [不可变抽样清单](chartqa_val128.lock.json)，后投影题文，未读取任何模型结果。独立的 [export_refs.py](export_refs.py) 仅在清单和 ZIP 哈希均已锁定后才投影参考答案。
3. `index.json` 为数组，行只有 `id`、`sha`、`qs`。图号是字符串 0 到 127，偶数为人工题，奇数为生成题。每行 `qs` 仅一项，含 `id` 和原始 `q`。题号用 `chart:val:XXXX` 表示源行号，评分按题号连接。R4 的读取器按 `id.jpg` 找图并用 PIL 识别内容，所以原始 PNG 字节原封不动地保留在这个成员名下。没有有损 JPEG 转码。128 个成员均已重开、核对字节和像素哈希。

## 离线评分

[论文第 5.1 节](https://aclanthology.org/2022.findings-acl.177.pdf) 用 5% 相对容差评数值，用匹配评文本。[原仓库 VL-T5 说明](https://github.com/vis-nlp/ChartQA/tree/main/Models/VL-T5#prediction) 特别提醒其推理代码回报 exact accuracy，论文的 relaxed accuracy 需另算。[score_chart.py](score_chart.py) 主字段 `mean` 复现 [lmms-eval ChartQA 函数](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/chartqa/utils.py) 的具体处理，分数为 0 至 1，另报 human、generated、逐题和严格原串 exact。百分制乘 100。

- 两侧都可解析且参考非零时，绝对误差除以参考绝对值，允许恰好 5%。末尾百分号会转换成小数，25% 对 0.25 匹配，对 25 不匹配。
- 数值无法解析或参考为零时退回小写字符串完全一致。0.0 对 0 不匹配。不会移除千位逗号、单位或解释文本，不给列表重排。原始实现使用浮点数，边界值可能有舍入差异。
- 主字段不额外去掉预测首尾空白，另报 `qwen_strip` 对应 [Qwen-VL 固定版本](https://github.com/QwenLM/Qwen-VL/blob/34b4c0ee7b07726371b960911f249fe61b362ca3/eval_mm/evaluate_vqa.py#L113-L157) 先 strip 预测的区别。两者都区别于原串 exact。请统一推理提示、解码和后处理后再作比较。

输入 UTF-8 JSONL，每行含字符串 `id` 和 `pred`，其中 id 为实际题号。默认全量，可限定半开区间，输入须恰好覆盖指定题号。遗漏、重复或多余都会报错。可直接调用 `score_id(question_id,prediction)` 或 `evaluate({qid:pred},start=0,stop=128)`。

```powershell
python -I -B score_chart.py --self-test
python -I -B score_chart.py --pred predictions.jsonl
python -I -B score_chart.py --pred heldout.jsonl --start 12 --stop 128
```

本机从原始文件重复构建两遍，ZIP、清单与标签文件的字节哈希均一致。评分仅用 Python 标准库，通过 13 个边界用例、答案原串自评分、空串、子集平衡和缺失检查。以下命令在此目录执行，已有文件会核对哈希，发现冲突就停止。实测环境为 Python 3.13.5、pyarrow 24.0.0、Pillow 11.1.0、requests 2.32.3。未加载任何远程可执行脚本。

```powershell
python -B fetch.py
python -B prepare.py
python -B export_refs.py
python -I -B score_chart.py --self-test
```

