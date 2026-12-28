# 第二任务 · TextVQA 同图双问

2026-12-27，已有公开验证集的派生子集。48 张图、每图两问用于开发，另 96 张图在开发前独立登记。按原锁导出了确认集。此处只准备并核验数据，未读取开发输出、运行模型或外发数据。

## 确认集 · 原 reserve 的 96 张图

仅 [textvqa_confirm96.zip](textvqa_confirm96.zip) 可作推理输入。30,463,140 字节，SHA-256 为 `9d72f7e87dba2b1a878d09a158ee7c57fbe0f0ef10db03664ec6dd54269ca769`。原图为 96 张 JPEG，页号重新从字符串 `"0"` 到 `"95"`，每图两问。按原 [来源锁](sources.lock.json) 的 reserve 顺序逐项导出，未重抽、换序或筛答案。和开发集之间来源、图片字节 SHA-256、问题 ID 三种交集均为零。两个 ZIP 的页号会重复，结果应按完整问题 ID 关联。

本地 [确认集十票标签](textvqa_confirm96.labels.json) 有 192 个问题，27,721 字节，SHA-256 为 `1f2af152c9bbbd7c4424fbf0e6476ba89c91a59ae38663f8dd4e68dc0621747b`。[评分模块](score_confirm96.py) 通过 `from score_confirm96 import score_id, evaluate` 使用。命令行只需 `python -B score_confirm96.py --pred predictions.jsonl`，每行一个含完整 `id` 和原始 `pred` 字符串的对象，共 192 行。输入输出与下文开发集相同，计分为 0–1。

用 `python -B prepare_confirm96.py` 重新核验原登记及无标签归档，用 `python -B score_confirm96.py --labels` 单独核验标签。执行 [verify_confirm96.py](verify_confirm96.py) 可完成全套复核。已通过第二次导出逐字节比对、图像解码、独立定位表、1,536 项原版 MMF 交叉评分、11 档票数与 7 项异常输入测试。确认数据只用于冻结后的比较。未提供预测时不计算模型效果。

## 开发集 · 48 张图

**使用 [textvqa_dev48.zip](textvqa_dev48.zip) 作为唯一推理输入。** 11,811,726 字节，SHA-256 为 `a7390cef4c681cfeb0e6213834c3b2c25a7d4185fafc6d12c15049d6430caaa0`。ZIP_STORED，无目录。内含 `0.jpg` 至 `47.jpg` 的原始字节和 `index.json`。数组的每项为 `{"id":"0","sha":"原图SHA256","qs":[{"id":"textvqa:validation:题号","q":"原始问题"}, ...]}`，每个问题 ID 只出现一次。图像完整性、题目哈希、PIL 解码和归档 CRC 均已核实。

[独立标签](textvqa_dev48.labels.json) 只供本地评分，按问题 ID 映射为十个原始标注答案，保留重复票。不要把标签、登记表或整个目录交给推理端。标签 SHA-256 为 `e946e0b7af488394719d38dc019fd24e13233a3cf2ba04a05122369474834b9b`。脚本除当前目录外仅读取既有本机文件。

## 使用

从本目录运行 `python -B verify.py` 可重建并校验相同内容。单独打包用 `python -B prepare.py`，单独导出已登记开发集的标签用 `python -B score_textvqa.py --labels`。已有文件内容不一致会报错，不覆盖。打包与校验依赖 Pillow，评分依赖 NumPy 及本机 [MMF 的锁定移植](../../baseline_matrix_v3/code/vendor_textvqa_metric.py)。直接评分无需图像模型。

```python
from score_textvqa import score, score_id, evaluate

soft = score_id(question_id, raw_answer)
soft_again = score(raw_answer, ten_reference_answers)
result = evaluate({question_id: answer for question_id, answer in all_96_pairs})
```

或运行 `python -B score_textvqa.py --pred predictions.jsonl`，每行 `{"id":"完整问题ID","pred":"完整原始回答"}`。题号按 ID 连接，不能用页号代替题号。命令行会拒绝少题、重题、多题。失败和截断应按实验协议另行保留，避免删条抬分。分数 0–1，不自行截首词或去单位。遵循 MMF [规范化](https://github.com/facebookresearch/mmf/blob/72f898ec35af86567423c7a019dd1dc5175d1a5a/mmf/datasets/processors/processors.py) 和 [十票留一](https://github.com/facebookresearch/mmf/blob/72f898ec35af86567423c7a019dd1dc5175d1a5a/mmf/utils/m4c_evaluators.py)，0、1、2、3、≥4 张匹配票分别得 0、0.3、0.6、0.9、1。本机运行 [verify.py](verify.py) 在锁定原版函数上通过 768 个交叉检查、11 档投票、6 项异常拒绝。这是工具校验，未测模型效果。

## 为什么选这个任务

TextVQA 测自然照片中的文字，和旧文档页的图像分布不同。优先用同图独立问题检验固定视觉存储能否支持不同读出，避免将新问题中来自前文的提示当成视觉记忆。[历史登记](../../baseline_matrix_v3/docs/DATASET_REGISTRY_v3.md) 显示 InfoVQA 的既有固定 500 题已经触及全部 500 个图像源。ChartQA 虽有题目登记，本机未核实足量原始图像，微型夹具不纳入。

数据沿用 [本地原件清单](../../TrajKV/data/textvqa_validation_pinned/manifest.json) 对应的 lmms-lab-encoder/textvqa，revision `9c0699cd19768ac5ab97568f6b3cbac4c0062884`。5,000 题、3,166 个 image_id 和 3,166 个不同原图哈希，恰有两道不同问题的图共 1,834 张。仅按来源、原图和问题身份筛选，不用答案、分数、模型预测、OCR 内容或图片质量。按下列顺序逐项排除，数量不重复扣减。

| 排除项 | 剩余图数 |
|---|---:|
| 旧 VisContract 本地 TextVQA 的全部 641 个 ID，已核 P93 三份登记一致 | 1,475 |
| 另一个课题全部 250 个 TextVQA 来源，包含开发、确认和封存 | 1,273 |
| 旧矩阵固定 500 来源，重算公开哈希次序并与旧登记核对 | 1,060 |
| TrajKV 的 round5_text64 图像清单 | 1,028 |
| round6_text256 图像清单 | 908 |
| textvqa_future256 图像清单 | 805 |

[来源锁](sources.lock.json) 仅含摘要及计数。按固定字符串 `viscontract-research-20261227/textvqa/v1` 与来源哈希排序，前 48 个开发，再 96 个预留，双问独立哈希决定次序。预留登记时仅使用 ID 和哈希元数据，未读取其答案挑题。来源锁 SHA-256 为 `e1978311fd5fad6eb5c3b7d50b1cfbeab85c06f05c782b902a33085b92ab06f9`。历史 [M1 原生参考](../../baseline_matrix_v3/docs/MILESTONE_M1_FP16_ALL4_FULL_REFERENCE_v2.md) 曾运行完整验证集。因此可报告对上述明确名单无交集和本课题分离，不能声称全项目从未使用、基础模型未见、无近重复或完整标准测试成绩。

## 解释范围

固定建库表示、提示模板、实际存储和解码条件，在同一张图上将两次问题分别从同一视觉缓存独立启动。没有根据第一问输出改变第二问。双问是两次独立使用场景，统计单元为图。若另测连续对话，把前文是否存在、是否逐方法生成单独列组。主对照使用相同视觉码流全读。记录图均分、第二问、原生满分变失分与反向变化、费用和失败。判定精度差用同图配对的两问平均差，图级重采样；不得把 96 题当 96 张图。举例，若图级配对差标准差为 0.15，48 图与 96 图的正态近似 95% 区间半宽分别约 4.24、3.00 个百分点。这个例子用于规划，真实精度取决于观察到的差值分布。只有在确认前冻结比较、容忍界与失败处理，才考虑打开预留。
