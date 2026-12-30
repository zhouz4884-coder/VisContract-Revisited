# R13 F01 公开复核入口

从[研究报告](summary.zh.md)开始。[自动判决](stats/results/verdict.json)为统计程序原始输出，[研究判断](verdict.json)保留了判决、限制和原始锁摘要。原协议及代码按运行时版本保存，公开版另有独立的复核入口。

## 核对已发布结果

在本目录运行 `python -B public_recompute.py`。需要 Python 3.10 以上、NumPy 和 pandas，无需 GPU、模型权重、问题或答案。程序校验[公开清单](sha256.json)和[索引](evidence_index.json)，从匿名数值记录重建对照资格，核对 3,360 个实际单元、两布局收费、并列反转、四族统计和 50,000 次配对重抽的预测重拟合。临时结果与发布版本逐项比较。

| 读者问题 | 数据和实现 |
|---|---|
| 同样的权重分给不同位置会怎样 | [统计表](stats/results/contrasts.json)、[受控干预](hookmain.py)、[逐页分数](stats/arm_data.csv) |
| 为什么撤回 Qwen 指定对照结论 | [反转记录](stats/tie_reversal.csv)、[区间](supplement/tie_intervals.csv)、[独立重放汇总](checks/repeat_summary.json) |
| Q 实际做了什么 | [逐头优化](opt13final.py)、[CUDA 核](nv13final.py)、[数值诊断](supplement/numerical_detail.csv) |
| 是否提前预测了任务收益 | [特征](predictors.json)、[逐页折外预测](stats/results/prediction_oof.csv)、[估计精度](stats/results/precision.json) |

文档索引 j=0–23 为 DEV2，24–47 为 DEV1。各模型同一索引为配对观测。B/E 分别指 Gemma 4 E2B/E4B，N/M 指 Gemma 3n E2B/E4B，模型 Q 指 Qwen2.5-VL-7B，读法 Q 表示保序回注。在 CSV 中用字符串读取 arm。CL 和 CH 是本轮选定逆置换的引用，额外 480 行不计为新实验。各核验表中相同结论出现多次并不增加样本量。

## 发布边界

公开材料含方法原代码、匿名配对量、固定历史汇总、图和统计。报告的链接与发布说明已适配公开版。原始执行清单含设备标识和本地文件映射，只保留摘要。原始模型输出、问题、标签、输入清单、设备编号、完整日志和受控复现包不公开。GPU 代码依赖 R10–R12 的受控环境和历史归档，公开复核仅覆盖匿名结果及统计链路，不能据此复现原始模型推理。

[校准与诊断](checks/summary.json)记录 CAL 单问和 DEV 双问的真实口径。[运行台账](checks/runtime.csv)按阶段合并，未完成的预检按日志估计。[实现排查](checks/repairs.zh.md)记录修复与复测。协议提及的外部参照程序未随附，本轮使用独立实现。
