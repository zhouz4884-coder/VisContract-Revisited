# R11 · 视觉 Key 多一位，究竟值多少？

**GO_MECHANISM。** 一张图片只归档一次，两轮问题复用同一文件。四款 Gemma 使用旋转码时，同预算保护 K 相对保护 V 的平均答题优势从 44.83 降到 0.46 分，交互为 +44.36，12 项同时区间 [31.37, 57.29]。改变图像相对文字的总概率，能恢复一部分被归因于位宽的损失。

五个固定检查点，八个编码条件，12 页校准、48 个旧开发父文档、96 个问题。108 个低位布局都是旧文档上的新动作。独立盲测集保持封存。判决支持继续验证机制，尚不能断言重新选位能稳定涨分。

| 要核对的问题 | 入口 |
|---|---|
| 多给 K 一位的优势如何随读法变化 | [中文主报告](A01/report.zh.md) · [统一端点](A01/analysis/main/stat11/uniform.csv) |
| 机制和预测分离分别通过了吗 | [12 项主统计](A01/analysis/main/stat11/primary.csv) · [唯一判决](A01/verdict.json) · [第二路复算](A01/analysis/main/second11/summary.json) |
| 换读法与重新选位各贡献多少 | [追加描述性分析](A01/amendment_01/v2/summary.zh.md) · [逐父文档选择](A01/amendment_01/v2/choice_by_parent.csv) |
| 哪些证据可能推翻主张 | [逐组反例](A01/analysis/main/stat11/reverse_pairs.csv) · [局部几何与真实答题](A01/amendment_01/v2/geometry_to_task.csv) |
| 数学和数值路径是否一致 | [理论边界](A01/theory.zh.md) · [Qwen 误差定位与复测](A01/endpoints/q_numerics.zh.md) |
| 用过哪些输入，怎样重算 | [复算说明](A01/reproduce.zh.md) · [预测锁和时间链](A01/lock_index.json) · [校验清单](SHA256.json) |

在仓库根目录运行以下命令。需要 Python 3.10 以上及 NumPy，使用 CPU，无需权重、网络或原始标签。

~~~bash
python -B R11/verify.py
~~~

脚本先核验公开文件摘要，再核对 77,040 条数值记录、两套主统计实现和 1,536 条追加选择结果。统计区间只覆盖这批文档，不能解释为独立泛化或会议录用概率。