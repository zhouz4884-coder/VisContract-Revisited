# R13 · 视觉 K 多一位，什么时候真的能读到不同的内容？

**STOP，暂不进入独立确认。** 五个检查点、48 份开发文档、3,360 个模型页条件，均为原开发范围。Qwen 的低位借序在不同并列处理下仍有增益，特定逆置换对照的优势却不稳定。四款 Gemma 的平均双向收益均未通过同时区间判据。

[完整中文报告](F01/summary.zh.md) · [修订 2 协议](F01/goal.md) · [判决](F01/verdict.json) · [复算说明](F01/README.zh.md)

| 读法 | 四款 Gemma 等权 | Qwen2.5-VL-7B |
|---|---:|---:|
| 真实 K1/V2 | 65.71 | 85.61 |
| K1 只借 K2 次序 | 70.73 | 96.92 |
| Q 保持 K1 次序，借高位读出选择权重 | 73.16 | 96.03 |
| 真实 K2/V1 | 74.51 | 98.77 |

得分为每页两问中较低的 ANLS 乘 100。只有两种真实布局逐页等费。**保序回注 Q 仍使用高位目标**，不能当作只读取 K1/V2 的压缩方法。

- [主对比与并列敏感性](F01/effects.png) · [逐页数据](F01/stats/results/paired.csv) · [校准与数值核验](F01/checks/summary.json)
- [预测效果](F01/prediction.png) · [折外预测](F01/stats/results/prediction_oof.csv) · [最后的分支判断](F01/stats/results/verdict.json)
- [公开证据索引](F01/evidence_index.json) · [计划内代码与表格校验](F01/sha256.json)

从仓库根目录可离线核对已有统计，依赖 Python、NumPy 和 pandas。

~~~bash
python -B R13/F01/public_recompute.py
~~~

冻结协议中的发布限制记录了当时的实验安排。本轮材料在实验完成后获授权公开，保留了原始判决和负结果。
