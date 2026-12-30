# R12 · 同费保 K 的收益有多少来自还原方式？

**HOLD_SCOPED，暂不进入独立确认。** 在固定旋转量化和同一档案预算下，两侧获得同等的还原调节机会后，四款 Gemma 的保 K 差从 44.83 收窄到 8.80 分，Qwen 从 35.98 收窄到 13.16 分。对照尚不能可靠区分目标恢复和其他来源误差补偿。两项追加干预只作解释。

[简报](F01/summary.zh.md) · [中文研究报告](F01/report.zh.md) · [数学依据](F01/theory.zh.md) · [判决及门槛](F01/verdict.json) · [复算说明](F01/README.zh.md)

| 阅读问题 | 材料 |
|---|---|
| 低 K 和高 K 各有多少实际收益？ | [四张主表](F01/results/guide/four_tables.md) · [强对照与开关顺序](F01/results/guide/contrasts.zh.md) |
| 换掉其他来源或参照，结论会怎样？ | [代表组](F01/results/primary/B_representative.csv) · [统计族](F01/results/primary/family.csv) |
| 哪些读者和方向值得关注？ | [方向和读者子集](F01/results/extension/p1.csv) · [子集范围](F01/results/extension/ranges.csv) |
| 怎样核查实验边界？ | [运行与摘要索引](F01/evidence_index.json) · [锁定读法](F01/results/cal_summary/calibration.csv) · [物理收费](F01/results/cost/pricing_summary.csv) |

## 复算

在仓库根目录用 Python 3.10 以上和 NumPy 1.22 以上运行以下命令。无需模型、原始问题、答案、GPU 或网络。

~~~bash
python -B R12/F01/verify.py
~~~

首轮有 86,880 条逻辑记录，追加有 5,664 条，统计单位始终为 48 个旧开发父文档。两套统计程序独立核对 1,702 项。分层区间用于衡量这批文档的稳定性。独立盲测集保持封存。

## 归档范围

F01 下的[原分享清单](F01/SHA256.json)与 71 个对应文件保持封存时的字节。文档中关于未发布的描述记录的是当时的状态。此次按后续授权收录公开副本。另附[实现清单](implementation.sha256.json)，覆盖主要实验入口、诊断和测试。三处需要注意的入口分别是校准的 calibrate12b.py（Q）、正式生成的 execute12c.py、追加计数修复的 grade12r.py。具体接续、复测与验证依赖见复算说明。

部分实现依赖 R10、R11 的受控材料。公开部分可以完整核对分数到判决的计算，无法仅靠该仓库重新生成原答案。未收录原图、原文问答、逐题词元、设备标识、模型权重、缓存和私人运行包。KIVI 仅适配图像归档编码原语，见[源码版本](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py)及 [MIT 许可](F01/src/LICENSE.KIVI)。
