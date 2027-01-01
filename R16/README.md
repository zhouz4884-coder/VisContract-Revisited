# R16｜两张表中的匹配、候选竞争与完整短答

[中文研究报告](report.zh.md)　·　[关键判据与执行记录](docs/protocol.zh.md)　·　[主检验数据](figures/primary.csv)　·　[恢复实验数据](figures/restore.csv)　·　[结果检查脚本](recompute.py)

**判决为收窄后继续。** 当同一物理行和盒号提示不同答案时，允许第二张表在形成缓存时读到第一张表，对完整短答更有帮助。数字位置的 Key 能把一部分回答引向指定的供体答案，反向恢复也能修复大批错误。三主干、11 个面板都支持这两项效应。把两问的读取差异单独放大，没有得到稳定的完整短答增益。独立确认尚未启动。

![三个主要检验](figures/primary.png)

## 不需要显卡的复算

在此目录运行下面的命令。环境为 Python 3.12 或 3.13 和 NumPy。设置 PYTHON 可指定解释器。在 Windows 下也可按顺序运行下列三个 Python 文件。

~~~sh
bash reproduce.sh
# 等价的单项检查
python -B protocol/verify.py
python -B recompute.py
python -B check_release.py
~~~

第一步核验数值恒等式、模拟计分器和合成材料清单，临时数据不会混入模型结果。第二步由每个父块的匿名对照差重新计算主检验、次要比较与预测区间，另与配套参考计分器结果比较。第三步验证文件摘要、锁定顺序和重放计数。图表可用 Python、NumPy 和 Matplotlib 从汇总重绘，程序为 [figures16.py](figures16.py)，需可用中文字体。可在副本上重绘，以免不同操作系统的图像元数据改变归档摘要。

## 从结论追到数据

| 研究问题 | 复核入口 |
|---|---|
| H1、H2、H3 方向、区间、父块正负及效应阈值 | [Qwen 主表](results/Q/dev_text/primary.json) · [Gemma](results/E/dev_text/primary.json) · [Llama](results/L/dev_text/primary.json) |
| 同一问题的改对、改错、供体、控制题、重复值和分层效应 | 各面板 secondary.json，各模型 dev_extra.json、xfer_extra.json |
| 分差预测、实际短答、局部读取与逐层匹配 | 各面板 prediction.json、diag_summary.json 和 contrasts.json |
| 原始主判据、模型和层号、时间顺序 | [主锁](formal/lock.json) · [第三主干增补锁](formal/lock_L.json) · 各模型 receipt.json · [附加臂清单](formal/extras.json) |
| 与历史研究的关系 | [R15 公开开发记录复核](formal/r15_bridge.json) · [前次小模型预检](https://github.com/zhouz4884-coder/VisContract-Revisited/tree/0ab98d14d08fcd4ef82080879d81cbb3a4d0a255/probes/TextMatch01) |

Q、E、L 分别是 Qwen2.5-VL-7B-Instruct、Gemma 4 E4B、Llama-3.1-8B-Instruct。dev_text 是开发文本，xfer_text 为新实体，xfer_reword 为新实体加模板改写，xfer_image 为图片人物表加文本数字表。纯图片和白图在 xfer_extra 中。所有正确率差在 JSON 中用比例表示，报告中乘以 100 表示百分点。receipt.json 的 sources 为主面板，额外变体的收据单独以 formal/extras.json 为准。

## 数据边界

追加的供体分析和精度复测属于事后诊断，不参与三个主检验的判决。它们的脚本及汇总也随本次记录保存。

公开文件含合成材料生成器、模型接入代码、分析代码、运行校验、匿名父块差及汇总。逐题输入与生成、原始标签、服务器路径与凭据、权重、大型缓存和历史私有资料不随仓库分发。这里的证据支持统计复算。重新执行全模型前向需要自行提供有权使用的原始检查点、匹配的软件环境和算力。[复现实验说明](docs/protocol.zh.md) 给出执行顺序、资料定位和数值条件。
