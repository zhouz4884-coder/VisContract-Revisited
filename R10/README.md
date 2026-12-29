# R10　视觉 Key 何时值得再多给一位

**GO_MECHANISM。值得申请一次独立确认，暂不适合把“重校准分配器”作为高水平方法论文主张。** 原生分配收益的变化为 +17.42 U，预定两款 Gemma 4 的总量相对内容效应为 +18.33 / +21.00 U。部署时真实 CF 的重校准收益为 +0.82 U，调整区间跨零。主档代理与 MSE 同选，方向预测差异通过替代判据。外推仅限 Qwen 的预锁选择在统一 IP 下有正向任务收益。

**执行范围**　已在原服务器两张 RTX 3090 完成 A、B 和相关排错，约 13.19 GPU 小时。只用原 12 页校准和 R9 的两组各 24 个开发父文档，四模型共享同一组文档。独立盲测封存。未写投稿稿、未进入后续阶段。

[完整复算包摘要](R10_evidence.receipt.json)（原包仅在工作站保存）

## 从哪里开始

1. [完整中文报告](report.zh.md) · [机器判决](verdict.json) · [最强反证和条件限制](supplement.zh.md)
2. [唯一研究问题与决策卡](decision_card.zh.md) · 原始 Goal（本地保留） · [协议锁索引](../archive/rounds9-10/README.md) · [14 个条件的原始预测锁索引](predictions.lock.json)
3. [理论](theory.zh.md) · [端点排查](endpoint_audit.zh.md) · [原始双实现的失败与分叉](measurements/final/a23/endpoint.zh.md) · [单条修复判级](measurements/final/native/summary.zh.md)
4. [校准曲线](measurements/final/b_curves.csv) · [逐页真实任务分](measurements/final/b_quality.csv) · [L 判据](measurements/final/transfer/b2_gate.json) · [B3 新交换](measurements/final/predict/b3_pairs.csv) · [独立重算选择](measurements/final/recheck/locked_pairs.csv)
5. [有符号分区](measurements/geometry/summary.csv) · [尖锐度检验](measurements/geometry/sharp_test.csv) · [RTN](measurements/final/rtn/pooled.csv) · [Qwen](measurements/final/qwen/summary.json) · [Qwen 换选净效应](measurements/final/recheck/q_switch.csv)
6. [重跑与复核](reproduce.zh.md) · [耗时检查点](checkpoints.zh.md) · [作业明细](verified_final/jobs.csv) · [逐文件校验](verified_final/totals.json) · [30 项干净复算](verification/second/confirmation.json) · [未执行安排](deferred.zh.md)

## 布局图与收费表

B、E 为 Gemma 4 E2B/E4B，N、M 为 Gemma 3n E2B/E4B，Q 为 Qwen2.5-VL-7B。图按物理源编号，可放大。每项对应的实际分配与两级锁均可追踪。

| 模型 | 编码器 | 净位 | 位宽与读者 | 字节差 | 局部预测 | 整池锁 |
|---|---|---:|---|---|---|---|
| B | rot | 1.25 | [图](measurements/final/layouts_B_1.25/layout_B_rot_125.svg) | [数据](measurements/final/layouts_B_1.25/layout_B_rot_125.csv) | [事前](results/RiskB/1.25/predictions.lock.json) | [实测](results/RiskB/1.25/pool.lock.json) |
| B | rot | 1.5 | [图](measurements/final/layouts_B_1.5/layout_B_rot_150.svg) | [数据](measurements/final/layouts_B_1.5/layout_B_rot_150.csv) | [事前](results/RiskB/1.5/predictions.lock.json) | [实测](results/RiskB/1.5/pool.lock.json) |
| E | rot | 1.25 | [图](measurements/final/layouts_E_1.25/layout_E_rot_125.svg) | [数据](measurements/final/layouts_E_1.25/layout_E_rot_125.csv) | [事前](results/RiskE/1.25/predictions.lock.json) | [实测](results/RiskE/1.25/pool.lock.json) |
| E | rot | 1.5 | [图](measurements/final/layouts_E_1.5/layout_E_rot_150.svg) | [数据](measurements/final/layouts_E_1.5/layout_E_rot_150.csv) | [事前](results/RiskE/1.5/predictions.lock.json) | [实测](results/RiskE/1.5/pool.lock.json) |
| N | rot | 1.25 | [图](measurements/final/layouts_N_1.25/layout_N_rot_125.svg) | [数据](measurements/final/layouts_N_1.25/layout_N_rot_125.csv) | [事前](results/RiskN/1.25/predictions.lock.json) | [实测](results/RiskN/1.25/pool.lock.json) |
| N | rot | 1.5 | [图](measurements/final/layouts_N_1.5/layout_N_rot_150.svg) | [数据](measurements/final/layouts_N_1.5/layout_N_rot_150.csv) | [事前](results/RiskN/1.5/predictions.lock.json) | [实测](results/RiskN/1.5/pool.lock.json) |
| M | rot | 1.25 | [图](measurements/final/layouts_M_1.25/layout_M_rot_125.svg) | [数据](measurements/final/layouts_M_1.25/layout_M_rot_125.csv) | [事前](results/RiskM/1.25/predictions.lock.json) | [实测](results/RiskM/1.25/pool.lock.json) |
| M | rot | 1.5 | [图](measurements/final/layouts_M_1.5/layout_M_rot_150.svg) | [数据](measurements/final/layouts_M_1.5/layout_M_rot_150.csv) | [事前](results/RiskM/1.5/predictions.lock.json) | [实测](results/RiskM/1.5/pool.lock.json) |
| Q | rot | 1.25 | [图](measurements/final/layouts_Q_1.25/layout_Q_rot_125.svg) | [数据](measurements/final/layouts_Q_1.25/layout_Q_rot_125.csv) | [事前](results/RiskQ/1.25/predictions.lock.json) | [实测](results/RiskQ/1.25/pool.lock.json) |
| Q | rot | 1.5 | [图](measurements/final/layouts_Q_1.5/layout_Q_rot_150.svg) | [数据](measurements/final/layouts_Q_1.5/layout_Q_rot_150.csv) | [事前](results/RiskQ/1.5/predictions.lock.json) | [实测](results/RiskQ/1.5/pool.lock.json) |
| B | rtn | 1.5 | [图](measurements/final/layouts_RTB_1.5/layout_B_rtn_150.svg) | [数据](measurements/final/layouts_RTB_1.5/layout_B_rtn_150.csv) | [事前](results/RiskRTB2/1.5/predictions.lock.json) | [实测](results/RiskRTB2/1.5/pool.lock.json) |
| B | rtn | 2.0 | [图](measurements/final/layouts_RTB_2.0/layout_B_rtn_200.svg) | [数据](measurements/final/layouts_RTB_2.0/layout_B_rtn_200.csv) | [事前](results/RiskRTB2/2.0/predictions.lock.json) | [实测](results/RiskRTB2/2.0/pool.lock.json) |
| M | rtn | 1.5 | [图](measurements/final/layouts_RTM_1.5/layout_M_rtn_150.svg) | [数据](measurements/final/layouts_RTM_1.5/layout_M_rtn_150.csv) | [事前](results/RiskRTM/1.5/predictions.lock.json) | [实测](results/RiskRTM/1.5/pool.lock.json) |
| M | rtn | 2.0 | [图](measurements/final/layouts_RTM_2.0/layout_M_rtn_200.svg) | [数据](measurements/final/layouts_RTM_2.0/layout_M_rtn_200.csv) | [事前](results/RiskRTM/2.0/predictions.lock.json) | [实测](results/RiskRTM/2.0/pool.lock.json) |

[14 条件总览](layouts/locked.csv) · [完整与删页解](layouts/solver.csv) · [A 程序接口](aa10_interface.md) · [B 程序接口](dp10_interface.md) · [Qwen 适配](qq10_interface.md)

所有表和图优先从 measurements/final 打开，早期失败批次、启动日志和二次复算不替代正式结果。阅读时不要把按预定代理选择的两个方向、相对 MSE 的任务差以及实际 CF 的迁移损失视为同一个量。
