# B2 转移损失统计口径

仅旧 DEV。每一行按 arm_plus 减 arm_minus，U 越高越好，KL 越低越好。first、second、both 用百分制，both 指两问都拿满分。same_layout 是相同位宽布局的检查点数，identical_execution 再要求读法相同。相同执行的零差不删除。

- 主行在 b2_summary.csv 取 Gemma4models、rot、1.25、DEV、CF_L。L 为 CF_IP 与 CF_LS 都按 IP 部署的 U 差。G 为 CF_LS 固定位宽只换读法。每页核验 L+G 等于总差。reverse 固定左列部署，左列选择减右列选择。CC、POOL 分别为压缩背景和同一整页池。
- b2_levels.csv 报各分支绝对值。b2_parents.csv 保留逐父文档差，包括 U 与 KL 方向不一致的项目。b2_aliases.csv 对照完整布局摘要和增益。b2_drop_parent.csv 与 b2_drop_model.csv 保持原选择，重算删页和去单模型结果。CF_L_omit_00 等为共同删 CAL 一页后重新选择的固定部署。
- 仅四个 Gemma 旋转码齐备才按模型等权合成。按父文档配对有放回重抽 50,000 次，种子 6122811。普通 95% 与两端 0.025/4 的区间均针对 U 差，其他指标为描述统计。DEV2、DEV1 及合并 DEV 独立展示。
- b2_gate.json 仅拆分 B2 相关条件。外推检查在 Qwen 1.25 或 B/M 任一 RTN 1.50 里有正向结果，另列三项齐备性。缺项记 null；任一门槛都不能替代技术闭合、前置锁、P_U 或最终综合判决。
