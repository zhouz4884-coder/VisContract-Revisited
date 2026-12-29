# B3 离线预测核验

只含旧开发父文档。DEV2 为起始 24 页，DEV1 为后 24 页，DEV 按父文档合并。逐模型先在同一动作对内比较，再对所有已锁动作对等权平均。Gemma4models 仅在 B、E、N、M 四个旋转码检查点均齐时计算，检查点等权。其他编码器和 Qwen 单列。

- b3_summary.csv 的 alpha_minus_U 对 mse 是主预测净收益 P_U。alpha_minus_accuracy 为交互方向准确率差，均取 alpha 减列出的对照。U_at_right 是同一右列读法下，按本指标右列校准选择的布局得分。switch_left_to_right 保持右列部署，比较右列选择减左列选择。左、右指 LS/IP 或 RTN/SHIFT。
- accuracy_interaction 对照校准交互风险差与开发两读法的实际收益差。任一方向的绝对值不超过 1e−10 记平，给 0.5 分。方向按锚点到邻居。连续秩相关使用 Spearman，零带内置零，同值取平均秩。常量向量的相关系数不定义。任一次重抽不定义时不报该项区间，boot_valid 留下有效次数。
- b3_pairs.csv 每个交换一行每个方法，choice 的 0 代表锚点，1 代表邻居。b3_coverage.csv 保留平局、选择分歧和最接近零的交换。b3_parents.csv 留每个父文档的选择净收益，b3_value.csv 汇总胜负平。相同动作的零差保留。b3_drop_parent.csv、b3_drop_model.csv 为删页和去单模型重算。
- 父源配对重抽 50,000 次，种子 6122811。同一抽样权重覆盖所有动作、模型及规则，逐抽重算真实方向与准确率。lo95、hi95 为普通 95% 百分位，lo_adj、hi_adj 为两端 0.025/4 的固定四项控制区间。仅预定指标作主检，其他结果均为描述性诊断。
