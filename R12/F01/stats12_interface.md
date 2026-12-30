# R12 主统计与两路复核接口

本页只说明已评分的数值接口。单测不加载文档、模型、标签或历史结果。正常入口与校验入口使用不同来源的逐页评分记录。

## 执行

在 F01 目录、启用断言的 Python 3.10+ 与 NumPy 1.22+ 环境运行。

~~~bash
python -B tests/r12_contract_ref.py
python -B tests/stats12_gate_test.py
python -B tests/stats12_matrix_test.py
~~~

三个命令只用合成数据。第二条在抽样索引尚未生成时写 tests/stats12_boot.npy，已有时验证；可用 stats12_gate.save_indices(path) 再核对。行优先小端 int64 索引有效载荷 SHA-256 为 daca8ecd2703010aabe8ba31d6fd9432143af6553898f50c1db32dbd5ad84374。npy 文件含封装头，不能拿整文件摘要代替有效载荷摘要。

正式运行先完成原项目规定的技术审核与 P0 冻结。下列 Python 调用由主流程提供已评分的记录与审核标志，单次分析不从磁盘搜索评分文件。

~~~python
import stats12
import stats12_extra
import stats12_p1
import second12

audit = dict(tech, statistics=False)
a0 = stats12.run(raw_scores, audit)
b0 = second12.run(anonymous_scores, audit)
check0 = stats12.compare(a0, b0)
# 两路必须以可再次迭代的记录或新读取的等价输入运行。
checked = dict(tech, statistics=check0["passed"])
a = stats12.run(raw_scores, checked, detailed=True)
b = second12.run(anonymous_scores, checked)
check = stats12.compare(a, b)
stats12_extra.write(a, results_dir)

# 下方仅在条件支完成独立回执与评分后使用。未触发的支传空表。
p = stats12_p1.run(p1_rows, z_add, a)
stats12_p1.write(p, p1_results_dir)
~~~

两个输出目录须为尚不存在的新子目录。任一路复算异常均不得通过统计审核。首次两路使用 statistics=False 时生成的技术未通过标签只用于核对，不应作为最终判决。第二路必须独立取数，不把第一路的聚合值作为输入。正式报告由上层补录运行时长、锁链、核对状态、强反证、支持与不支持主张等证据。最终技术闸门由上层核实逐词停止、轨迹、环境、计费和数值协议，逐页 U 与 KL 闭合检查只覆盖这些条件中的一部分。

## 输入

- 以 schema.md 的逐行字段为准。行的主键为 cell、panel、scope、group、background、layout、decoder、mask、donor、impl、j。固定 run 为 F01。模型与布局键均为字符串，group 使用从 0 开始的组序号，缺省标签为单个短横。j 为 0 至 47，前 24 为 DEV2，其余为 DEV1，所有单元 j 对应的 anonymous_parent 都必须相同，父源摘要为 64 位十六进制字符串。execution_id 全表唯一，物理去重由上层另行映射。重复主键、缺失键或重复 execution_id 直接拒绝。
- stats12.expected() 展开 1,760 个必需的逻辑臂。A 336，A22 460，B 528，C1 80，C2 264，V 72，X 20。合计 84,480 行。技术对照、附加数值路径可另外保留，不能作为新增样本。每臂覆盖同一组 48 个父文档。
- 生成路径以 U、soft、soft1、cut1、cut2、KL 作为必读指标，first、second、soft2、both、empty1、empty2 同步报出。B 所有组包含 KL 和 KL_T，非代表组没有生成，生成指标为空。ISO 的 L、G 读取共同教师查询的 E。KL、KL_T 是原始 KL 数值，机制比较时显式取负，高值为优。第一问与第二问的触顶取逻辑或，始终未触顶的收益先对每个模型与父页乘指示变量，再按全部父文档和模型固定权重平均。
- tech 传布尔字典，核心键为 data、isolation、pricing、archive、locks、endpoints、numeric、replication、coverage、scoring、statistics。缺失按未核验处理。external_verified 与 external_complete 分开。外部适配数值齐全但上游未经核实，可保留整个 FX 同时区间，仅 RTN 可据其提出支持。缺外部族列时不计算缩小族，RTN 仅描述。
- 使用 stats12.run(rows, tech, detailed=True) 会追加完整描述表。任何单元缺失不从分母删除。完全缺列的族保留计划列、单项可用描述值和缺失清单，不会以缩小族的临界值代替。输入重复或冲突应先排查技术问题。

## 输出约定

- families 与 unstratified 为两种索引的五个冻结族。每族含 complete、q、rows、n_planned、n_observed、missing。每一行包含原 48 个按序 value、mean、lo 和 hi 同时区间、ordinary 普通区间、两批均值 dev2 和 dev1、active、n_nonzero、胜平负及删一极值。主口径使用分层重抽，稳健版本独立重置种子全体重抽。每列先中心化再计算重抽标准差，避免常数列的累加舍入造成虚假波动。非活跃列不单独支持方向或等效。
- FA 的键例为 G.D00、Q.D11、G.I、G.G12、G.G21、G.V_given_K。FC1、FC2 的实现名称为 residual、shift，输入 res 对应 residual。FB 分层为 single、shared、Q，主读法为同文件 CONST1。FX 名称为 Q_rtn、G_rtn、B_ext、Q_ext。外部指标 G12 指低 K 的 24 布局恢复，G21 指 42；只在该外部对照内作两位交换，不与一位比较合池。V_given_K 的符号为 D11 减 D10。
- 对 FA、FC1、FB、FC2、FX 的全部 76 条量，两路核对原始文档顺序、任务和执行数、索引摘要、每项逐父页值、两种区间、点值、两批、活跃状态、非零数、删一极值、临界值、完整性及最终主标志。浮点只允许绝对差不超过 1e−8。固定 48 个父文档和固定逻辑臂，不把重复执行作为独立样本。
- thresholds 给出各原子比较的观测、算符、阈值、差值、是否成立与来源字段。failed_checks 包含反证与诊断性检验，不能按失败项目数判决。技术、同价主效应、稳健性、共同机制、背景、外推与发表潜力依照任务书第 11 节布尔组合。G21_disclosure 单列对手损失，checks_population 中给出触顶边界及通道占优判定。B 的通道解释仅指 CONST1，P 的同向对照只作探索。严格翻转与 ±2 的优先判断分列。
- primary.json 保留核心数值与判决，不重复整张附表。family.csv、thresholds.csv、precision.csv、leave_model.csv 为主族与审计记录。descriptive.csv 的估计附普通区间，descriptive_parents.csv.gz 的 j0 至 j47 为对应父页值，按 key 关联。levels.csv 给出每个臂的真实水平和分批值。preference.csv 的 FA 行用同时区间，其他行只作描述。B_representative.csv 并列代表组同口径的真实 U 与固定历史 KL 恢复。所有逐页重抽均保持候选不变。未来样本量以配对页间标准差和 1.96、当前 FA 的 q 分别估算，仅在独立同分布与相关结构可迁移的假设下描述精度。常数列的零方差不代表无需独立样本。

## P1 限定分析

stats12_p1.run(p1_rows, z_add, primary, p0_rows=None) 仅读取已冻结触发的支线。未触发支传空行，保留各项触发输入与理由。primary 不含 details 时需传第四参数提供已评分的 P0 长表或 stats12.Bank。核查 scored_endpoints_ok 和 scored_endpoints_complete。端点差异应交由上层先做技术核验，P1 始终不改写 P0 的研究判决。

- D 的六组均为 ISO，decoder 为 direction，impl 为 project，donor 为 LL、LG、GL、GG、pL、pG、oL、oG、F。首字母为共线误差规则，第二字母为正交误差规则。p、o 表示以该臂两向量的较小范数匹配后分别注入。D 共 54 臂。原始三端点与 ISO 的 L、G、T 复核。范数覆盖来自读点测量，不能从 U 反推出覆盖。
- S 对 B_rot 组 2 使用 RAW、subset、switch/copy。mask 为五个 0/1，按从左到右 14、19、24、29、34。每实现 32 个子集，空集和全集分别核对 C2 的 LL、GG。remove_loss 为从全集移除后的损失，remove_gain 反向。子集大小为 k 的均值按全部同大小集合等权，范围取各子集静态均分的最小和最大值。z_add 每实现与 j 各一行，包含 KL_full_add、KL_add_full、gap_max、gap_rms。它们来自固定历史，不能由 U 重建。
- P1 输出 p1.json、closure.csv、ranges.csv 和 p1.csv、p1_parents.csv.gz，未触发或不适用的空表不生成。两实现与代表组分别保留，全部只作受控诊断。
