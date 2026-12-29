# R10 复算和重跑

所有路径相对于 VisContract_再研究/R10。旧历史目录只读。服务器 R10 位于既有 experiments/visrecover_20261227 下，和 R8、R9 同级；大型档案留在原盘。本轮未写入 R1 至 R9。

## 一、隔离

本轮只使用 [allow10.json](allow10.json) 的十二个校准身份和四十八个旧开发身份。每个父文档和图像均按原先摘要去重，DEV2 固定为前 24 项，DEV1 固定为后 24 项。Qwen 原八项为 DEV1 的前八项。CAL12 取原 R5 Doc_ring 第一至十二张。按 R8 Low 的 env 核对四个模型的 src、qid、教师长度和位置；只运行自答，校准进程不读取人工参考。

[freeze10.py](freeze10.py) 只点读历史路径和明确的原始记录，记录旧版本与未提交的 R9 脚本摘要。[init10.py](init10.py) 核对物理路径和显式成员，检查已授权图像字节与原问题编号。在服务器使用原环境和逐一核对的只读依赖，拒绝非预期符号链接。旧归档只从选中的页面目录读出原前缀。锁定 J、F 的原权重来自 R8 的历史全组诊断。所有阶段只对 R10 自身的已知作业目录收集输出。没有调用会自动发现其他数据的旧验证入口。

模型推理与答案计分分离。[offline10.py](offline10.py) 从旧评分器源代码提取 canonical、distance、score 并校验摘要，避免执行原来会遍历整个面板的初始化。最终读参考时按 R9 既有的本地公开源分片和白名单 96 个题号做精确列投影，检查父源摘要及原始问文。只对这 96 题应用严格相似度大于 0.5 的原始规则。对齐历史的隔离依据是实际使用的路径、身份和代码，没有为检查隔离而打开独立候选资料。

## 二、证据分层

- [原协议索引](../archive/rounds9-10/README.md) 绑定所给完整目标、主假设和固定比较。每次程序启动时另记 Python 脚本摘要和可见 GPU。给定套件已逐文件验 SHA，包内 Goal 与单独文件一致。[CPU 复算](tests/historical.json) 的完整 JSON 与套件离线数值一致。
- Reg 开头为 R9 原始形状回归；Old 开头是早期范围的 17 槽控制、分叉追踪及对照；Cal 为 CAL12 参考、T1–T3、位宽中性增益九点和尖锐度切点。Second 为正常矩阵、物理编码、原生单条及批量、直接累加、分区混合、平移和归因。Fix 为修复过的单条完整复测，从 Second 的已校验原文件读出，单独保留全部四格和端点。不得在数值路径之间补格。
- Risk 在独立进程计算该编码器的完整 25 动作曲线。先锁该模型所有档位的本地预测，再执行同一完整池的整页前向，选择后第二次封存。每个模型每个预算的完整锁都在 results/Risk…/预算/ 路径下。根目录的 [锁索引](predictions.lock.json) 是对这些已有锁的索引，不冒充新的事前注册。计算候选集之前不向选择程序传递 DEV 得分。
- DeployB、LiveE、LiveN、LiveM、LiveQ、LiveRTB 和 LiveRTMa/b 为部署。每个预算由相同候选的真实文件组成；每页每轮在所有臂对齐运行宽度。先取首答，再根据分支的实际首答组成后缀，在该页用同一最大真实后缀长度左填充，逻辑位置去除填充。每个固定批次重复完整端点并精确检查。每档保留关键条件的单条复算与对应端点的逐词差。Qwen 的八格另用独立的单条重放。完整基线、教师历史以及两份文件联合供体均单列，不标为部署收益。
- QMem 和 QOld 是显存与旧八页回归。QEight125 和 QEight150 的机制表包含不注册替换的真实 DynamicCache、自有重放、显式路径与两种四格。QFork 使用原文件同词序重测一例数值分叉。RTN 的 K 沿位置、V 沿通道按 64 分组，常量和下溢单独记。组尾无效槽不参与极差，实际补零，存储时按五位最坏宽度定价使单个 K 位变化只收费有效元素。其余头部、每组比例和最小值、文本前缀另计。平移控制按模型共享五个 FP32 常数，20 字节，原始对照同样预留零表；实际按 BF16 注意力偏置执行。
- RTN 的第二个检查点按同一锁分两卡执行。LiveRTMa 固定 0 至 24、LiveRTMb 固定 23 至 47；两端重合的 23、24 只做核对。主样本固定选择 a 的 0 至 23 和 b 的 24 至 47。[merge10.py](merge10.py) 只复制本轮明确编号的逐页小记录，发布 [来源表](results/LiveRTM/sources.json) 与 [交界回放差异](results/LiveRTM/crosscheck.csv)，不根据表现选卡。

## 三、按证据复算

本地用现有 Python、NumPy、Pandas、PyArrow、Matplotlib。以 R10 为当前路径，使用不存在的新目录。已给出的原始锁、原始命令和最终表保留原状。

~~~powershell
python -B kit/r10_reference.py --test --r8-results ../R8/results
python -B dp10_test.py
python -B dp10_score_test.py
python -B dp10_transfer_test.py
python -B aa10_repair_test.py
python -B geometry_stats.py local_geometry
python -B receipt10.py AuditFinal local_receipts
python -B recompute10.py local_scores
python -B controls10.py local_scores
python -B independent10.py local_scores
python -B decide10.py local_scores local_verdict.json
python -B -c "import offline10 as a, rtn_stats as r, chart10 as f; g=a.answers(); r.finish('local_scores/rtn',g); f.points(g,a.Path('local_scores'))"
~~~

若只需复算阈值与统计，可分别执行 recompute10.py 的 A、B、Q 入口，每次用新目录。数组的分组始终取 [allow10.json](allow10.json) 的原顺序。缺页、错哈希、错预算、错预测版本必须抛错。布局图由 dp10_plot.py 使用实际 N 和每页实付生成。所有判断基于开发重抽，不能据此声称对未见样本泛化。

## 四、原服务器重跑

[完整进程调用](verified_final/jobs.csv) 按实际启动时间记录卡号、库、脚本名和全部实参。原始进程账（本地保留） 保留逐次代码摘要。使用与原目录同级依赖的新隔离工作树，保持相对目录结构和原有只读输入，不能在既有输出目录覆盖同名作业。原工作区中名称和摘要都相同的前缀可以作为断点。变更过的脚本、协议或输入另建带父标识的版本，并在相同估计上整组复测，不拼接不同实现。局部恢复使用显式 lo、hi 的脚本片段和解析签名验证。旧产物缺失时先重新生成祖先节点。

- 先由明确授权的设备信息检查空闲 GPU。原解释器为数据盘 envs/revbatch-cu128/bin/python，设置 DISK 为原数据盘根目录，模型与 Transformers 使用本地离线模式。Gemma 4 用 tf_new，Gemma 3n、Qwen 用 timm_lib。worker10.py 接收设备号、唯一标签、库名、程序和参数。每卡只启动一个模型进程。下列行展示真实调用形式，必须在新的同结构工作空间中使用。RTN 最后一款合并清单由 merge10.py 明确点取 LiveRTMa 与 LiveRTMb；随包已附合并结果，不要重复覆盖。独立归档检查由 rtn_independent.py 完成，监督记录由 progress10.py 生成。终检先用 preaudit10.py 对静止文件实读，再用 audit10b.py 在核对设备号、inode、长度和修改时间指纹后补齐最后批次。
- 对已有结果做证据复核应直接使用原锁。重新上机时不能伪造历史锁时间。先验核对后重新生成同义配置内容和实际新锁；恢复每阶段前校验父锁、数据和代码。预算检查见 [资源记录](checkpoints.zh.md)。

~~~bash
"$PY" -Bu worker10.py 0 RegB tf_new early10.py RegB B
"$PY" -Bu worker10.py 0 OldB tf_new private10.py OldB B
"$PY" -Bu worker10.py 0 CalB tf_new theory10.py CalB B
"$PY" -Bu worker10.py 0 SecondB tf_new maina10b.py SecondB B CalB
"$PY" -Bu worker10.py 0 FixB tf_new rerun10.py FixB B SecondB
"$PY" -Bu worker10.py 0 RiskB tf_new risk10.py RiskB B CalB rot 26
"$PY" -Bu worker10.py 0 DeployB tf_new eval10b.py DeployB RiskB B rot 17
~~~

## 五、三起模型进程失败及修复

1. MechB（本地保留） 的 BF16 查询在原生注意力执行时不接受 FP32 偏置。失败发生在首个任务记录前。Second 保留显式 FP32 参照，原生偏置按 BF16 写入；初版显式运算仍有算子差异，完整 Fix 另做无补齐逐行复测。
2. LiveB（本地保留） 读取器仅为取得物理源个数访问了不在部署视图中的属性。改为使用长度来自模型配置的空结构，不给部署视图添加未压缩内容。用同一冻结的预测和候选布局重跑全 48 页。
3. RiskRTB（本地保留） 把未量化的 BF16 背景当成可索引五项校正表的位数。修订后只对实际量化的全局读者平移，对所有背景匹配检查。重新计算的五个校准常数完全一致。风险、选择和部署均来自新版本。
## 六、离线校验与清单

工作站本地原始问文文件在 R8/Doc_dialog 下，首次离线检查误套了服务器的路径，未取得分。修复为工作站的旧面板路径后重做全部计分。第一次总账解析还把启动时记录的源码摘要误当成简表已有字段，已从原始 workers.jsonl 按作业名取回并和文件核对。两项修复均不影响模型输出、阈值、预测或动作选择。

最终接口采用 results/AuditFinal 的 46 个作业；results/Audit10 仅记录前 43 个。共 1,626 份小文件与运行日志核对无差异。重新实读 47,799 份归档或校准列文件，共 115,023,292,016 字节，其中 257 件属于早期失败，未参与结果。47,542 个成功文件全部按原始清单对齐长度及 SHA。二进制含校准、重复和不同模型、不同预算的文件，数量不代表样本数。所有实测的原始权重、校准张量与大型归档留在服务器。

对照验算命令为 python -B verify10.py verification/another。该程序比较第二次从原始记录计算的 I、H、L、预测、外推与 30 份核心输出，并对比机器判决。[第二次一致性校验](verification/second/confirmation.json) 已完成。重跑时，运行目录位置、时间和平台渲染可以造成非数值元数据差异。原始单条实验和高速批量各自列出，主统计不混合两者。

## 七、完整性目录

工作站另附本轮复算包 R10_evidence.zip（本地保留），可用 release10.py 和新的归档名重建。按校验总账指名收录 1,626 份小记录、部署元数据、代码、锁、汇总和图。大体积模型、图像、独立候选资料、旧数据集以及大型实际缓存都不打包。离线重算需要原授权工作站上的 R8 评分资源；在没有该资源时仍能用随附的逐页任务分和锁重算主要对照。没有将本地旧标签或外部账户信息传给服务器。

原始 GPU 终检 AuditFinal（本地保留） 的作业汇总及 详细摘要（本地保留） 和 实付文件清单（本地保留） 由 audit10b.py 生成。启动账的 code 部分来自实际作业开始时环绕代码的摘要。独立旧菜单复测与供款同宽度复测用 controls10.py 聚合。R10 仓库附加的数值试验不更新最初的预测锁。
