# VisContract 再研究 R5　复核入口

**先读 [明早先看](明早先看.md)。** 本页是复算索引。希望理解起因时，从 [上一轮数学主线](../R4/README.md) 和 [这次遇到的反例](周期结果.md) 入手。只想判断一项结果能写进论文到什么程度，查下表对应的原始证据。

| 待复核问题 | 方案与推导 | 数字和边界 |
|---|---|---|
| 为什么两处一起压比单独压更危险 | [简化模型与换位公式](rationale.md)、[反例](独立校验/方法复核/方法复核.md) | [校准](results/calibration.csv)、[预测](results/predict.csv)、[父源剔除重算](results/parent24.csv) |
| 是前层改变了后层查询，还是评分造成的 | [来源干预](残差来源干预.md)、[路径置换](机制辨析.md) | [注意力与前馈来源](results/source.csv)、[视觉访问置换](results/paths.csv) |
| 哪些结果无法用逐层影响简单相加来解释 | [同预算四组](等价预算的不可加证据.md) | [按图重抽](results/same_price.csv)、[真实自由生成](results/actual.csv) |
| 周期位置是不是巧合 | [层位反证](周期检验.md)、[相关工作](独立校验/Gemma周期近邻.md) | [原生两模型](results/phase.csv)、[同奇偶单层](results/single.csv)、[图文质量和图内位置](results/route.csv) |
| 实际文件多大，和哪些实用方案比过 | [主文件协议](physical_protocol.md)、[更低预算的协议](全局层低预算文件协议.md) | [四模型文件](results/files.csv)、[低档文件](results/mini_budget.csv)、[39 项调整区间](results/mini_contrasts.csv) |
| 哪些分配可以不搜索布局 | [注意力方差](连续分配协议.md)、[整数算法与证明](独立校验/行数分配/README.md) | [分模型行数](results/row.csv)、[跨模型](results/row_panel.csv)、[简单对照](results/row_gaps.csv) |
| 为什么修正量化不一定能增加分数 | [两位码字](注意力二阶校正.md)、[极值检查](极值检查.md)、[同一文件控制](同一文件的两种读口.md) | [同查询](results/post_parentchecked.csv)、[真回答](results/decoder.csv)、[单侧精度](results/precision.csv) |
| 审稿人可能怎样推翻这些结论 | [近期近邻](独立校验/近期可比工作.md)、[周期与实体文件独立审计](独立校验/周期与实体文件复核.md) | [校准脆弱性](独立校验/行数分配/现有证据审稿.md)、[问题与修复](进度流水.md) |

## 模型及数据

- 后缀 Q 表示 Qwen2.5-VL-7B，3 是 Qwen3-VL-4B，I 是 InternVL3-8B，L 是 LLaVA-NeXT Vicuna-7B，H 是 InternVL2-4B（Phi-3），G 是 Gemma-3-4B-IT，P 是 PaliGemma-3B-mix-448。见 [实际架构核验](跨架构协议核查.md)、[Phi-3 权重映射](Phi3核查/README.md)。后缀区分整套模型，未抽换同一模型的语言主干。
- 历史校准用 Doc-A 前 12 页第二问。旧 Doc-B 的 27 页须另查 [父源交叉](Doc_holdout/old_doc_parent.json)，主要迁移统计用剔除重叠后剩余的 24 份。旧 72 份双问与 96 图场景双问均为原项目材料。先前模型开发、参数和数据选择不能抹去。
- 新确认输入分别见 [图表验证 128](ChartQA/README.md)、[独立图表验证 192](ChartQA_holdout/README.md)、[文档训练分片第一批 96](Doc_holdout/README.md)、[独立父文档第二批 96](Doc_phase/README.md)。各自的脚本说明了排序种子、分层、去重、摘要与评分。三个新包只上传图片 ZIP 和不含答案的问题清单。答案留本机。使用这些资料的原始许可，不承诺可再次公开分发。
- 所有计分均在本机进行。模型内推理按 24 个生成词的上限，保留未正常结束的答案并记录。没有默认过滤截长答案。ANLS、场景文字和图表的分数不可直接跨任务平均。共同教师路径最多看四个位置，首词 KL 与实际问答另列。
- 模型内掩码批量对照用于可归因比较。独立文件路径真写入保留行、头部和元数据，在另一进程删除视觉塔后回答。按文件哈希和原始问答逐题绑定。GPU 临时额外分配、文件字节、逻辑行数、完整计算期间的空间是四个不同量。投影重算另计处理视觉前缀的工作。

## 从原始记录复算

以下命令在本目录执行。命令不会发起模型推理，读取 results 下的原始 JSON，生成对应 CSV 与 summary.json。模型运行版本以各原始记录 env 中的指纹为准。部分名字相近的版本只用于记录首次排错，不应按文件名排序后随意替换。

~~~powershell
python -B probe_summary.py Q 3 I L P H G
python -B strict_control.py
python -B board.py
python -B fixed_slice.py
python -B post_sensitivity.py
python -B parent_sensitivity.py
python -B file_summary.py Q 3 L G
python -B mini_summary.py
python -B mini_panel.py
python -B phase_summary.py G H
python -B single_summary.py G
python -B route_summary.py RouteFixG
python -B row_panel.py
~~~

原始回答在 Task*、Chart*、Row*、Files*、Code* 等 JSON 的 items 内。若需从答案重新计分，可按下例运行。各阶段均按原始记录的图像和问题绑定，不能把不同批形状的结果拼成一个对比。

~~~powershell
python -B outcomes.py TaskQ ChartQ PatchQ
python -B cover_summary.py Q
python -B reverse_summary.py Q
python -B diagnostics.py FlowQ PrecisionQ
python -B read_mechanism.py PostG SourceFixL
python -B new_scores.py RowG
python -B code_summary.py G
~~~

服务器路径以授权实验盘为根，子目录为 experiments/visrecover_20261227/R5。该目录保留分题记录、配置指纹、模型运行日志和完整码流。模型、父目录的旧数据包与脚本依赖独立存在。实际运行使用 Transformers 4.57.6、PyTorch 2.9.1+cu128，具体版本和设备以各记录的 env 为准。重新运行时应使用独立目录和新的输出标签；保留 Cal*/choice.json 和既有样本顺序。离线校验使用 [verify_stage.py](verify_stage.py)，其原料是服务器只读汇总与本机原始记录。没有向 GitHub 或外部服务发布原始结果。

## 最后两轮的材料

- [第一批 96 份](Doc_holdout/README.md)用于相同输入的跨模型分配比较和后来的低预算分析。[第二批 96 份](Doc_phase/README.md)专门检验周期、左右邻层和单层的硬反例。[第三批 96 份](Doc_ring/README.md)在确定最后候选后，按原顺序和相近图门限产生。三批都来自同一个公开训练分片，不当成三个独立数据域。
- [更低预算实文件](全局层低预算文件协议.md)有同一套前缀头部。FilesMini 的批次是原排名及单层分配，WRing 与 RRing 是后续同成本的独立轮换文件。文件生成后，保持前三组题目身份、问答顺序和评分。批量模拟的 LowG 恰有同一批问题，分开统计。
- ConfirmG 的候选选择只用图像和模型配置，校准分配的参数引用此前 12 页。SeedG 使用同样的 96 页，每题内平均四种抽样。FilesFinal 为同一批页面的独立文件重放，不能和 ConfirmG 直接合并计算置信区间。ProjectG 使用真实投影文件，并包含把各图相同的固定六行前缀合并存储后的文件核验。ReplayG 与 JointG 分别走切分和整段预填充。计时有单独口径。
- 两套近邻复核见 [共同失效与 KV 压缩](独立校验/近期可比工作.md) 与 [Gemma 短上下文层位](独立校验/Gemma周期近邻.md)。本轮没有把近邻的监督算法或作者实现重命名为自己的实测基线。只用所注明的适配版本，强外部方法完整复现仍是缺口。

~~~powershell
python -B robust_parents.py
python -B edge_parents.py
python -B code_parents.py
python -B coverage_math.py
python -B project_summary.py LowG ReplayG
python -B ring_summary.py LowG RRing ConfirmG
python -B seed_summary.py
python -B final_scores.py
python -B joint_summary.py
python -B gain_summary.py Q 3 G L
~~~

若需追溯具体实现，入口是 [文件创建与单独答题](physical3.py)、[单层配额与文件](focus_layout.py)、[轮换文件](ring_archive.py)、[最后确认文件](final_layout.py)、[投影重放](projected2.py) 和 [合并预填充](joint_projection.py)。代码中保留调查与失败版本，不代表所有版本都用于正式数据。以原始 JSON 的 env.script 和 env 中相应模块指纹为准。大模型权重、原始应用文件和前轮数据不随本地汇总复制。

## 收尾校验

本轮完成后的权威快照是 [snapshot_done.json](snapshot_done.json)。[本机核验](results/snapshot_done_verified.json) 把服务器的 101 份 Python 源文件与本机同名实现对应，将 122 个分阶段目录的原始记录重新序列化核对，另外核对 6 组主文件的写端和读端。这里目录计数包含校准、控制和独立复核，14,875 条阶段记录中有大量重复图片，绝不能当成 14,875 个独立样本。轮换的 WRing/RRing 是上述 122 项中的独立写读记录。LLaVA-NeXT 第一次来源干预的 9 个未完成样本已剔除，完整重跑为 SourceFixL，表格标签仍为 L。初次投影导入和图文偏置类型错误均在产生题目输出前失败，不进入统计。

[shared_checked.json](shared_checked.json) 是服务器上对 384+96 个轮换文件重新读回逐字节检查得到的共同段摘要。每一个文件的完整 SHA 均与读端记录核对，拆分段只在相同实测前缀下可共享。8 个早期原生生成对照、96 个最终真实文件的全序列核对、原生与分段数值复核不得混用。

~~~powershell
python -B verify_stage.py snapshot_done.json --final
python -B result_check.py snapshot_done
~~~

第二条命令重建本机清单。若只核对现有交付，不重建，请运行下面的命令。文件基准是 [CHECKSUMS.sha256](CHECKSUMS.sha256)，排除该清单自身和 Python 缓存。重算派生表后如环境版本不同，浮点量舍入与 CSV 输出也可能不同，优先保留原始 JSON。

~~~powershell
python -B -c "from pathlib import Path; import hashlib; entries=[s.split('  ',1) for s in Path('CHECKSUMS.sha256').read_text(encoding='utf8').splitlines()]; assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for h,p in entries); print(len(entries))"
~~~

此前以 snapshot0400、snapshot0616、snapshot0748 命名的文件仅是当时的过程快照。snapshot_final 的归档匹配模式未包含 WFinal、RFinal，已以修正脚本 [manifest_done.py](manifest_done.py) 重新从服务器提取为 snapshot_done，没有替换原始试验。

### 资源与交付

本机目录包含报告、逐题结果、复算脚本、无标签新图包及授权公开来源的局部评分资料。服务器 R5 目录约占 173 GiB，主要开销来自保存多个布局对照，尤其是大视觉网格和多头模型。已排空本轮任务，两张卡均恢复空闲。没有删除原始实验或发布数据，也没有提交论文。

关键结果另有不覆盖历史记录的独立复算。在本目录运行 python -B repeat_scoring.py，会在独立临时目录中只放入需要的原始数据，按原评分器复算最终文件、四种随机排列、联合和切分投影及周期实验，比较 27 个派生文件的字节。
