# R10 A1/A2 接口与判读

本组模块只消费主程序传入的内存对象。无样本枚举、模型下载、读标签或结果目录扫描。推理依赖经主程序核验的 R8 `engine4`、`batch8` 和 `low_archive`。调用者负责协议冻结、数据白名单、路径/链接拒绝、检查点、逐页归档、运行记录、模型环境和保存输出。只处理指定旧开发页。CAL12 不进入本组评分。四格、教师和双端点都是诊断。

## GPU 调用

```python
import torch, aa10, aa10_native
torch.backends.cuda.matmul.allow_tf32 = False
packets = {"J": {"ls": ls_J, "ip": ip_J}, "F": {"ls": ls_F, "ip": ip_F}}
a = aa10.run_page(p, packets, scope="all", probe=False, audit=True)
b = aa10_native.run_page(p, packets, scope="all", probe=False, audit=True,
                         mask_dtype="fp32")
private = aa10.run_page(p, {"J": packets["J"]}, scope="private", legacy=True,
                        probe=False, audit=True)
```

- 每个包是主程序已重开并核对字节的 `(start, blocks)`，物理源列表每项为一对 K/V，张量 `[1,KV头数,start,头维]`。原始 LS 和 IP 的 V、全部局部源、非图像前缀都须相同。私有诊断在内存中固定共享源为 LS，仅取私有全局源的 IP K。作用域由 owner 表确定，所有共享读者读取对应物理源。
- p 提供 `model, start, s, N, full, histories(), seq(1, text)`。首问、以完整首答为历史的固定二问分别计算完整词表前向 KL。自主二问只读当前分支首答。保留真实 EOS、逐步 top-2 间隔、输入摘要与每轮宽度。不传标签，不在混合自主历史间计算 KL。
- `probe=True` 只做首问和固定二问的首个回答位置，`first` 和 `own` 为 None，不能送评分函数。详细 `audit=True` 推荐至少每个模型、预算、作用域的首个旧页和已知首个旧分歧例，审查正常解码。其他页继续保留每头分区、所有解码步骤的局部最大误差与端点比对。单页审计新旧范围分开。
- 主运行输出存作 `a`，独立 ORIG 追加运行存作 `b` 或另一个匹配的页记录。调用者先核验同模型、预算、操作范围、页、历史、真实文件摘要后再连接。不同掩码精度必须独立命名。默认由程序另跑单条原生。如外部完全核对同输入、同版本、同历史、同文件后需重用，可传 `native={layout:{"solo0": old0, "solo1": old1}}`，值须为原来本程序的完整答案块，禁止传跨页或跨范围记录。

## 计算路径

- `aa10.py` + `aa10_ops.py` 的 `a["layouts"][layout]["answers"]` 中，solo0/1 是独立单条 R8 原生，native0/1 是 12 槽同批原生，direct0/1 是同批在作用层做完整联合 softmax 的 FP32 eager 两端。split00/10/01/11 显式分区后相加，shift00/10/01/11 先平移视觉分数，再联合 softmax。下标依次为质量来源与内容来源，0 是 LS，1 是 IP。每一步都在当前分支的同一入端查询上取两种源，不跨槽搬运文本状态。未采用端点旁路。完整教师与对照批次等宽。真实运行只允许已核无注意力 softcap 的内核，读取实际 scaling，不另补维度因子。合成算子另测 softcap。
- `legacy=True` 额外产生 `a["legacy"]["answers"]`。B 按旧单 KV 头矩阵顺序，E/N/M 按双 KV 头顺序。完整复算旧 17 槽及其组合次序。old、end 为原生私有两端，joint 是旧的原生 LS 输出加 FP32 重组差，cc00 至 cc11 是旧版整段重建。先核 old/no_op、old/old_copy、full/full_copy，报告 end/joint 和 end/cc11 的全部分叉。与旧任务分逐页回归须由主程序用原始 DEV2 清单和已核旧结果比对。
- `aa10_native.py` 对每个布局执行 8 槽。native0/1 走普通 R8 ORIG，nshift00/10/01/11 将同一查询得到的 A_i−A_j 加到可见图像的注意力掩码后，对实际 K_j、V 重新执行 ORIG。sham0/1 用同一逐头掩码接口固定零偏置。所有槽的两次 ORIG 全形状一致，第一次掩码为 [B,1,T,K]，第二次为 [B,H,T,K]。这可能改变内核，需查看 `native_zero_exact` 以及 sham 的实际序列。默认 FP32 传递偏置；BF16 是另列的舍入敏感性版本。核验 ORIG 时仍包括 R8 对 Gemma 4 特定长度的 FP32 修复。不能把新接口称为未改动所有底层算子。
- 每臂输出 `first, own, history, kl, sequence`，其中 kl 为首问与固定二问各自首词，sequence 保留含 EOS 的 ids、间隔、真实长度、补齐宽度，固定二问只取首词。compare 各项记录首个分歧、top-2 间隔与共同历史最大 logits 差。若首答不同导致自主二问历史不同，对应 logits 比较记空。局部 FP32 控制按分量计算 `|split−shift|/(1e−5+1e−4|shift|)`。diagnostics.heads 每项是一组 `[(阶段, 层号), [槽,头,量]]`，末维名称见 head_columns。abs、ratio 是有效位置最大值，分区与 FP64 参照取末个有效查询。FP64 仅详细审计运行。diagnostics.trace 含详细审计中的各层 q、文本 k/v、注意力、o_proj、层输出差，保留第一预测与共同历史首个分歧的步骤。投影后与残差比较采用真实前向钩子，含传播影响。跨槽历史已不相同时不能视为同输入误差。

## 评分和判级

```python
from aa10_endpoint import page, summary
# 先按调用者的白名单、页身份、模板、输入摘要、文件和锁校验，再在工作站执行
one = page(a, qids, score_id, nshift=b)  # 可选 nshift 留空则只判原两条
panel = summary(verified_pages)         # 每项均为一个 one
```

- `score_id(qid,text)` 给原 0–1 ANLS。调用者须核验父源不重、所有分臂齐全、预算与作用范围相同，并按原顺序逐模型分组。不要用传入函数去发现其他标签。结果索引指传入 rows 的相对次序。不能仅凭两条提问相同判定两个不同父源重复。
- `one["effects"]["U"]` 和 `panel["effects"]["U"]` 的 solo、native、direct、nbase 分别为单条、12 槽原生、12 槽匹配完整 FP32 与 8 槽原生。split、shift、nshift 各自独立重算 D、I、H、C_alpha、C_m、非加性、逐页 closer 和总体 closer_means，正值代表总量臂更近。KL 表使用负 KL 作为越大越好的分数，绝对 KL 在 layouts.scores 内。J 私有单布局没有 H。
- `panel["layouts"][layout]` 给原两种重建的判级。需详细页的 nohook 对照、所有页局部与假干预通过、同批原生和独立单条的序列与 U 通过并且两条机制方向一致，才可给 CLOSED_NATIVE。若只有 direct 匹配且局部/假干预通过，给 MATCHED_ONLY。其余 UNRESOLVED。私有单布局另看 native_sequences，不能据此宣称两策略的 H。诊断程序保留固定二问首词一致性作为保守附加核对，也单列每种分叉及 U。
- 补充的 `panel["layouts"][layout]["nshift"]` 包含 local、zero_exact、sham、batch、solo、direction_agrees、status、strict_combined 和所有逐页分叉。status 判断第三条自身能否对应原生，要求方向与两个独立公式也一致。strict_combined 还要求两个显式方法也达到原生闭合。原先两种重建的失败必须单列，第三条不能覆盖。若零掩码引起差异，保留失败及 mask_dtype，不能以更换比较组消除差异。最终判决仍须按完整预先固定的开发批、B/E 两模型门槛与主程序的统计协议完成。

## 白名单端点定位入口

```powershell
python -B -X utf8 aa10_audit.py Reg B --slots 0 5
python -B -X utf8 aa10_audit.py Reg M --slots 0 18
python -B -X utf8 aa10_audit.py Old M
python -B -X utf8 aa10_audit.py Mech B
```

命令行仅做无标签定位。只按阶段和检查点点取 `results/Reg{tag}/probe{j}.json`、`results/Old{tag}/i{j:04d}.json` 和 `results/Mech{tag}/i{j:04d}.json`。槽号上界分别是 23、23、47，逐路径拒绝符号链接和目录联接，不扫描目录。Reg 是有意选择的定位槽，其余未跑的槽不算缺失的正式开发页。显式 `--full` 附逐页明细，最多一份内部调用摘要，不包含答案正文。

```python
import aa10_audit as audit
r = audit.collect("Old", "M", score_id=score_id, manifest=old_manifest,
                  legacy_reference=old_rows)  # 最后一个参数可选
s = r["groups"]["a"]
# s["checks"]、s["pairs"]、s["pages"] 和完整生成面板的 s["graded"]
```

`old_manifest` 是调用者已经审核的旧页字典，键为 dialog96 原下标，值含 sha、parent、qids。只由主程序在允许开分时传入旧评分器。无需评分时直接调用 `collect(stage, tag)`。若旧 17 槽输出要逐项比较，old_rows 为相同索引的旧记录字典，字段含 index、src、common、answers。实际工序若把同一页的多个预算结果放在不同子项，groups 键为对应字段路径。若不用文件入口，单页纯内存数值接口为 `audit.numeric(a, nshift=b, old_reference=original)`，后两项可选。只传入已经过授权主程序核验的记录。身份、预算、重复页、生成缺项或运行版本未核实前不得进行正式合并。

增加的 `aa10_same.py` 继承原生 8 槽路径，不改变分支顺序，接口与 aa10_native.run_page 相同。详细定位页可另运行，计算每个活跃读点在同一真实查询下的 ORIG、split、shift、未平移 direct 及各自舍入后的直接误差。诊断量不参与前向写回。字段 same_input、same_input_fp64、same_input_max_by_slot 中的 8 槽次序同上。对非端点的未平移 direct 比较是动作量，不是数值误差。不能以 8 槽同位的局部核验替代 12 槽两条完整轨迹的分叉比例。

### 实际 maina10.py 结果

`aa10_audit.collect("Mech", tag)` 同时匹配每个预算内的 `a` 和 `nshift`。主档键为 `groups["results/1.25/a"]`，B/M 的边界档采用 `groups["results/1.5/a"]`。E/N 的 1.50 位只做单条部署，核对这四个键后不作为机制面板。物理映射按实际记录逐层核对，再验证全部 J/F 同费和别名一致。旧 17 槽的 `reg` 是旧输出是否匹配的两项布尔记录。若另传经核的原始 `legacy_reference`，可在主程序通告允许开分之后复核旧分差。

```powershell
python -B -X utf8 aa10_report.py Reg B E N M
python -B -X utf8 aa10_report.py Old B E N M
python -B -X utf8 aa10_report.py Mech B E N M
```

`aa10_report.render([result_1, result_2, ...])` 返回中文 Markdown 字符串，调用者可在最终主报告中使用。命令行运行默认不写文件、不加载评分器。包含旧顺序真实首处分叉、逐层误差、同形状与单条差异、假干预、数值控制和物理映射。不同输入的层间偏差不作同输入解释。

另有可选的 `aa10_hfproof.check(m)`，在已经加载的实际模型上执行。不读任何图像、问题、样本或标签。用合成全零 Q/K 和分组常量 V，通过各层真实 ORIG，验证第 h 头的输出为 `sigmoid(偏置_h) × (KV组序号+1)`。若全头误用第 0 头掩码，头间斜率检验将失败。该项用来发现实现或内核不兼容，不足以判定真实端点是否闭合。

### Second 的重启与离线汇总

R8 的实际 ORIG 接口在首轮无法接受 FP32 偏置掩码。正式重启分开保存为 Second{tag}，传入 `mask_dtype="bf16"`。不能把首轮与重启的结果拼接。无标签复核只用 `aa10_audit.collect("Second", tag)` 或 `python -B -X utf8 aa10_report.py Second B E N M`。作用范围、组内对照与物理映射检查和 Mech 相同。nshift 按字面记录施加到每个头的 BF16 偏置，须同时检查舍入、零掩码、同槽自移植和其他两条完整生成轨迹。独立的假问题掩码探针对被拒绝的 FP32 调用记录错误，并继续 BF16 的测试。

仅在主程序允许开分后运行以下接口。所有 48 页齐备后才能按模型汇总。manifest 是旧页原 index 到 parent、sha、qids 的映射，允许将 qids 命名为 ids。模型顺序按 B、E、N、M 固定，逐检查点对齐所有父源。前 24 个槽为 DEV2，后 24 个为 DEV1。分析过程不打开额外参考文件。

```python
import aa10_stats
result = aa10_stats.collect(score_id, manifest, tags="BENM",
                            out="measurements/A2_A3_v1", stage="Second")
```

输出路径必须是 R10 内尚未存在的目录。省略 out 时只返回对象。stats.json 与返回对象包含各模型、BE、NM、BM、全体，以及 DEV、DEV1、DEV2 的独立比较。rows.json 保存每页原始分数、各条件分歧位置、分支费用与均值或词元缺失检查所需的信息，不保存答案正文。effects.csv 保存逐项估计与删一信息，summary.zh.md 和 endpoint.zh.md 给出中文汇总。组内 I 不因数值失败被跨路径替换，缺乏闭合证据的整族混合机制不计算合并主张。只有 B/M 的 1.50 位档具备完整四格。

- `decision.I` 取 1.25 位四模型的单条原生 J/F 收益差，`decision.H_BE` 分列 split、shift、nshift 读法的 H、总量、内容、过冲。只有各自端点通过时才可能涉及原生解释。附加 nshift 的通过不能覆盖原先的失败。
- `stats[rate][batch][group].by_metric.U` 提供每个对比。KL 采用负 KL 效应，绝对 KL 另存在 arm_means。原生部署 17 槽、单条、12 槽、8 槽四个路径分开。模型子集调用只供核验，不能替代四模型的 I。
- 接收组与其余组的开关、纯增 K 与其余变化的隔离均用 17 槽部署结果，记录实际批次和掩码补齐宽度。addK 与 rest 不等费。若采购组或均值受跨批浮点差异影响，应在解释时指明。分组等权后，按父文档固定种子 6122811 配对重抽 50,000 次。每次保留全部模型、两问、增益和干预的相关性。

### 独立单条修复 Fix

```python
import aa10_repair
fix = aa10_repair.run_page(p, packets, S=1, audit=True)
```

该诊断使用真实 K_j 的原生读取 Y_j。把全量分区重建写作 f(i,j)=α_i m_j+(1−α_i)t。残差方法逐行应用 Y_j+(α_i−α_j)(m_j−t)，在实数运算中相当于 f(i,j)+[Y_j−f(j,j)]，把原生读核相对显式公式的差保留在每个混合格。独立方法在相同 K_j 与本行查询下计算 A_i−A_j，转换为 BF16 加法掩码再调用 ORIG。两个分支代码对所有行都会执行，选择返回值只依据实现角色。真正的 00 或 11 没有按端点替换输出。诊断同时记录两公式的浮点差、掩码舍入、原生输出残差、请求与实际改变的头次。

S=1 对每张布局的 native0/1、sham0/1、residual00/10/01/11、nshift00/10/01/11 分别从新建缓存完整解码，两问均不补齐。S=12 另做成组敏感性，只能单列。详细定位页还运行完全关闭新增逻辑的原生端点。旧版 split、shift、8 槽偏置与其失败都保留。新实现不能回填旧分数，也不能从端点的增量为零推出混合格没有数值误差。

```powershell
python -B -X utf8 aa10_repair_stats.py B M --slots 0 1
python -B -X utf8 aa10_repair_test.py
```

命令行默认不加载评分。仅按模型及固定槽号读取 Fix 和对应 Second 的原始记录，验证父页、输入、历史、前版记录哈希和已报物理费用。端点比较包括真正生成的停止符、逐步共同历史 logits 最大差、固定二问首词和关钩对照。只有最终获准开分后，以旧清单与旧评分器调用 `aa10_repair_stats.collect(score_id,manifest,tags="BENM",out="measurements/A2_FIX_v1")`。输出单独存储原始端点与两条路径内各自计算的 D、I、H、C 和方向，预设 B/E 成组及其门槛独立判断。若任一检查点未达到端点要求，全体四模型的机制效应不合并。其余旧版 A2 与 A3 的原生部署、接收与供款统计仍取原 aa10_stats 接口，禁止跨版本混拼端点。

## 离线测试

```powershell
python -B -X utf8 aa10_test.py
python -B -X utf8 aa10_check.py
python -B -X utf8 aa10_statstest.py
```

纯 CPU 检查采用固定种子，不加载任何样本或权重。覆盖二种 GQA 分组、布尔与加法掩码、空分区、softcap、33/65 长度、FP64 参考、四种层表的小型网络、历史解码和假干预拒绝。测试不代表 GPU 实测。不调用主程序的资料加载或自动发现逻辑。

