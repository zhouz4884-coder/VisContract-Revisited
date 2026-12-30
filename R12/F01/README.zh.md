# VisContract-Revisited · R12 / F01

**HOLD_SCOPED · NOT_READY。** 双侧还原明显缩小了视觉 K 多一位的保留优势。尚不能按原门槛判定剩余优势超过 2 分，也没有证实稳定翻转。主要限制是对照不足以把目标 K 自身的恢复与背景误差补偿分开。旧开发集 48 个父源，独立确认用量为零。

1. [中文简报](summary.zh.md) · [完整报告](report.zh.md) · [读出与位宽的数学关系](theory.zh.md)
2. [唯一判决](verdict.json) · [五个统计族](results/primary/family.csv) · [逐项判据与余量](results/primary/thresholds.csv) · [原始与公平偏好](results/primary/preference.csv)
3. [控制、读法和交互附表](results/guide/contrasts.zh.md) · [校准稳定性](results/cal_summary/calibration.csv) · [实际费用](results/cost/pricing_summary.csv)
4. [P0 数值长表](results/p0/anonymous.csv.gz) · [P1 数值长表](results/p1/anonymous.csv.gz) · [扩展结论与触发依据](results/extension/p1.json) · [几何汇总](results/geometry/geo12_uniform.csv)
5. [两路数值检查](results/primary/verification.json) · [运行摘要](results/resources/summary.json) · [锁和证据索引](evidence_index.json)

## 只用 CPU 复算

解压可分享副本，进入含本说明的目录。使用开启断言的 Python 3.10 以上和 NumPy 1.22 以上。工作站复算不导入 GPU 和数据集，也无须网络。

~~~bash
python -B verify.py
~~~

程序先核对分享文件的 SHA-256 清单，检查主表的文档身份、每页两问较低值和固定历史 KL，再用原成对索引从匿名列重建两套主统计，比较 76 个主要量、分层与非分层区间、阈值判断和原判决。最后用 P1 的逐文档分重验 S 和 D 以及与 P0 的闭合。附加 Q 原始平移路径保留在长表，两个主实现为 residual 和 shift。U 与 soft 在 0–100 范围，KL 为自然对数；非代表 B 组只要求固定历史，生成栏留空。anonymous_parent 是父源摘要。group 是来源组序号，源编号与读者关系见 [分组表](results/geometry/geo12_groups.csv)。执行主键包含受控任务标识和文档，不能以重复轨迹增加样本量。

受控版先由未舍入的评分回执计算首路，由独立的匿名 CSV 再算第二路。分享版只能核对数值复算，不具备重新生成和原题重评分所需的私有输入。分享目录不包含原题文字、原图、标签、词元序列、未量化行、模型、地址或设备序列号。本轮不发往 GitHub。

## 在原受控环境重演

以下命令在原有权限与挂载齐全时使用。原件和失败记录只读保留；完整重演应在与原项目隔离的同构副本内保留 F01 的相对层次，并给重演记录新的父运行号。不要对已经封存的运行直接覆盖。完整作业入口和实际顺序见受控区的 jobs/run.jsonl、jobs.expected.jsonl、allocation.json 与 calendar.json。表格中只用成功的后继批次。每条工作记录的程序、时间、显存与卡时见 [执行台账](results/resources/executions.csv)。

1. 历史核对依赖原 R10 白名单与锁、R11 A01 的预问题归档、已用的 CAL 张量和开发控制回执。清点旧版本摘要，运行附录、自测、只读公开副本验证，再生成 history12.json。工作站从旧的两问物化副本按原题号及父源精确取出问题，预存旧公开题库对应的 96 个物理行号。独立与候补数据不在允许范围。不加载原项目的自动发现或样本选择入口。
2. 服务器将 DISK 指向原数据盘根，解释器取该盘 envs/revbatch-cu128/bin/python。导出只读离线变量，保持原始 PyTorch 2.9.1+cu128、BF16、原权重和各模型的 Transformers 版本。执行环境中固定 OMP_NUM_THREADS=2、MKL_NUM_THREADS=1、OPENBLAS_NUM_THREADS=1、TOKENIZERS_PARALLELISM=false、HF_HUB_OFFLINE=1、TRANSFORMERS_OFFLINE=1、PYTHONDONTWRITEBYTECODE=1。在新的 F01 运行副本用 guard12.py 核对数据、输入、旧锁、权重映射和拒绝路径。校准前先生成协议锁及逻辑矩阵。驱动器在 R11 工作目录读原模块，所有写入由当前 F01 锚定。
3. 校准入口如下。每张卡一次一个模型。代码及依赖需由协议锁校验，重演时按新时间和实物生成新的锁链，不复制旧签名。两个队列在不同的终端并行运行。

~~~bash
PY="$DISK/envs/revbatch-cu128/bin/python"
"$PY" -Bu queue12.py 0 - CalB,B,calibrate12.py CalE,E,calibrate12.py CalN,N,calibrate12.py
"$PY" -Bu queue12.py 1 - CalQ2,Q,calibrate12b.py CalM,M,calibrate12.py
~~~

最初 CalQ 完成全部页后，汇总代码把外部 24/42 当成具有 GLOBAL 别名，导致断言读到不存在的键。修复只把检查限定于确有两种作用范围的格。重跑全套 Q 三条件，replaycal12.py 按原始失败任务保留的 144 个页网格逐词逐文件检查。全新无失败副本可直接使用修正后的 Q 入口。部署前先确认每个候选的原生单条 KL、读法和共享表，按 freeze12.py 写入 calibration.lock.json 与 execution.lock.json。

4. 先对每模型的 j=0、24 交换设备。例子如下，其余任务按 allocation.json 和 schedule12.py 的 dispatch 展开。双卡全部通过后再跑 j=1、25 及后续页，起止参数代表 ORDER 中的位置。旧验收脚本缺失 math 导入，使用补丁 audit12r.py 与 resume12.py 中的验收及调度段，无需重跑已通过的 GPU 页面。resume12.py 作为恢复脚本绑定原故障和补丁摘要，仅用于原运行。干净重演直接用改正后的核验函数和队列。

~~~bash
"$PY" -Bu queue12.py 0 - StartB,B,execute12c.py,P0,0,2
"$PY" -Bu queue12.py 1 - SwapB,B,execute12c.py,cross,0,2
"$PY" -Bu queue12.py 0 - AllB,B,execute12c.py,P0,2,48 AllE,E,execute12c.py,P0,2,48 AllN,N,execute12c.py,P0,2,48
"$PY" -Bu queue12.py 1 - AllQ,Q,execute12c.py,P0,2,48 AllM,M,execute12c.py,P0,2,48
"$PY" -Bu seal12r.py P0 audit/p0
"$PY" -Bu seal12r.py P0 audit/p0 commit
~~~

5. 只有检查完所有实物、同卡及跨卡、固定历史、端点及旧结果的回执后，才把受控记录回读到工作站。在原授权离线环境执行 grade12.py，传入服务器实际输出的 P0.receipt.json 全文件 SHA-256。metric12.py 从核准的旧函数抽取规范化、ANLS 和定点读取逻辑。只取允许的 96 行，另算未加阈值的编辑相似度。原题答案不进入 GPU。扩展也须单独封存。示例变量由对应回执产生。

~~~bash
python -Bu grade12.py P0 "$P0_SHA" results/p0
python -Bu judge12.py primary results/p0 results/primary
~~~

6. P1 只在已产生的 P1.gate.json 指示相应条件为真时运行。本次 D、S 都触发。两卡按锁定分工完成 6 个代表组以及 B 的 14 号源全部 32 个子集，S 的 switch 和 copy 对应按读者换表与复制局部 K 后在副本上替换。两实现的结果无需相互推测。

~~~bash
"$PY" -Bu queue12.py 0 - AxisB,B,execute12c.py,D,0,48 SetsB,B,execute12c.py,S,0,48 AxisE,E,execute12c.py,D,0,48
"$PY" -Bu queue12.py 1 - AxisQ,Q,execute12c.py,D,0,48
"$PY" -Bu seal12r.py P1 audit/p1
"$PY" -Bu seal12r.py P1 audit/p1 commit
python -Bu grade12r.py P1 "$P1_SHA" results/plus2
python -Bu judge12.py extensions results/p0 results/plus2 results/extension
~~~

7. P1 首次离线制表按单个 P1 总键读取计数，实际回执分别记录 D 和 S，故在落表前报错。修复后的 grade12r.py 分支逐个及合计核对。完整重新评分并命名 results/plus2，核对 SHA-256 后将其内容无改动复制到空的 results/p1 供复算使用。原 P0 判决摘要在追加前后相同。历史脚本引用原工作区的不可分发输入，分享包仅保留离线数值复算所需代码与证据。外部对照的源版本、与作者实现不一致的边界和 KIVI 的使用范围见 [主报告](report.zh.md)。各读法额外的计算、档案和时长单列，不由别名数量推导实际部署加速。
