# VisContract-Revisited · R14 Pilot01

**STOP_CURRENT**　两模型 12 页留一筛选均无晋级候选。开放本页 V2 幅值帮助一项局部决策，但比不上逐头静态。没有启动独立确认。

[中文报告](summary.zh.md) · [预检协议](Goal.md) · [执行调整与排错](protocol_delta.zh.md) · [判决](verdict.json) · [证据索引](evidence_index.json)

## 无 GPU 离线复算

Python 3.11 或更新版本，安装 NumPy。在本目录中运行以下命令。保留 Python 的断言。

```bash
python -B reproduce14.py
```

程序在临时目录解开 observations.zip 中 186 个已审核 JSON，核验输入摘要，按父文档重建 27 项标准读法的损失、选步前 KL 与非退化改选，执行配套选路程序及独立的逐对比较，检查未触发分支、机器判决、参考切换和 P1 匿名记录。逐项核对 CSV 与 JSON。原始数据、GPU、登录凭据和网络均不需要。程序不复现未发布的训练原料或真实模型前向。

```bash
python -B R14_Pilot_Reference.py
python -B R14_Gates.py
python -B independent14.py
python -B attest14.py
```

前两项是补充包的代数与判据测试。后两项是本轮独立实现自检和事后固定决策审计。另有需要 PyTorch 的合成检查。test_view14.py 依赖原项目目录中的历史编码模块。补充包四个原件的指纹保留于 kit.SHA256SUMS。

## 如何读数据

- [arm_means.csv](tables/arm_means.csv) 为两款模型分列的 27 臂均值。[cal_oof.csv](tables/cal_oof.csv) 为 648 个模型、父文档、标准读法组合。P1、P2、P3 作为码字视图名时分别指种子 1401、1402、1403，和实验阶段名分开。带 P 的标准读法在页内平均三个单独结果。
- [unit_receipts.csv](tables/unit_receipts.csv) 为 1,248 个含单种子和冻结参数替换的读法记录，每页 52 项。输入摘要、拟合文件摘要和各层匿名测量摘要可以回查。每页多项联合计算，耗时为全部读法共用，不能逐臂累加。[technical.csv](tables/technical.csv) 是每个留出父文档的数值核验。
- L 为主局部损失。pre 为输出投影前的头内误差和，Lraw 为未经层归一的主损失，RV 和 RAV 分别再换参考 V 和图文总量。L32 是同一概率位移改作 FP32 归约与投影，Lbf 为同一原生载体舍入增量重评。changed 为实际回写有变化的头数层均值。空的 KLpos 和 TV 表示该臂不属预设的选择前分配比较。
- [effects.csv](tables/effects.csv) 的正数表示对照损失减候选损失为正。[independent.json](tables/independent.json) 保留对手、逐页差、删最佳页与失败原因。选择前指标和下游任务不能替代。[attribution.csv](tables/attribution.csv) 中 proxy 与 alignment 相加为 actual，repair 减 discard 为 direct。
- observations.zip 内 public/capA、crossA 是脱敏的输入、输出摘要、环境与换卡记录。public/fitA 收录每折参数、训练索引、控制供体、统计及诊断。public/evalA 收录同一低位状态的各层评分、独立实现结果与消融。resultsA 是服务器首次判据输出。压缩包不含原图、题目、答案、词元、权重或激活。public/retarget_*.json 是后续只用 CPU 复查三个评分参考的匿名结果。
- [自然审计](p1/errors.zh.md) 单列了程序识别限制。P1 的盲标是隐藏读法和得分，不涉及独立盲测集。没有人工语义核验，不能从零检出推断没有竞争错取。

## 受控环境的计算边界

真实计算使用与前轮一致的项目层级、R10 许可表、R11/A01、R12/F01 和 R13/F01 受控模块，B 使用 tf_new，Q 使用 timm_lib。runner14.sh 保留两种运行环境。敏感资产不随仓库分发。公开复算从匿名读点开始。

1. lock14.py 校验许可、历史摘要与 P1 的事前规则。在原授权评分环境，按 p1/p1.lock.json 固定顺序完成原始数据盲标和复查，离线读者只运行 p1/rebuild.py 与 p1/check.py。
2. capture14.py 采集前两页并换卡重复。fullcap14.py 继续采集其余 CAL 页并在受控机保留模型原输出投影。perms14.py 只用现有码字生成三套固定置换。decodecheck14.py 独立核对低位解码。self14.py、test_fit14.py、test_score14.py 验证代数和数值。
3. seal14.py 固定 P2 代码、折次和 P3 菜单。pipeline14.sh 为本次同目录、同日志条件下的断点入口，等待采集完成再执行 train14.py、evaluate14.py。训练与核验分进程，使用相同标签 fitA、evalA。已经完成的层只按原锁读取。切勿在已冻结目录重跑采集。
4. screen14.py 和 independent14.py 分别执行与核对门槛。collect14.py 只取白名单 JSON。retarget14.py 为判决后 CPU 只读核查，未做新前向或重新选参。P3 条件不成立，不存在该阶段的新任务结果。

本次报告覆盖一份具体预检协议。不能把它当成 V 信息的一般上界，也不能把该版本的程序检出当成视觉语义因果证明。
