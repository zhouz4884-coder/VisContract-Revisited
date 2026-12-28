# Drift 开发探针

[设计与可证伪条件](../审视/机理与主张.md)。本目录只提供同形状模拟，不写实体 KV 文件。输入为 R6 已测的 Doc_test 96 个父文档，每图一问。12 页 dev 来自 Doc_ring，与各模型 Price 校准的图像 SHA 和题号逐项核对。4 E2B 使用修复后的 PriceFixB。端到端时延与独立文件效果尚待另测。

## 接口

在 R8 根目录运行。推理侧只增加 [probe.py](probe.py)，依赖根目录 engine4、visual、position_plan、tight_plan、prior、协议及模型清单和旧 Price 环境。PYTHONPATH 在原运行环境应包括当前目录和相应依赖路径，如 4 E2B 用 .:tf_new，3n E2B 用 .:timm_lib。以下各命令按环境分别调用。

```text
python -Bu Drift/probe.py DriftSmoke B --count 2
python -Bu Drift/probe.py DriftB B
python -Bu Drift/probe.py DriftN N
python -Bu pack.py DriftB DriftN
```

每次需新目录。打包后只在本机解开两个 JSON 至 R8/results 并评分。支持传入 JSON 路径或含 env.json、i0000.json 等文件的原目录。评分器默认只打印，显式指定 --out 才写逐题 CSV、读者诊断 CSV 和摘要 JSON。输出文件不覆盖已有记录。

```text
python -B Drift/check_cpu.py
python -B Drift/score_drift.py DriftB DriftN --out results/DriftAudit
```

## 读数

- 完整参考 full，强校准基线 joint，结构 last。联合校准布局和 last 采用同一 DivPrune 排序、相同视觉字节，均不作数量补偿。
- fit 仅写一次旋转后的完整源 K 修正。temp 拟合一个每物理头标量，mean 沿平均查询拟合秩一方向，writer 仅用产生层做同秩回归，negative 反向施加修正。权重在 dev 上由相同完整贪心历史拟合。每图都先形成 K，再把该图的真实问题交给后缀计算。标量和均值对照依然使用相同校准页。未读新页真实查询来决定拟合参数或行布局。
- oracle_q 用对应完整支路的 Q 计算图像和文字注意力。oracle_m 只替换图内位置分布，保留本支路图文总概率和文本相对分配。两者各有独立密集副本，每步强制输入各自干预分支上一词，不能用作推理方案。oracle_m 应与同一显式 FP32 实现的 joint_fp 比。joint 与 joint_fp 的差用于估计算子影响。另设 joint 同批重复分支。
- 自由生成最多 24 词。共同历史采用完整分支的最多四个预测位置，分别汇总最终 logits KL 和每个读者的查询均方差、中心化图像分数均方差、图内分布 KL、图内条件值均方差与图像总概率绝对差。q_mse 记录真实输入 Q，修正已折入 K，判断方法效果优先看实际分数和真实生成。输出 paired 的 ANLS 正数表示左臂好，kl_improvement 正数表示左臂损害较小。区间仅是开发性逐项 95% 配对重抽。
- 首题同路径重复，每 12 页与完整原生贪心比较去终止词后的输出。评分使用真实本地 DocVQA 接口。合成 CPU 检查覆盖零漂移、已知秩二漂移、分区公式、14 臂独立轨迹和密集副本隔离。不代替真实模型运行。
