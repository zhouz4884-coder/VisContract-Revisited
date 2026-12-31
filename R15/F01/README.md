# VisContract-Revisited · R15 F01

[中文研究报告](summary.zh.md) · [机器判决](verdict.json) · [数据和执行审计](protocol_notes.zh.md) · [最初设计](design.zh.md) · [锁定的新材料验证](natural_plan.zh.md) · [追加诊断](probe_protocol.zh.md)

## 读数顺序

1. [共享源和统一方向](xi_results.zh.md) 从旧 12 页的实际低位读点重放两种 V 解码增益，检查符号、实质改选、精确恢复与镜像。B 是 Gemma 4 E2B，Q 是 Qwen2.5-VL-7B。图与数值见 [方向图](direction.png)、[向量版](direction.pdf) 和 [匿名明细](public/xi_Q.json)。
2. [E4B 的 48 页路径干预](pathstats.zh.md) 先复现 GL 和 GG 的历史首问，再改变前文和当前读法。八格及第一次词元替换属于诊断，不能当成实际可用方法。E 是 Gemma 4 E4B。
3. [96 份新财报的匹配几何与路径](transfer.zh.md) 和 [新自然问答](public/new_scores.csv) 分开记录。表内 U 为两问较低 ANLS 乘 100。两项主比较和所有解释性比较见 [new_stats.json](public/new_stats.json)。K 参考为同 V 的读出，J/RV 换成原始 V，RAV 再换参考总量。
4. [历史复算](history/README.zh.md) 单列了原回复中的数字，包括旧记录的重复划分和全划分计算。其余历史材料与本次验证不混作独立样本。

## 独立复算

在本目录运行，建议 Python 3.11 或更新版本，安装 NumPy，保留默认断言。无需模型、网络、原始财报或私有凭据。

```bash
python -B replay15.py
```

程序核对清单和压缩包中逐页 JSON 的摘要，解到独立临时目录，重建固定读点和干预统计。再独立复算两组校准选择、1,440 个模型与读法的逐页记录、两项主比较及解释性对照，并核验公开判决数字。数值以输出和条件记录为起点，不能通过匿名表重新生成文字或判断每份原文的视觉语义。运行 `python -B replay15.py --history` 可另查 R12、R14 已发布数字，额外需要 pandas 和仓库里相应版本的历史文件。

## 文件与权限

- [记录索引](records.json) 和 [逐页明细包](records.zip) 覆盖 public/path1、public/newE、public/newQ、public/slope 与 public/slope2 五组记录（后两组为单层检查首版与复测）。文件名中的 j 为匿名序号，旧页和新页的编号互不关联。主结果与摘要文件可直接浏览。临时解包后不覆盖已有文件。
- 研究材料来自 [TAT-DQA](https://nextplusplus.github.io/TAT-DQA/) 的训练分区，采用项目的两问流程及计分，授权和处理见[协议记录](protocol_notes.zh.md)。匿名来源、过滤和高清渲染规则分别见 [原始锁](new15.lock.json)、[渲染锁](new15_hd.lock.json) 和 [校验清单](new15_hd_manifest.json)。数据生成和受控评分脚本保留用于审计，离线复算不调用这些入口。
- public/integrity.json 内的干预生效头数统计只来自 Q 读法回调，E 用每次调用次数与八格零对照单独核验。67 项解释性比较的事后同时区间见 [敏感性表](public/sensitivity.json)，不替代两项主比较。
- 运行器使用原 R10 至 R14 的受控目录及库版本。runner15.sh 按原有环境选择解释器。common15.py 和 read15.py 校验历史数据绑定、读取端点和掩码；worker15.py 与 resident15.py 分别使用历史模式和新图片模式。public/run_*.json 给出版本、参数、计时及状态。早期失败的校准脚本保存在 prior/，修正版本是 cal15.py。无需重跑冻结工作区。
- 实际重算视觉前缀、运行模型和核原答需要原受控环境。公开数据不包含图像、题面、参考答案或生成答串、词元编号、原始激活、模型权重、设备序列号或私有连接信息。计算源码不等于可在任意机器完整重新推理的模型发行版。
