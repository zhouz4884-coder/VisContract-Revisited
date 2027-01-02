# R17 · 事实未变，错值去了谁那里

**[中文研究报告](report.zh.md) · [主结果图](figures/address.png) · [作图数据](figures/address.csv) · [原始判据](protocol/rules.json)**

这里检验两份分别正确的文档能否安全地交换共有后段缓存。研究分三层，依次检查事前能否预报错误的去向、改回指定对应关系能否救回答案，以及只改变一次读取能否双向改变同一个回答。结果均来自开发材料。独立集和候补集维持封存。

## 在 CPU 上核算

从仓库中的 `R17` 目录执行。统计只依赖 Python 和 NumPy，复核用 NumPy 2.1.3。请保留断言及仓库文件原始字节。启用换行转换的系统可以在干净目录用 `git -c core.autocrlf=false clone` 获取。

```sh
python -B recompute.py
python -B recompute.py --strata start_check.csv --location location_check.csv
```

程序从匿名父组数据恢复各统计量均值和预选区间，独立重建 50,000 次有放回配对抽样、条件分母、数据库等簇权重、三种等价的对齐统计、交互、抽样回放凭据和冻结摘要。它另外重建合成输入并核对摘要。可选输出按活动记录组起点分层和末次读取的双向事件统计，属于事后描述。location 表中 start=0 合并所有父组，其余为从 1 开始计数的活动组起点。对所有数字逐题重新生成需要另行运行模型。公开材料不含生成文本、问题原文、原始标签、图像、权重或缓存。

图由 `python -B draw.py` 生成，依赖 Matplotlib 3.10 与一种支持中文的字体。报告采用 183 × 125 mm 量化组合图。PNG、可编辑 SVG 和 PDF 使用相同的绘图代码。重绘会重写图件并可能改变时间或字体元数据，建议在副本中进行。

## 读懂目录

- `formal/lock.json` 冻结 Qwen、Gemma 的设计、先验预报摘要、模型结构、校准和实现。Llama 在自身正式生成前以 `formal/lock_L.json` 接入，继承同一主协议。时间为服务器 Unix 秒。锁文件有本地时间顺序和摘要校验，没有第三方事前登记。
- `results/{Q,E,L}/{面板}/summary.json` 中的比例乘 100 后为百分数，差值乘 100 后为百分点。置信区间在 `ci95`。计数分母含重复使用的原生条件。数据库任务报告按簇等权的均值，未加权的计数比可以与之略有差异。退化区间不判为方向证据。
- `contrasts.json` 给出匿名父组向量、簇号和条件分母。`audit.json` 给出原始记录摘要、重复数、占用峰值和分块差异。`heads.json` 与 `heads_parents.json` 记录头内测量和干预。没有保存可供重新选头的逐题激活。被测模型和设定见 [backbone.json](protocol/backbone.json)。
- `letter` 为唯一主面板，只有 Q 的 `11.A` 是主检验。`deep` 是其中 48 组。`number` 换数字连接符。`boxquery` 直接按箱号提问。`offset_same` 与 `offset` 区分同长度填充和行号冲突。`xfer` 同时换实体、连接符、措辞、后表排列并增加一行干扰。`image` 与 `blank` 分别用合成图片和同尺寸白图替代前表。图文仅适用于 Q、E。
- [natural](natural/README.md) 公开数据来源、归属、重建和核验方法。结果在 `results/*/natural`。另外的 `anchor.json` 汇总其中八个保留原问题措辞的重复布局。它们仍采用投影后的表格。
- `nonself`、`pulse` 和 L 的 `format_letter`、`format_natural` 是分开归档的追加诊断。另有针对误差去向的事后拆分 `resolution_letter` 与 `resolution_pulse`，用 `src/resolution.py` 从同一批已冻结完整回答计算。前三类对应脚本分别为 `strength.py`、`pulse.py` 和 `format_check.py`。新增诊断均未换掉原始结果。成本可由 `results/*/cost.json`、`anchor.json` 和 `formal` 下的补测凭据核算。主程序的调用时间包含加载后的 CPU 工作和等待，不能视作纯 GPU 核心运行时间。
- [固定干预](src/jobs17.py)、[读取时刻与头](src/readops.py)、[数学核验](src/geo17.py)、[统计](src/stats17.py)、[双向补测](src/pulse_stats.py) 分别给出处理和判定实现。原始 23 个锁定文件按字节保留，后加的汇总和辅助工具单独列入 `SHA256SUMS`。

## 复建模型端实验

原始入口保留研究机的相对目录布局，不能在归档目录直接重启。新运行使用独立空目录和新的锁。以下给出重建顺序，实际加载路径、离线模型、字体、两个版本的 Transformers 和原始数据库需本地准备。改变模型、运行库、字体或词元化会影响一致性，修改后应作为新运行记录。

1. 按 [数据库说明](natural/README.md) 生成 `private/natural/panels.jsonl`。在新运行目录保留 `protocol/` 和 `formal/lock.json` 的 `files` 中列出的源码，将原归档锁留在外部。准备空的 `runtime/`、`logs/` 和 `formal/`。运行 `python -B src/tables17.py input_b`。将相同的校准文件 `input_b/cal_facts.jsonl` 复制到 `input/cal_facts.jsonl`。运行 `python -B src/support17.py`。与归档的 material、truth、prediction 摘要核对。
2. 用 `protocol/backbone.json` 的 Q、E、L 顺序验证实际模型文件 SHA-256，将验证后的摘要按同一格式写入 `runtime/weights.txt`。模型实际运行使用 BF16、eager attention、单进程单卡、贪心生成。Q、L 用 Transformers 4.57.6，E 用 5.22.1。原环境由 `src/env.sh` 指定。L 的日期字段固定，路径在 `src/loader_L.py`。
3. 每台工作进程以 `bash src/env.sh 0 Q loader17 a` 或 `bash src/env.sh 1 E loader17 a` 启动。由 `src/queue17.py` 的 `send` 和 `wait` 按顺序提交下列预检。正式版本复建时两次词元检查均可用最终输入，原始 a 是扩样前的工程记录。零号、二号工作只用校准输入。
   
```python
from queue17 import send, wait  # PYTHONPATH=src
for t in "QE":
    modes = ["letter", "offset", "number", "image"]
    send(t, 0, "pilot17", styles=modes, run=True)
    send(t, 1, "heads17")
    send(t, 2, "test17", cases=[[x, i] for i, x in enumerate(modes)], label="T1")
    send(t, 3, "check17", stage="power")
    for j, version in enumerate("ab", 4):
        send(t, j, "check17", stage="token", version=version)
    for j in range(6):
        wait(t, j)
```

4. 用 `python -B src/lock17.py` 生成新锁后，在两个进程分别运行 `python -B src/queue17.py Q 6` 和 `python -B src/queue17.py E 6`。校准、运动、词元、环境和预报摘要一致时才会形成完整面板。原锁的时间戳和计时自然会变化。按 `src/auto17.py` 在首张空闲卡上校准、加锁并运行 L。抽样回放由队列自动执行。
5. 其余脚本在锁后加入。按模型调用 `src/env.sh` 的 `original` 与 `strength` 入口，再运行 `bash src/report17.sh NEWNAME`。若重做追加诊断，应在独立目录用新运行时间、新主锁和脚本摘要重建 `formal/pulse.json` 与 `formal/format.json`，按 `bash src/env.sh GPU TAG pulse`、`bash src/env.sh GPU L format_check letter`、`bash src/env.sh GPU L format_check natural` 执行。用 `pulse_export.py` 和 `format_check.py export` 分别统计。`resolution.py` 接收一个未使用过的输出目录名作为参数。CPU 复算入口的 `--strata` 与 `--location` 分别对应 `results/strata.csv` 和 `results/location.csv`。请勿将新结果写进历史归档。
