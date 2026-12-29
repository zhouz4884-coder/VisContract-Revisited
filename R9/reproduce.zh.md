# R9 的复核入口

项目相对路径为 R9/。R8 及其之前的结果保持原状。原始记录在本地和原实验机保存。独立候选目录中原始下载、文件归档和模型权重不属于代码交付。

## 一、先核对来源

- [建议资料的摘要](references.json)、[切分](split.json)、[原锚点](cal0.json)、[预先选择](decision_card.zh.md)。四份外部建议不代替实测。下载包内可用的三个辅助程序在 prior_kit。没有冒称存在新版压缩包里的原始投影和证据脚本。等价复核在 c9math.py、c9test.py、c9projection.py 和 r9_evidence.py。
- [三角程序的原始预测锁](results/Forecast/forecast.lock.json)、揭示环境（本地保留）及 [12 页选择](results/Forecast/calibration.lock.json) 直接来自首次运行。根目录的 [协议索引索引](../archive/rounds9-10/README.md) 与 [预测索引](predictions.lock.json) 是运行后的汇总，不能追认新的假说为事前假说。其它扩展均标为开发性。原文档的下标顺序容易混用，本项目四格一律存 00、10、01、11。
- 运行记录（本地保留） 包含完整参数、启动结束时间、显卡 UUID、进程版本和依赖源码散列；[简表](verified/runs.csv) 按实际启动排序。归档哈希（本地保留） 与 记录哈希（本地保留） 由服务器重新读文件生成。权重记录（本地保留） 对四个 Gemma 检查点核了目录清单，Qwen 是实读散列和锁定版本、文件尺寸，不宣称有额外上游 SHA 清单。
- Python 3.12.13、PyTorch 2.9.1+cu128、CUDA 12.8。Gemma 4 使用 Transformers 5.22.1，Gemma 3n 与 Qwen 用 4.57.6。使用 BF16 的已归档视觉前缀。FP32 诊断只转换同一后缀模型和已解码的缓存。多数控制为插桩推理，性能数据不能当作线上服务性能。

## 二、从原始记录计算

在 R9 目录执行。下列计算只写新的目录，分数由本机 R8 的 Doc_dialog 评分器计算。保留现有所有目录。需要本机具备原项目的离线评分数据。路径均不包含密码。

~~~powershell
python -B recheck.py local_tables
python -B plot9.py local_tables
python -B precision9.py local_precision
python -B gain_score.py local_gain
python -B ip_score.py local_ip
python -B controls9.py local_cross BENMP
python -B pooled9.py local_cross
python -B sensitivity9.py local_cross
python -B constant_score.py local_const BENM
python -B factor_score.py local_factor BENM
python -B effects9.py local_factor
python -B part_score.py local_parts BENM
python -B receipt9.py results/Audit9 local_verified
python -B c9stable.py results/Fit results/Recal2
python -B c9cost.py --verify
~~~

A、Q 和数值审计的运行说明见 [读者路径复核](analysis_A/复核.md)、[Qwen 复核](Q9结果.md)、[投影诊断](投影诊断.md)、[校准审计](C9说明.md)。CSV 列中的 gain、hurt 为按实际差值计数，ties 为其余。区间为按父源有放回、固定种子 50,000 次的百分位区间。family 指该表记录的比较数，不是对全部探索校正。所有汇总允许检查时间、散列和原始答案。新增图是复核图，不是投稿定稿。

## 三、若需在服务器重建

原工作区在服务器数据盘 experiments/visrecover_20261227/R9。模型、大文件和环境留在原盘。新重跑须在同级新目录中使用只读来源，不能把旧任务名写进旧输出目录。R9 通过只读路径复用相邻 R8 的引擎、量化文件、预测、模型清单、两套库和 dialog96；读取相邻 R5 的校准样本、R6 的先验与 R8 的 Bank 和 Talk。重跑应保留这个相对位置关系。[Qwen 文件顺序核对](results/QReceipts/checked.json) 由 qreceipts9.py 生成。运行账每条 start 的 cmd 是脚本与各参数数组，library 区分两套库，不通过逗号解析带逗号的脚本参数。

1. 先核代码、分割、权重和原有档案。按设备确认空闲，使用原环境的 Python，DISK 指向配置的数据盘，设置模型和数据离线开关。worker9.py 的参数依次为卡号、唯一标签、库目录和原 cmd，不采用密码命令行。它设置工作目录优先的 PYTHONPATH、CUDA_VISIBLE_DEVICES 并记录时间。
2. 先烟测和 Forecast。truth9.py、a9inc.py 等引用原始锁。原始证据只能用原锁复核。新生成包含时间和环境的文件会有新散列，必须在新的实验目录中封存并绑定那次的真实预测锁，不能把新旧散列或目标答案混用。结果目录不存在才可写入。所有三角预测先于 11，搜索的后验候选不能回填该阶段。
3. Fit、Recal2、SearchB、Export9、Put 和 Read 分进程执行，保留具体的标签和来源。记录同时包含故障链，重跑成功路径应跳过早期失败版本。SearchB 的 54 与 45 共用一次教师准备。按已核对的原始标签顺序恢复，先验证上游成功和文件齐全再启动下游。
4. A 插桩核对以 Inc、TraceIncN 为准；旧的 Lock、A1B、A3B、EarlyLow 用作排查。TP 是三角预测，TV 是持锁复测。Gain、IP、Cross、Factor、Partition 处理不同问题，不能混放分母。归档程序使用每个实验独立的 files 目录，Cross 与 Factor 在同一进程中档案写入后解析，其他独立读盘程序另记。双档每页同价通过文件实际长度核验，1.25 和 1.50 指净位数，不能直接当总文件压缩倍数。
5. 完成后重新读取逐个文件计算散列，用 audit9.py 在新的核对目录产生总账。下载逐页小记录，逐项核对摘要。保留真实 worker 日志，不用等待时间替代 GPU 占用时长。

## 四、排错记录

| 记录 | 原因与处置 |
|---|---|
| Smoke、Qsmoke | 首版归档模块接口错误。Qwen 45 臂带反向超显存。改用正确接口，Qwen 梯度改两臂，完整前向及自换重测 |
| CFit | 参数数组中的逗号被队列拆开。用正确传参的 Fit 核验 |
| Recal、Search | 删页后部分锚点未测，首版断言中止，依赖它的旧搜索未取到布局。Recal2 将缺表折标为不可用。732 个重跑前向逐词 KL 与原版相同。SearchB 独立完成 |
| 第一版分区重构 | 对原生内核输出整体重构会改变自身。改为原值加差，保留同批空操作、单条、去补齐和等范数对照。KL 敏感项按形状分开 |
| TTDev、TTSide | 重复反向的标量不逐位相等。保留第一次预测，逐项记录变化。前向哈希、角点和输入仍需严格一致 |
| TPStress、TTStress | 在显卡直接展开整个模型至 FP32 峰值超限，下游没有锁。去掉无关视觉分支，先回主存再以 FP32 装入同一后缀。TP32、TV32 在四页复核，TPFloat、TVFloat 在另一批复核 |
