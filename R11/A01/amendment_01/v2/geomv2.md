# 追加分析 §5 的计算与核验

输出只解释固定教师查询下的读出。主流程在原判决完成后，另按单元、布局、读法、拆分和父文档关联最终自由生成分数。原生端点一致性不进入本表的效应量。

## 入口

在 A01 目录运行。输出目录必须位于 `amendment_01/v2/`，名称以 `geomv2_` 开头，已存在会拒绝写入。CPU 只需 NumPy 与标准库。未启用任何模型调用。

```bash
python3 -B amendment_01/v2/geomv2_test.py
python3 -B amendment_01/v2/geomv2.py cal --out geomv2_cal
```

原判决生成后由主流程提供原 `verdict.json` 的 SHA-256。下面的 `VERDICT_SHA` 由主流程设置，脚本只检查摘要格式并记入回执，不读取判决内容。加入 `--reuse-cal` 会核对上一次 CAL 的输入和代码摘要、全部输出文件的摘要与行数，再直接合入表格。省略该参数会从现成原子重建 CAL 部分。

```bash
python3 -B amendment_01/v2/geomv2.py full --out geomv2_full --reuse-cal geomv2_cal --verdict-sha "$VERDICT_SHA"
```

脚本按冻结条件和编号逐项打开文件。CAL 模式只用 `In{模型}/i00…11.json`、`Geo{单元}/i00…11.json`、配套的 `c00…11.npz`、配置与原锁。完整模式再用 `BankB2/BankE/BankM/BankN/BankQ` 各自 geometry 目录下的两问文件和 `Sum{单元}/summary.json` 的输入摘要。各 Bank 的父文档记录只取归档 SHA、长度、历史摘要、几何链接。未读取生成记录、评分文件或标签。

## 读表

- `geometry_only.csv` 每个 `cell,layout,rule,subset` 一行。统一 K1/V2 对应 `12`，统一 K2/V1 对应 `21`。先看 `rule=0,C,AVG1,-C`，ROT 另有 IP、CONST12。原表保留的 ZERO 与 ORACLE 分别是数值对照及需要完整 K 的诊断。A150 与 A22 按原布局名逐组保留，不能与统一布局混平均。
- `CAL_FIT` 把全 12 页表施用于同批教师读点。`CAL_LOO` 每页用另 11 页的表。两者保持原始教师 1–4 个有效预测位置。`DEV` 为旧 48 页，`DEV2` 和 `DEV1` 各占 24 页。每页两问只取相同 BF 历史的首个预测位置。页、实际读层、查询头和页内位置分层等权，每个物理源的各读者分别计入。
- `bias_pp` 和 `mae_pp` 是视觉概率误差的有符号均值与平均绝对值，单位为百分点。`delta_vis` 是包括实际平移的视觉 log-sum-exp 差，`delta_vis_raw` 不含平移。`partition_kl_nat` 为教师到该读法的分区 Bernoulli KL。`_page05/50/95` 来自整页等权均值的分位数。
- `teacher_saturated` 和 `read_saturated` 用 0.01 和 0.99 的含端点阈值。`projection_boundary` 记录逐点最优系数触及 0 或 1。`C_boundary_on_K1` 表示实际暴露的 K1 读点所对应的 C 拟合达 ±8 的比例。无 K1 时留空。该列描述对应表，只有 C 与反号用这组参数。
- `E_read` 为当前读法的实际局部平方误差，使用 FP32 表和 BF16 施用值。`E0` 是同布局的原始读法。`E_star` 对应当前读法的图内内容，`E_star_C` 对应原始和 C 共享的内容。IP 与 CONST 会改变内容，必须用各自的下界。`E_C_minus_E0` 和 `E_C_minus_E_star` 固定比较该布局的 C，在各读法行重复以便核表。跨读法用 `E_read_minus_E0` 和 `E_read_minus_E_star`。Jrot 原表缺失的 C 留空。`C_minus_AVG1_*` 为同页配对，负值表示对应误差较低。
- `bias_components.csv` 只列 0、AVG1、C。以原始概率为单位，四项为总体偏差平方、层间、同层内不同 KV 头间、同一读层及 KV 头内部。用 `choice_check.bias_parts` 逐点分解并核验闭合。GQA 以连续查询头编号整除分组大小获得 KV 头。各分量换成平方百分点要乘 10000。分母为零时占比留空。MAE 和局部平方误差均不按此比例归因。
- `geomv2_nested_summary.csv` 给出单个常数、每读层常数、每读层 × KV 头常数的相同分区 KL 目标。全部复用原 `fit_shift` 的 ±8 边界及 FP64 二分。约束只检查未舍入的拟合集 KL 不升，留出损失可任意变化。细粒度的全部 13 张表同时复核原 FP32 和实际 BF16 施用值。留一增益为上一档减当前档，单看训练降幅不足以支持细分。`geomv2_nested.csv` 保留逐折结果，`drop=-1` 表示全 12 页。`geomv2_shift.csv` 保留逐参数结果。此处的单常数以 Bernoulli KL 为目标，与主实验 AVG1 的平均对数偏移不同。

## 原子级可复算证据

`geomv2_inputs.csv` 的 `meta,npz` 为原几何及其数组的摘要。教师支持校验跨两编码器逐页相同，包含预处理参数、教师查询历史摘要、层和头及 BF 统计。`geomv2_atoms.csv` 按布局映射至原子编号及物理来源。`geomv2_pages.csv.gz` 是逐页教师读出，DEV 的两批以 batch 列区分。`geomv2_archives.csv.gz` 列出原 Bank 记录中的实际 SHA 和字节数，不重启归档生成。几何汇总内的 `archive_sha` 是按原父文档顺序排列的 `[j,sha,bytes]` 列表的规范 JSON 摘要，不是单页文件摘要。跨读法逐页相同才计为同文件。跨编码器按各自的原文件核对。

已有原子包含教师总量 α、文本条件均值与原始图内均值的距离、压缩内容与文本条件均值的距离、两种图内均值的距离。令三者平方为 A、B、C，施用后视觉总量为 a。由两向量内积恒等式，局部平方误差等于 α²A + a²B − αa(A+B−C)。这使全样本拟合表能在原教师查询上复算。先逐点检查留一及 DEV 存量读出、逐点最优下界、原始与 C 的内容一致性和原风险均值，再输出结果。`geomv2_receipt.json` 保存最大误差、输入和输出摘要与 Qwen 两个提示数值的出处核对。几何上的改善只能与自由生成结果并列看，不能给出自由生成因果份额。

## 开发校验记录

本地 B_rot 首次检查发现 NumPy 混合高级索引把原子轴移到首位，调整为先取字段再选原子。第二次检查发现历史 Jrot 未部署 C，改为明确空白及原因。第三次完成数值核对后，回执含 NumPy 整型导致 JSON 写入失败，改为显式转原生数。第四次完整通过，12 页所有原子 E 重建的最大绝对差约 4.87×10⁻¹³。合成用例另检验不等长页、KV 头映射、同读层内残差、零方差、错误折拒绝及实际 BF16 舍入。合成数值不进入任何研究表。

