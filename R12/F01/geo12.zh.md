# R12 固定教师查询的采集与复核

局部分析使用两个问题在完整 BF16 历史下的首个预测位置，每个全局读层重新使用对应的物理源。这里固定了当前查询、文本键值、逻辑位置和可见性。全网络的分支生成与固定历史末端 KL 由主流程承担，不能从这里的几何量反推。

## 采集入口

```python
from geo12 import collect
result = collect(
    p, [cap_first, cap_fixed_second], plan, layout,
    packets, (target_k_gain, target_v_gain),
    codec=codec, j=j, dest=geo_file, archive_sha=archive_sha,
    histories=[h0, h1], C=calibration_C, chunk=256,
)
```

- 在模型推理进程中调用。传入原有页对象 p，含 model、full、s、N、start，其中 full 为 BF16 全部物理块。两份 cap 取原 watch 在无补齐完整输入上的捕获；每份按读层编号保存 (q,k,v)，q 已完成位置编码和查询缩放，k/v 只含后缀。取最后一个有效查询时完整前缀与全部后缀可见。若输入并非该路径，请先核对，禁止二次缩放或带填充调用。无有效后缀或视觉行不属于本接口的有效输入，直接拒绝，在上游单列空集并走原生路径。
- plan 含 owner、glob、groups、readers。布局名称按 12、21、A22_K0、A22_V0 等原样传入。统一布局限定 GLOBAL，A22 只分析发生交换的目标组。物理组和实际读层映射单独保存。Q 的四个连续读层组成等费组，彼此并不共享物理 KV。
- packets 的 00 对应本文件的默认块，11 对应同文件冻结双侧 FIT 块。10、01 由一次关闭一个侧向还原得到；若传入这两份块，逐一检查它们与交叉组合相同。ROT 统一布局的 G 传入只换 K 的 CONST12，ROT A22 降 K 的 G 对应 CONST1，其他条件不传 G。每项可以是完整的 (start, blocks)、blocks 列表或目标物理源序号到 (K,V) 的映射。前缀必须与 BF16 完全相同。每个全局来源的 K/V 增益由其目标位宽从 GLOBAL 表读取。RTN 传原校准全表中的 C 或含 C 的完整折，按实际读层与 KV 头取 BF16 平移，只作用于 K1。
- 对 ROT，诊断中心复用原编码约定，在实际 BF16 视觉行上做 FP32 位置均值再保存为 BF16。对 RTN，以默认解码行的 FP32 位置均值为中心。两类都只分析视觉区间 [s,start)。d 的构造用实际解码的默认行减上述中心，连续缩放与实际增益解码分列。输出投影按读层原 o_proj 权重，以输出通道分块，单次只保留一个读层的视觉矩阵。局部误差为每头欧氏平方范数，未除以通道数。
- geo_file 使用 `jobs/<job>/geo/<cell>/j<两位页号>/<layout>.npz`。只写新文件。回执中的 `sha` 是 NPZ 摘要，`archive_sha` 是传入的实际默认归档摘要，`histories` 参数只能传两个教师历史摘要。归档身份与教师数据的授权由上游检查，几何程序无数据加载入口。
- `result['iso']['L']` 与 `result['iso']['G']` 是 ROT A22 降 K 时，目标 V 均为完整 BF16 的默认与 CONST1 绝对局部误差。按两问、所有实际目标读层和头等权。与 `page['ISO_L']['E']`、`page['ISO_G']['E']` 相同，专供 §8.1。这里的 `page` 在统一布局是读层等权诊断，模型层面的统一汇总另按组等权，见下文。

## 原子和诊断字段

NPZ 的 meta 是 JSON 字符串。data 维度依次为两问、真实读层、读法、查询头、字段。row_stats 依次为目标物理源、K/V 侧、KV 头、汇总方式和字段。随文件保存各轴顺序。只读数值证据，不含原始查询、答案、图像或 token。

- `00,10,01,11` 是默认与 FIT 四格；`BF` 用完整 K/V；`BFK_L,BFK_P` 固定完整 K 后切换默认或校准 V。ISO 前缀一律用完整 V。G 为上述固定常数，P 为 FIT，L 为默认，F 为完整，C 为原 RTN 分区偏置。
- C1 的 LL、GG 对应 01、11，GL、LG 对应 C1_GL、C1_LG。两者均使用 FIT 的 V。C2 的 LL、GG 对应 00、G，其余四格为 C2_GL、C2_LG、C2_BL、C2_BG。这里的 B 是同一 BF 查询下完整 K 的分区总量，仅作教师几何检查。部署分支的实际查询会随上游变化。
- `bias,mae` 为概率，不乘 100；汇总另有百分点列。`bern,KL_in,entropy` 用自然对数。`delta_vis` 为包含平移及跨供体总量的视觉 LSE 差，`delta_vis_raw` 为内容侧的原始 LSE 差。top1 采用固定首个最大值，top1_overlap 另列两方所有并列最大值是否有交集。tie 与 tie_bf 分开报告。
- `E` 是当前读法与完整读出的局部误差。`E_proj_head` 是仅该头的误差经其对应输出投影列块后的平方范数。`E_proj_joint` 是所有头在同一次读层中先求和再取平方范数，重复到各头方便按相同权重取均值，不能按头相加。
- `V_num,K_num,d2` 是给定该行注意力规则后，**以默认 V 为起点**计算的两分子和分母。与本行 V 开关无关。同一注意力下的 V 两行只计一次。`V_diag,V_cross` 含实际有限精度的对角余项与非对角项。`V_E0,V_E_fit,V_E_ideal,V_round2,V_round_signed` 分别为实际默认和 FIT 的平方误差、连续仿射预测的平方误差、实际与连续输出距离平方、实际误差减连续预测误差。局部 b_star 是汇总后的无约束最小点，b_bounded 取区间投影，b_grid 为最近网格点。其风险使用连续模型，保留近零方向的原始基线能量。全部供诊断，不替代冻结的 FIT 或真实重建误差。
- `A,B,beta,E_parallel,E_orthogonal` 是共同非视觉读出坐标下的方向量。A、d2 的近零点各自计数、保留能量，算比率时剔除；有效分母之和为零则空白。有符号 beta 的头级分位数只用有效点，页级 beta 按 A 加权。
- `fp32_ratio` 核验同一 FP32 分数下，分区读出与联合 softmax 各分量的差是否在原容差内。两路径用分区中心化，概率乘 V 按 32 项归约。FP64 代数在相同输入下独立比较。再将同一已缩放查询与 K 转为 FP64 直接点乘，记录 FP32 相对该参考的差，口径与代数容差分开。核验最大的读点可按 turn、reader、rule、head 及对应分量字段复查。局部精度通过不能替代原生 BF16 的逐词核验。

## 汇总入口

```python
from geo12_summary import summarize
receipt = summarize(jobs, 'results/geometry')
```

jobs 是八个 cell 到 `jobs/<job>` 的映射。某条件的每个页来自不同作业时，该值可为 48 条路径组成的列表，或页号到作业目录的映射。完整模式按原 48 页次序逐个打开指定几何文件，同一模型各条件必须使用相同历史、图像长度、前缀和逻辑位置。按组等权的统一 12/21 见 `geo12_uniform.csv`，按实际读层并入各组的结果见 `geo12_groups.csv`。计数采用真实读点数，统计单位仍是父文档。每个拆分和组的偏差、方向与局部误差分位见 `geo12_distribution.csv.gz`，原始逐页、逐问读数及来源见 `geo12_pages.csv.gz`、`geo12_turns.csv.gz` 和 `geo12_manifest.csv`。源内实际收缩及离散程度见 `geo12_shrink.csv.gz`，最坏读点见 `geo12_worst.csv.gz`。

`geo12_ISO.csv` 和回执的 iso_delta 提供 D 触发所需的几何一半，按单读者、共享读者、Q 分类，模型内先等组再等模型。计算正式触发还需主流程同一分层的 ISO 末端 R_F。任一类在两半均同时满足两量为正才触发。几何程序不读末端结果、不自行触发。

## 复核命令

```bash
python -B tests/geo12_test.py
python -B tests/geo12_math_test.py
python -B tests/geo12_summary_test.py
```

三项均为本地合成验证。第一项原先用单向量乘联合 K 检查分区公式，在大幅值输入上观察到不同矩阵形状引入的 FP32 点积舍入。核验现固定相同的两块 QK 分数，再独立按原先后顺序拼接并联合归一化，按 FP64 容差核对。第二项含退化、交叉项、单峰、均匀、输出投影和 3023 个视觉位置的数值压力测试。第三项生成 576 个隔离的临时合成文件，验证按页、按组以及 ISO 的汇总。任何一项均不能当成正式模型结果。

