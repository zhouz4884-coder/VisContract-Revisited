# R11 附录七篇原文核验

**结论**　七项均找到原始记录。六篇有可读正文，一篇 HeadQ 已由作者撤回，仅核对其历史版本。最直接的两个先例分别是视觉低位缓存的分数校准和混合精度 softmax 权重偏移的校正。仅凭“给视觉分数加校正”或“K、V 应分开分配位数”不足以主张新发现。[CalibQuant §4.2](https://arxiv.org/pdf/2502.14882v2#page=4)　[Quantized Keys Steal Attention §4](https://arxiv.org/html/2605.26266v1#S4)　[RateQuant §3](https://arxiv.org/pdf/2605.06675v2#page=3)

**R11 要单独举证的部分**　在问题未知、同一图像归档供两个问题复用的条件下，给定等字节读法，能否预先区分哪些 K 的损失可由固定校准缓解、哪些位置仍值得分配更多 K 位？须分别看同一文件切换读法的收益、固定读法后交换 K/V 位宽的差异，以及固定 K/V 直方图后仅换位置的差异。三者对应不同的干预。以下只核验文献和推理边界，未调用、解读或预判本轮实验结果。页数按 PDF 文件从 1 起算。

## 1　K 优先的命题有前提

Mohsen Hariri 等，[Quantize What Counts: More for Keys, Less for Values](https://arxiv.org/abs/2502.15075v3)，v3，2025-10-15。

- **原文支持**　定理 2 声称在均匀标量量化、$\mathbb{E}\|K\|_F^2>\mathbb{E}\|V\|_F^2$ 时，$b_K>b_V$ 的分配比交换位宽有严格更高的期望推理准确率。作者确实考察了低位和旋转两类设置。下游评估含按 token 的 Quanto 2/4 位和按通道的 HQQ 1/2/4/6/8 位，使用 64 token 残留缓冲与 128 元素分组。旋转案例另比较 K4V2 等配置。[§3.2 定理 2，第 4 页](https://arxiv.org/pdf/2502.15075v3#page=4)　[§4.1，第 5 页](https://arxiv.org/pdf/2502.15075v3#page=5)　[§4.4，第 7 页](https://arxiv.org/pdf/2502.15075v3#page=7)
- **结论边界**　附录 B.1 的补码标度 $M/(2^{b-1}-1)$ 在 $b=1$ 分母为零。实测菜单有 1 位，不能据此认定该推导已覆盖所有 1 位码。能量条件、量化器、缓存范围和评价目标都要核对。单次任务分数出现反向，也不足以直接反驳该期望命题。[附录 B.1–B.4，第 14–16 页](https://arxiv.org/pdf/2502.15075v3#page=14)

## 2　已有视觉 1 位校准，校正的自由度不同

Insu Han 等，[CalibQuant: 1-Bit KV Cache Quantization for Multimodal LLMs](https://arxiv.org/abs/2502.14882v2)，v2，2025-03-24。

- **原文支持**　视觉 K、V 均逐通道、跨 token 取极值。反量化的后缩放涉及计算次序。另有 softmax 前校准，将分数区间 $[\gamma,\delta]$ 仿射映射至 $[\gamma-\tau_1,\delta-\tau_2]$。两个参数从 $\{0,1,2,3\}$ 网格选择，同一组参数跨提示、层和头复用。[§4.1 式 5，第 3 页](https://arxiv.org/pdf/2502.14882v2#page=3)　[§4.2 式 7–8，第 4 页](https://arxiv.org/pdf/2502.14882v2#page=4)
- **实证与边界**　InternVL2.5-8B、COCO Caption、1 位对照中，表 4 的 CIDEr 从未校准的 1.194 升至 1.231。原文也覆盖 DocVQA，不能用“从未测过文档”区分贡献。$\tau_1\ne\tau_2$ 时变换斜率一般不为 1，能改动图内相对分数。R11 的 C 按读层和 KV 头给可见视觉位置加同一常数，参数粒度、拟合目标与变换能力均有区别。原文增益不能作为该常数读法的性能预期。[§5.5，第 8 页](https://arxiv.org/pdf/2502.14882v2#page=8)　[表 4、§6，第 9 页](https://arxiv.org/pdf/2502.14882v2#page=9)

## 3　KIVI 支持按不同方向分组

Zirui Liu 等，[KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750v2)，v2，2024-07-25。

- **原文支持**　K 存在持续的异常通道，按通道沿序列分组。V 按 token 沿通道分组，比较依据包括注意力加权读出误差。默认组长 $G=32$，残留长度参数 $R=128$。K 的高精度尾部积累到阈值后量化，V 保留近期的高精度窗口。原文还实现了量化计算融合。[§3.1–3.2，表 1、图 2](https://arxiv.org/pdf/2402.02750v2#page=3)　[§3.3，图 3](https://arxiv.org/pdf/2402.02750v2#page=5)　[§4.1，第 6 页](https://arxiv.org/pdf/2402.02750v2#page=6)　[附录 A 算法 1](https://arxiv.org/pdf/2402.02750v2#page=12)
- **结论边界**　R11 的 Affine-RTN64 借用分组方向，组长 64，全图归档无上述近期高精度缓冲。应按实际文件核算比例尺、偏移和填充。KIVI 不能为这一变体的吞吐量背书，分组方向也不决定谁多拿一位。

## 4　最小重建误差与内积无偏是两个目标

Amir Zandieh 等，[TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874v1)，v1，2025-04-28。

- **原文支持**　单位球向量经随机正交旋转后使用按均方误差设计的标量码。高维 1 位示例中，重建向量与给定查询的内积期望约衰减至原值的 $2/\pi$。内积版以 $b-1$ 位近似原向量，余下一位编码残差方向的随机投影符号，并用到残差范数。无偏性针对该随机估计器的期望。[§3.1 式 4，第 9 页](https://arxiv.org/pdf/2504.19874v1#page=9)　[§3.2 算法 2、推导，第 12–13 页](https://arxiv.org/pdf/2504.19874v1#page=12)
- **结论边界**　文中 LongBench-E 使用 Llama-3.1-8B-Instruct、Ministral-7B-Instruct，分离异常通道形成 2.5/3.5 位配置。R11 的 IP 保留固定旋转码、改写行增益，不存该残差码。沿原行方向匹配投影不能推出任意查询内积无偏，更不能推出经 softmax 后的权重无偏。[§4.3，第 18 页](https://arxiv.org/pdf/2504.19874v1#page=18)

## 5　分区权重偏移已有直接先例

Tuna Tuncer、Felix Becker、Thomas Pfeil，[Quantized Keys Steal Attention: Bias Correction for KV-Cache Compression in Video Diffusion](https://arxiv.org/abs/2605.26266v1)，v1，2026-05-25。以下据 arXiv 全文 HTML 核对。

- **原文支持**　量化历史块与全精度当前块共享 softmax。给定查询和步长，假定各通道误差独立、均匀分布于半步长的正负范围内。由零均值分数噪声与指数凸性，历史块未归一化指数和在期望上偏高或持平。逐位置减去 $b_i=\log\mathbb E\exp(\delta_i)$ 可校正该期望，实用二阶近似为 $\operatorname{Var}(\delta_i)/2$，取决于当前查询和该位置步长。[§4.1 式 5–7](https://arxiv.org/html/2605.26266v1#S4.SS1)　[§4.2 式 10–13](https://arxiv.org/html/2605.26266v1#S4.SS2)
- **实证与边界**　主实验为 MAGI-1、SkyReels-V2、HY-WorldPlay，默认按 token 分组做非对称 INT2，组长 32，FP8 E4M3 标度和 BF16 零点。图 4 展示权重偏移，附录图 A1 讨论过校正。另有三个纯解码语言模型在 LongBench-Pro 英语提示上的分块预填充诊断，评价为教师强制下的负对数似然。该文已超出视频领域，但未给出固定视觉校准在同图两问自由生成上的收益。逐位置项也能改变块内相对分数。[§5.1–5.3、图 4](https://arxiv.org/html/2605.26266v1#S5.SS1)　[§5.4](https://arxiv.org/html/2605.26266v1#S5.SS4)　[附录 A](https://arxiv.org/html/2605.26266v1#A1)
- **不能推出**　对未归一化指数和的期望不等式，无法直接决定每个查询的偏移符号，或归一化后概率的期望符号。确定性的 1 位旋转码和逐行拟合增益，也未必符合该噪声假设。

## 6　HeadQ 已撤回，仅保留版本追溯

Jorge L. Ruiz Williams，[HeadQ: Model-Visible Distortion and Score-Space Correction for KV-Cache Quantization](https://arxiv.org/abs/2605.03562)，v3 于 2026-05-19 由作者撤回。arXiv 评论只提及发布后发现伦理方面的疑虑。未核实具体原因，不推断责任，不以历史版数字或结论作有效实证。

- **历史描述**　v2 针对固定查询，考察扣除全体可见位置共同平移量后剩余的分数误差。其实现用校准时旋转位置编码后的查询构造每头 PCA 基，为每个 K 加存低秩残差码，读时随查询逐位置补分数。主要 K 端比较保留稠密 V，另有完整 KV 实验。仅用于识别已有构想。[历史版 v2 §3.1–3.2，第 5–6 页](https://arxiv.org/pdf/2605.03562v2#page=5)　[历史版 v2 §4 式 15–22，第 7–8 页](https://arxiv.org/pdf/2605.03562v2#page=7)
- **可独立核对**　对全部可见位置同时加常数，softmax 的分子、分母同比例缩放。对其中视觉子集加常数，只要还存在可见非视觉位置，总视觉权重就可能变化。这个代数事实可直接推导，无须依靠撤回稿。

## 7　RateQuant 的最优性有明确目标和预算单位

Fei Zuo 等，[RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory](https://arxiv.org/abs/2605.06675v2)，v2，2026-06-26。

- **原文支持**　正权重、可加逐头失真 $D(b)=\alpha\beta^{-b}$、总位数受限时，连续且上下界不活跃的解满足反向注水。敏感度借助梯度和对角 Fisher 近似。整数版以每次增加一位为相同成本，依赖边际收益递减。逐量化器测量 2 至 6 位的均方误差后拟合失真曲线。[§3.1 假设 1、式 1–2，第 3 页](https://arxiv.org/pdf/2605.06675v2#page=3)　[§3.2–3.4 命题 5–6，第 4–5 页](https://arxiv.org/pdf/2605.06675v2#page=4)
- **实证与边界**　原文在五个 Qwen3、Llama3 模型上测试三种量化器，均为每头维度为 128 的分组查询注意力（GQA）模型。以 WikiText-2 的 16 条长度 512 序列校准，主指标为困惑度。1 位外推、不同物理行宽、跨层共享源、多头共同使用同一文件和校准读法变化都需要另行核验。即使预算优化器精确求解给定的可加代理，也不能推出真实任务分数全局最优。[§4.1、第 6 页及后续结果](https://arxiv.org/pdf/2605.06675v2#page=6)

## 统一核验口径

以下是从 softmax 定义直接得到的恒等式。固定同一次读取的查询、掩码和非视觉分数，对可见视觉分数 $z$ 记误差为 $e$，令 $p=\mathrm{softmax}(z)$、$\hat p=\mathrm{softmax}(z+e)$。则

$$
\Delta=\mathrm{LSE}(z+e)-\mathrm{LSE}(z)
=\log\sum_i p_i\exp(e_i)
=\sum_i p_i e_i+D_{\mathrm{KL}}(p\Vert\hat p).
$$

其中 LSE 为对指数和取对数。第一项可正可负。若视觉与非视觉位置均可见，原视觉总概率为 $\alpha$，在量化视觉分数上再统一加 $c$ 后，视觉总概率变为 $\sigma(\mathrm{logit}(\alpha)+\Delta+c)$，条件视觉分布仍为 $\hat p$。由此有三条判读限制。

1. 对单次固定查询，取 $c=-\Delta$ 可恢复该次视觉总概率。冻结常数跨问题复用时未必能恢复每一次。逐页等权校准的平均目标不同于逐查询精确补偿。
2. 该常数在同一次读取中不改变图内相对权重，因而不能单独修复图内错配或 V 误差。后续层的查询可能随前层改变，固定查询恒等式无法代替生成验证。
3. 某种校准后仍有任务损失，只说明这一校正族有剩余误差。局部读出下界、构造性碰撞或已有文献都不足以证明自然数据上的信息不可恢复。七篇范围也不足以证明全球首创。

**未核实范围**　未审计各文的实验代码、权重、数据和复现性，未核对同行评议接收状态。HeadQ 撤回原因细节及历史实测有效性未核实。本文所引数字仅来自相应版本原文。
