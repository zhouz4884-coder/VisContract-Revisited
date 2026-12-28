# Gemma 3n 的 KV 来源、原生读图干预和事前预测

**最重要的判断。** 两个模型都可以在原有前向中只改变某层文字查询能读到的图像位置。必须保留缓存共享，干预落在读取层的注意力掩码上。第 24 层读取第 19 层产生的 KV。直接替换第 19 层缓存会一起影响多层，单独改变第 19 层的读口则不会改写已经产生的第 19 层 KV。这个差异可以在同一模型内验证。[Google 的共享设计说明](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)与 [Transformers 4.57.6 注意力实现](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/modeling_gemma3n.py#L1298-L1379)均支持该区分。

仅检查公开原始资料和 4.57.6 源码，用缩小的随机文本模型做 CPU 路径验证。未读项目实验答案，未接触服务器或真实权重。Google 官方仓库的 [E2B-it](https://huggingface.co/google/gemma-3n-E2B-it) 与 [E4B-it](https://huggingface.co/google/gemma-3n-E4B-it) 公开元数据均标为 `Gemma3nForConditionalGeneration`。匿名读取两份 `config.json` 均返回 401。因此下表由 Google 官方模型定义和该版本实现交叉推出，真实检查点加载后须打印下列配置和逐层映射再确认。

## 1　谁产生 KV，谁读取 KV

层号从零计。Google 参考实现规定两款模型都保留前 20 层独立 KV，4 个局部层接 1 个全局层，局部窗口 512。其注意力为 8 个 Q 头、2 个 KV 头、每头 256 维，文本宽 2,048。官方两处定义见 [模型配置第 26–37、61–130 行](https://github.com/google-deepmind/gemma/blob/5249d3f75a803586b8a8a676065ac8d4c5ccd53b/gemma/gm/nn/gemma3n/_gemma3n.py#L26-L130) 和 [共享映射第 54–83 行](https://github.com/google-deepmind/gemma/blob/5249d3f75a803586b8a8a676065ac8d4c5ccd53b/gemma/gm/nn/gemma3n/_config.py#L54-L83)。

| 项目 | E2B-it | E4B-it |
|---|---|---|
| 层数 / 共享尾层数 | 30 / 10 | 35 / 15 |
| 全局读取层 | 4、9、14、19、24、29 | 4、9、14、19、24、29、34 |
| 来源 0–17 | 各层读自己 | 各层读自己 |
| 来源 18，局部，含自身 | 18、20–23、25–28，共 9 层 | 左列加 30–33，共 13 层 |
| 来源 19，全局，含自身 | 19、24、29，共 3 层 | 左列加 34，共 4 层 |

4.57.6 按 `L - num_kv_shared_layers` 找共享起点。起点以后按类型寻找起点前最后一个同类层。默认文本配置接近 E4B，构造 E2B 时只改总层数会误把第 15 层当作共享起点。[配置定义](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/configuration_gemma3n.py#L199-L283) · [DynamicCache 的层裁剪](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py#L956-L986)

加载后核查 `net.config.text_config` 的 `num_hidden_layers`、`num_kv_shared_layers`、`layer_types`、`sliding_window`、`num_key_value_heads`、`head_dim`、`final_logit_softcapping`。逐层读取 `net.model.language_model.layers[i].self_attn` 的 `is_kv_shared_layer`、`kv_shared_layer_index` 和 `store_full_length_kv`。标准短序列下还要核对实际返回的缓存为 20 层，`shared_layers` 的键为 18、19。跨设备可能出现副本，不能只看指针。

## 2　如何只改本层的图像读取

1. **保留原始多模态调用。** 按检查点自己的处理器和对话模板，由 `net.eval()` 在 `torch.inference_mode()` 下执行完整 `net(**inputs, use_cache=True, ...)` 或贪心 `generate`。每个分支重新建立缓存。4.57.6 在没有缓存对象时会走当前层自己的 K/V 投影，包括共享尾层。设 `use_cache=False` 且不传缓存会改变计算图。不要把这个分支当作正常无缓存教师。[建缓存](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/modeling_gemma3n.py#L1593-L1639) · [共享条件](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/modeling_gemma3n.py#L1332-L1364)
2. **按实际词元找图像区间。** 单图无填充时用 `input_ids == config.image_token_id` 定位连续区间 `[s,e)`，核对数量与 `vision_soft_tokens_per_image`、处理器实际展开数一致，预期 256。BOI 和 EOI 都不在删去的键列内。查询条件 `q>=e` 包含紧接图像的 EOI、模板、问题及后续回答，准确名称是“图像后的后缀读图”。EOI 虽通常标为类型 0，却走视觉词嵌入。若目标限于文字，先核实 EOI 位置，再增加保留 EOI 原读口的 `q>e` 对照。只改生成阶段会漏掉首个答案词元的计算。[处理器](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/processing_gemma3n.py#L84-L90) · [视觉词元与 PLE](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/modeling_gemma3n.py#L2059-L2095)
3. **只在文本 self_attn 的前置钩子替换该次掩码。** 用 `register_forward_pre_hook(..., with_kwargs=True)`，从 `kwargs["cache_position"]` 取绝对查询位置。在有效因果掩码上，仅将命中层、后缀查询、被丢弃的视觉列三者交集置为不可见。布尔掩码中 True 代表可见，浮点加性掩码屏蔽值用负无穷。新建或复制当前掩码，禁止就地改写共用掩码、K、V，以及缓存对象。保持其他分支和后续完整前向。退出时移除钩子。若需要 `log(N/m)` 补偿，另列为有补偿条件，仅加到目标查询仍可见的保留列。
4. **原掩码可能为 None。** 单图、无填充、从零起、动态缓存、总长严格小于 512 时，可用 `key_position <= query_position` 显式恢复因果关系。若只建立一张删图掩码，SDPA 看到显式掩码后可能关闭自动因果，导致未来词泄漏。3n 的文本实现没有按图块开放双向的额外处理。长上下文的局部缓存会改变键偏移和长度，不可再用原始绝对列号直接切片。先限定短上下文，并核实原生每个后缀查询的图像列确实全可见。[文本掩码](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/modeling_gemma3n.py#L1624-L1639) · [滑窗缓存](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py#L167-L224)
5. **同时保留无遮挡的显式掩码对照。** 显式掩码可能让 SDPA 从直接 GQA 改用重复 KV。对所有候选、全量对照使用相同批形、同掩码类型和同后端，另测未挂钩的真实原生运行。比较原生与显式全量的首词、完整序列和差值，重复一条同条件分支，必要时交换批次槽位。核对图像位置输出不变、首个变化发生在目标层。只要改了较早层，后续文字隐藏状态和文字 KV 允许变化。[SDPA 的 GQA 与因果开关](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/integrations/sdpa_attention.py#L29-L96)
6. **不要另写简化前向。** 本版本注意力传入 `scaling=1.0`，局部与全局用不同 RoPE。原生模型还包括 AltUp、LAuReL 和逐层输入，直接替换为 `inputs_embeds` 会丢失由 ID 查表得到的逐层输入。计算 KL 用顶层返回的 `outputs.logits.float()`。最终 tanh 软截断由实际配置决定，Google 参考配置为 None，HF 类默认值为 30。即使贪心结果相同，手调 lm_head 后的 KL 也可能错。[解码层](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/modeling_gemma3n.py#L1424-L1470) · [逐层输入合成](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/modeling_gemma3n.py#L1721-L1753) · [输出层](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma3n/modeling_gemma3n.py#L2300-L2308)

## 3　先固定可证伪的判断

主检验在两款模型上用同一组内部位置，预先排除 E2B 最后一层 29，保证两侧均有邻居。测试 4 局部接 1 全局的结构在局部层本来就能看到整张图的情况下，是否仍预测读图损害。所有干预先用 BF16 原值，只改可见集合。统一选每 16 行中的固定居中一行，或沿用已冻结的同一图像排名；两者如都测则分列，不能看结果再选。下面的方向都是测试前预测。

| 读取组 | 目标层 | 对应 KV 来源 |
|---|---|---|
| G | 4、9、14、19、24 | 4、9、14、19、19 |
| 左邻 | 3、8、13、18、23 | 3、8、13、18、18 |
| 右邻 | 5、10、15、20、25 | 5、10、15、18、18 |

- **五层预测。** 每图独立推理，分别计算全量背景中只压薄五层时的“邻组均分减 G”，以及全薄背景中只恢复五层时的“G 减邻组均分”。两款模型均预测两项为正。先报每个模型的逐父源配对任务分和区间，首词或最多四个相同教师位置 KL 另报。若只在一种方向、一个型号或 KL 上成立，按对应范围缩窄主张。若两种方向在短上下文都不成立，放弃“周期足以跨变体预判关键层”。
- **单层预测。** 分别单独压薄 4、9、14、19、24 及其 ±1 层。预测平均额外 KL 为正，并预测共享阶段第 24 层的 KL 高于第 23、25 层均值。后一个对比中，局部两侧均从 18 读取，中间从 19 读取。若只有 19 很强、24 不强，不应把共享源的重要性推广到所有读取层。可额外比较共享同一来源的 19 与 24，若同源仍显著不同，读取深度和后续路径需要单独建模。单个比较不能把训练、位置频率和读口类型拆开。
- **覆盖压力测试。** 共用 16 行时三组都只涉及 4 个不同来源。若按读取者需求的并集估计视觉存储，在五层恢复方向均需 4 个来源满行和 16 个来源薄行，在五层压薄方向均为 17 满和 3 薄。每个 BF16 原始视觉行需 2×2×256×2 = 2,048 B，故两方向的理想视觉载荷分别为 2,621,440 和 9,011,200 B。该数不含文本、索引与文件头。若每个读取层独立轮换位置，应逐来源重新算并集，不能继续按 20 份相同薄行计价。原生掩码实验本身保留完整 KV，不能据此声称实际省存储或执行时间。

## 4　本地 CPU 路径验证

运行 [check_gemma3n.py](check_gemma3n.py)，采用 Transformers 4.57.6、PyTorch 2.11.0+cpu、FP32，原版 `Gemma3nTextModel` 的宽度和投影维度缩小，深度、共享分界、8/2 头、512 窗口保留。273 个合成词元中把第 6–261 位当作图像位置，另做 1 步缓存续算。没有载入视觉编码器，不能验证真实任务和 GPU 数值。

两种深度都通过。缓存开启时每次只有前 20 层实际调用 K 投影，18、19 在共享字典中与对应缓存同址。原生掩码在这两步都为 None。显式全因果对照与原生的最终隐藏状态最大绝对差在两步均为 0。关闭缓存且不传缓存对象时所有层都调用 K 投影，预填最大差分别为 4.4525、4.5934。单独干预 19、24 及上表三个五层集合均保持前 262 个位置的输出和缓存不变，两步首个发生变化的读取层都等于指定最早层。单独干预 19、24 时，预填后的全部 20 份 KV 均保持不变。

该版本 [modeling_gemma3n.py](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/gemma3n/modeling_gemma3n.py) 的本地 SHA-256 与公开标签源文件相符，均为 `f1605470cdc7a5fae3fc8c8bc25392f8362f7d4178443935927121eecaa892f5`。使用 4.57.6 环境执行 `python -B check_gemma3n.py` 可重跑上述无权重检查。
