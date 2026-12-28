# W10-ft 的非末位共享与文本对照

**已在 3090 上用固定权重运行。** [正式 96 段](WMain.json)和[支持集与读者补测](WProbe.json)均按作者 indexed 缓存配合 FA2 的未填充时序自行实现，词元与位置完全可比。原 BF16 权重转换到 FP32 计算，未执行仓库自带的 Python 或直接调用其 FA2 内核。完整前缀逻辑 KV 共 2,883,584 B。只压一份时 2,641,920 B，反向只保一份完整时 466,944 B，主路径两种删除的位置等附属开销各 6,264 B。两种分块预填路径在删除 16 与 21 时的附属开销分别为 6,264 和 7,288 B，故跨路径只报等净 KV。切片的元素数不能当成设备常驻内存。下文的 BF16 公式只用于说明原权重精度下的理论行价。此处的逐层模拟是语言侧解释证据，不能推广为整套原生 Hugging Face 推理性能。

WikiText-2 raw test 分 60 篇文章聚类重抽，96 段，每段 128 词元前缀、16 个相同历史预测位置。主口径只压 16 相比只压 21 每词多 5.2535 nats [4.7867,5.7005]。保 16 相比只保 21 少 5.3714 nats [4.9448,5.7766]。只限制 16 的自身读取仅多 0.0876，十二层都受限多 5.2730。另换为保最近 8 行加首尾，仍比 21 多 4.6294 [4.2479,5.0313]。[按文章复算及敏感性](contrasts.csv) · [复算脚本](analyze.py)

逐词、按块的同一发布语义短输入后缀逻辑一致，完整前缀的九轮近似与逐词路径输出不同，不能合并。默认以九轮预填和发布版单步后缀为一组；同一前缀换严格过去后缀、两种逐步等价预填各自另列。WProbe 的 paper 对应主文件的 native_strict_suffix，未改变预填。正式 FP32 记录仅在首批和第七批首段做紧凑对比，40 个方案次的最大 KL 在 9 位小数下为零。测试段的 dense 干预不能冒充实际压缩后的运行速度。

## 运行

对应实际运行的参数为 --dtype float32 --batch 8 --check-every 6，下方 BF16 命令是可选的独立演示。

从本目录启动。模型目录只需要固定版本的 `config.json`、`model.safetensors`。推理依赖 Python 3.11+、PyTorch、safetensors 和 NumPy。重新生成材料另需 pyarrow 和 tokenizers。脚本不会通过网络取权重。

```powershell
python -B lckv_ref.py --self-test
python -B test_natural.py
python -B lckv_ref.py --model ../weights/w10 --ids wiki96.ids.json --device cuda --dtype bfloat16 --prefix 12 --limit 16
python -B natural.py --model ../weights/w10 --out pilot.json --count 16 --batch 8
python -B natural.py --model ../weights/w10 --out natural96.json --batch 8
```

参考 CLI 也接受单条 JSON 整数列表、二维列表、带 `input_ids` 的对象或禁用 pickle 的整数 NPY。输入必须等长无填充。自然文本 CLI 只接受本批固定散列，输出路径必须全新。试运行和正式运行有重叠，不能合并计数。默认四种模式，若先只测主条件可用 `--methods native`。首批含紧凑校验，后续批次默认仅做同批重复。加 `--check-every 4` 可每四批复核一次。使用 8 段每批时，96 段前向的粗估秒数是试跑第一批耗时加 11 倍第二批耗时，另计加载和离线统计。上述为事前估计。正式运行四种模式的主体处理计时见 WMain 内的 elapsed。

```python
import torch
import lckv_ref as ref

# ids 为原始词元 [batch, length]，不预先删行，不并入 padding。
model = ref.load_model("./W10", device="cuda", dtype=torch.bfloat16)
logits, prefix = model.prefill(ids[:, :128], method="native", last_only=True)
logits1, next_cache = model.step(ids[:, 128], prefix)
thin = ref.restrict(prefix, range(1, 127), {16: [2, 7, 17, 37, 57, 77, 97, 117]})
logits2, thin_next = model.step(ids[:, 128], thin)
assert prefix.length == thin.length == 128
assert next_cache.length == thin_next.length == 129
```

`step` 返回 [B,V] logits 及新缓存。`prefill` 返回 [B,T,V] 及新缓存，用 `last_only=True` 时为 [B,1,V]。缓存的 length 是下一词绝对编号，pages 的每一项保存已旋转 K、V、原始位置和分数偏置。位置参数与保留列表均用原始零起始编号。未列出的来源和指定区域外的位置不动。`compact=False` 只屏蔽被删的原始位置，可作同序列对照。若开启补偿则仅给保留区域中的列加 log(N/m)。同一地区不要重复裁剪。张量载荷 `kv_bytes` 与 `aux_bytes` 分开，后者按实际张量存储去重，不含 Python 对象、临时内存和文件头。

## 来源、时序与默认行为

[W10-ft-250B 发布模型卡](https://huggingface.co/whynlp/tinyllama-lckv-w10-ft-250b/blob/28759c8c468bcd9398be648f00e460839ffb8d02/README.md)记载其由 TinyLlama 2.5T 检查点初始化，在 SlimPajama 继续预训练 250B 词元，用途为英语续写。它有标准语言前缀可用，不能把指令问答能力当作前提。[模型配置](https://huggingface.co/whynlp/tinyllama-lckv-w10-ft-250b/blob/28759c8c468bcd9398be648f00e460839ffb8d02/config.json)和公开 safetensors 头部一致，22 层，32 个 Q 头，4 个 KV 头，头宽 64，最大长度 2,048。11 个物理来源为 0–4、16–21。5–15 读取更高的来源 16，16 自己也读取它。来源 21 独立且最晚。每个来源每个 BF16 位置 1,024 B。

**两个因果约定必须分开。** 作者示例使用 FlashAttention 2。发布版 [modeling_lckv.py 第 200–272 行](https://huggingface.co/whynlp/tinyllama-lckv-w10-ft-250b/blob/28759c8c468bcd9398be648f00e460839ffb8d02/modeling_lckv.py#L200) 在单词向上读时要求零填充，[cache_utils.py 第 453–465 行](https://huggingface.co/whynlp/tinyllama-lckv-w10-ft-250b/blob/28759c8c468bcd9398be648f00e460839ffb8d02/cache_utils.py#L453) 将零置于最左端，然后 [utils.py 第 149–190 行](https://huggingface.co/whynlp/tinyllama-lckv-w10-ft-250b/blob/28759c8c468bcd9398be648f00e460839ffb8d02/utils.py#L149) 为去掉对角而移除最后一列。因此按零起始位置 t，单词读者 5–15 看一个零向量和位置 0 到 t−2，少看最近一个历史词。首词输出为零。其他层读全部严格过去。实现中以额外 0 分数列表示零键值，保留其归一化质量。仅同层删除当前词、所有层都可见 t−1 的版本另列为[论文严格历史对照](https://arxiv.org/html/2405.10637v1)。此处以原始索引缓存配合 FA2 的语义为基准。作者 eager 版本全遮罩首行用有限最小值的行为不能默认等同。

| 运行设置 | 前缀 | 续算 |
|---|---|---|
| `native` 主条件 | 发布版默认规则，超过 9 词时先计算 0–4，在 5–16 固定同一输入做 7+2 次更新，最后运行 17–21 | 发布版逐步 |
| `native_strict_suffix` | 复用上述同一个前缀 | 改为严格过去，隔离逐步掩码 |
| `blocked` | 强制发布版逐步的等价分块 | 发布版逐步 |
| `paper_blocked` | 严格过去的等价分块 | 严格过去 |

[原生调度](https://huggingface.co/whynlp/tinyllama-lckv-w10-ft-250b/blob/28759c8c468bcd9398be648f00e460839ffb8d02/modeling_lckv.py#L382) 在不超过 9 词时选择逐步路径。长输入从来源 16 的当前区间零初始化，每次拿前一轮的来源 16 历史更新 5–15。16 自己用本轮新算出的严格历史。最后一次才提交当前区间，7+2 指前向计划的九次迭代，推理没有反向传播。九次迭代不足以保证任意长度前缀与严格逐词相同。分块路径则把独立的 0–4 与 17–21 并行化，受依赖约束的 5–16 在发布版逐步规则下每次可计算两个词，因为后一个词也看不到前一个词的来源 16。严格历史版本每次仅计算一个。对应的逐词基准为 `sequential` 和 `paper`。

这些路径重建上述运算语义，实际采用 FP32 点积与 softmax，未调用 FlashAttention 2。与发布仓库的真实模型输出尚未逐位比对。短参考 CLI 的 native 前缀与逐步输出差用于识别路线不同，不能把所有差都归为算子误差。

## 预先固定的文本检验

[prepare_wiki.py](prepare_wiki.py) 仅读 [Salesforce WikiText-2 raw v1 官方测试分片](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)和[固定的 W10 tokenizer.json](https://huggingface.co/whynlp/tinyllama-lckv-w10-ft-250b/blob/28759c8c468bcd9398be648f00e460839ffb8d02/tokenizer.json)，在内存完成，不落原文。以单等号标题划分文章，跳过标题、空行和不足 145 词元的段落。去首尾空白，不加起止词，除去前 145 个 ID 中有保留词或越界词的样本，按前 145 个 ID 去重。从 4,358 行得到 991 个合格段。先按散列排每文章内的段落，每轮按文章散列顺序各取一条，至 96 段。60 篇文章中 36 篇各两段，24 篇各一段。96 个前缀无重复。跨段有一段相同的 16 词元短语，未发现相同的连续 32 词元。没有按模型表现筛选。文章编号仅为聚类用途。输入 ID 可以还原文字，按语料使用范围保管。

- [wiki96.ids.json](wiki96.ids.json) 仅含 96×145 个整数词元和匿名 article 字段，无答题标签。[本机登记](wiki96.lock.json)记录散列、原始行号与抽样种子，无自然段原文。可执行 `python -B prepare_wiki.py` 复核，它拒绝覆盖有差异的文件。
- 每段先处理位置 0–127。各分支都先看到位置 128 的过渡词，随后以共同真实历史依次预测 129–144，共 16 个词。第 128 词不计分，因为答案分支建立前已从同一个完整前缀产生预测。
- 保护位置 0、127。按种子、段号和绝对位置的 SHA 次序，从 1–126 留 8 个，全部来源用相同集合。默认无补偿，`--compensate` 和第二种子是额外敏感性检查。每个来源的所有读取者同步改变访问，不逐读口另收储存费。每段 25 个分支共批生成，含完整、全薄、逐个来源单删、逐个来源单保和完整重复。完整 BF16 前缀净 KV 1,441,792 B，单删一源 1,320,960 B，只保一源 233,472 B，全薄 112,640 B。
- 优先比较 `NLL(drop16)−NLL(drop21)` 与 `NLL(keep21)−NLL(keep16)`，正值支持 16。另报与 17–21、0–4、全体私有源等权均值的同向对照以及逐项原分。每段报告平均自然对数损失、由同模式满缓存分布指向该分支的 KL、首选词与完整路径一致率、实际下一词准确率。先按段平均，再按文章整组重抽 20,000 次，分母按每次抽中的段数重算。输出为逐项 95% 区间，未对所有探查全局校正。若只出现 KL 差距，没有自然文本 NLL 支持，只能报告分布差异。
- 主路径用显式 mask 保持同批形状，首批第一段另用真实裁剪的单样本缓存与同序列遮罩比较，并单列遮罩与多分支批量的漂移。该程序检验内容价值，不能从单样本实体复核推断批量推理速度或整批常驻内存。来源 16 的共享次数、位置与向前层提供历史的作用天然绑定。只胜末层能推翻无条件末位优先，仍不足以隔离共享的训练因果作用。

## 本机已核与待核

[逐词测试](test_lckv_ref.py) 用缩小宽度但保留 22 层所有权的随机参数，按另一种逐行实现对照，发布版和严格历史逐词最大 logit 差均 2.38×10⁻⁷。分块与对应逐词相差不超过 3.28×10⁻⁷，裁剪与遮罩不超过 3.58×10⁻⁷。[自然文本程序的合成测试](test_natural.py) 在 FP32 与 BF16 两组共 48 个动作上逐一对照真实裁剪，最大平均 NLL 差 4.77×10⁻⁷。另查了官方权重文件公开头部的 179 个 BF16 张量与 1,088,514,048 个参数。未下载权重主体，未测 GPU 质量、速度和实际漂移。

| 文件 | SHA-256 |
|---|---|
| [lckv_ref.py](lckv_ref.py) | `b7ceb9a14faa3ccdc1017c9d9c048588b8218a23140c1957223cea7931508919` |
| [natural.py](natural.py) | `5df38fc15d4535f106965e1295ecb2638ec75acb7a6c8ad43368247625d77712` |
| 96 段输入 | `dc385631034a86020e382e48921aa52d60c04941a829437294b7c48a442aa429` |
| 本机抽样登记 | `814dcebd66b80292b3d4fbaccf377b9d697f08b0064fada8d09698aefd58081e` |
| 发布仓库登记的模型文件 | `6d07eabdbaa1683be0a28d1af9a6495ee3f4201b9d04bd9ab9ac4e831188c9b2` |
