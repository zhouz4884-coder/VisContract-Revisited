# Qwen2.5-VL-7B 非共享接口

仅依赖同一进程的 torch、transformers 4.57.6、Pillow、NumPy 及标准库。模型由 Q10_MODEL 或 R9 默认 DISK 位置加载，模型与变换均只使用本地已有材料。数据由主框架通过 CAL12 与 DEV1/DEV2 明确白名单逐项提供。适配器不发现数据，不扫描目录，不读取任何参考答案。对所有索引先完成父源、图片 SHA、问题编号、批次白名单核对。

## 调用

- `m=qq10.load()` 加载唯一可见 CUDA 卡。m.tag 为 Q。m.net、m.lm、m.tt、m.proc、m.marker、m.ends、m.rule、m.env 对应 HF 条件生成器、语言模型、分词器、处理器、图像编号、停止词、规则和环境。m.rule 是字典，28 个独立全局源，4 KV 头，28 查询头，宽 128。第 i 层只读第 i 源。每行 BF16 的 K 加 V 为 2,048 B。无滑窗，仍核物理长度和原始 mRoPE 位置均低于模型最大长度。
- `p=qq10.capture(m,image,src)` 仅输入一幅 PIL 原图和图片 SHA。图像上限 3,072×28×28 像素。p.s 是图像前固定文字长度，p.n=p.N 是视觉长度，p.start=p.end=s+N 是物理前缀长度，**p.delta 是另存的一项有符号 int32**，逻辑位置从 p.start+p.delta 开始。p.blocks=p.full 是 28 个 (K,V)，每张量 BF16 [1,4,s+N,128]。保留了旋转后的 K。归档必须保留 delta，扁平长度不唯一确定 mRoPE 起点。若已有头部保存物理 N 和 s，可将另一个独立位置字段用于存逻辑起点；不可用测试图的原始信息补齐。
- `x=qq10.suffix(p,q1,answer=None,q2=None)` 仅用模板和文字，返回后缀整数列表，从 vision_end 开始。题文为不带尾指令的原始字符串，另有 `qq10.bind(p,image,q1,answer=None,q2=None)` 供控制，返回原生 f 和后缀列表，额外核对处理器、图像与位置。第二问必须传该分支实际首答的 text。解档后可用 `qq10.from_archive(m,s,N,delta,src='')` 重建不带图像的轻量 p，再传解析出的 tables。部署路径不访问原图。
- `controller=qq10.Replay(p,tables)` 其中 tables 的外层为批 B，内层为 28 个 (K,V)，均含非视觉前缀。单臂完整为 [p.blocks]。同一张图多个布局允许共享不变张量引用。建议校准先 B=8，再试 16，32 必须测显存。3072 行时完整视觉单页约 168 MiB，避免预先堆叠整批整页；适配器只按层拼，原生掩码 SDPA 可能临时展开 GQA。
- `controller.forward(tokens,last=T)` 无生成，返回 FP32 logits [B,T,Vocab]。tokens 可为共同后缀一维整数列表、[1,L] 或 [B,L] 整数张量，也可为 B 个不同长度列表，后者左填充，位置仍按各自非填充历史。调用方追加教师首答至多 T−1 个词元。T 不可超过最短真实序列长度。`controller.answer_rows(suffixes)` 每轮从独立初始状态开始，返回首词 logits [B,Vocab] 和 B 个 {ids,text,eos}，贪心最多 24 词元或提前停止；ids 不含终止词。
- `z,watch=qq10.watch(p,x,T)` 仅单一完整 BF16 教师，x 为已经拼好的 token 列表，z 为 [T,Vocab]。字典 watch[层号] 为 (q,k,v)，q 是 RoPE 后乘真实 scaling 的 FP32 [1,28,L,128]，k、v 是纯后缀 [1,4,L,128]，均含完整 L 个后缀位置，**不含图前固定文字**。离线组装 t 要额外接上 p.blocks[i][:,:,:s]，并加后缀因果三角；不得再乘 scale。GQA 按连续每 7 个查询头映到一个 KV 头。
- `qq10.Replay(p,ls_tables,alt_tables=ip_tables,codes=['00','10','01','11'],kernel='split')` 为四格；两套 tables 均须与 codes 同批。先指定总概率所属位，再指定图内条件读出所属位。kernel 可为 split、shift 或 dense，dense 只允许 00/11。四格在该分支自己的同一 q 上作还原，不交叉灌入状态。原生两个端点要另外用 Replay(p,[LS,IP]) 走默认 SDPA。kernel 的结果不能直接标为原生等价。

## 主框架页对象及头部

- 通过主框架固定身份表加载。`qq10.base(m,j)` 只取授权 DEV 的图像。在所有部署文件写出后调 `qq10.enrich(p)`，附两道题和两次完整贪心返回。`qq10.calpage(m,j)` 只取 CAL 白名单的第 j 页和一个问题，最多生成 4 个位置，不能沿用其他架构的教师长度。p.idx 是面板原始下标，p.j 是当前授权序号，p.visual_idx 是实际视觉行位置。p.seq(0)、p.seq(1,首答字符串)、p.teacher() 和 p.histories() 延用主框架语义。CAL 的 teacher 列表长度为 1，DEV 为 2。每条回答有 ids、text、eos，ids 不含停止词元。
- [codec10](codec10.py) 已存位置起点，读入块的第三个返回值是 logical。传 `qq10.from_archive(m,s,N,logical-(s+N),src)`。绑定真实模板时要用原始 p，不在仅持归档状态的模型上重做图像处理。预算 70 与 84。所有 28 个来源都全局，1.25 位不得强制全 K≥2。
- 原生完整控制先按空问题截取视觉前缀，在第一次真实模板、第二次完整首答模板上核对视觉网格、3 轴位置和实际后缀 token。词表读出使用模型自己的 lm_head。每次新的 replay 调用均从空后缀缓存开始。Qwen 4.57.6 的 28 个查询头按 7 头一组读 4 个 KV 头，所有前缀 K 都已旋转，不能再次旋转。

## 运行命令

仅在主框架已完成允许清单与协议锁后执行。R10 运行目录提供 base10.py、allow10.json、protocol.lock.json、codec10.py、dp10.py 和按主框架配置的 bits.py。Qwen 环境沿用 R9 已核 4.57.6、BF16、原模型和原生 SDPA，固定单卡。各任务目录相对 R10，新建后不覆盖。只使用主框架的 CAL 和 DEV 取材接口。

```text
python -B -u qq10_test.py
python -B -u qq10_check.py memory QMem
python -B -u qq10_check.py old QOld1 --qfixed ../R9/Qfixed --lo 0 --hi 1
python -B -u qq10_check.py old QOld7 --qfixed ../R9/Qfixed --lo 1 --hi 8
python -B -u qq10_8.py QQ8pilot LOCK125 --lo 0 --hi 1
python -B -u qq10_8.py QQ8full125 LOCK125 --lo 0 --hi 48
python -B -u qq10_8.py QQ8full150 LOCK150 --lo 0 --hi 48
```

LOCK125、LOCK150 为对应各档已冻结的 B1 共池目录。只在主程序授权的预测锁与完整选择锁都有效时运行。按页编号区间拆分可恢复，输出中 j 是白名单序号，i 为旧页号，文件 i0000.json 的序号相对本次起点从零计。不能因高峰或形状删页后合并。

- QMem 用第一份实际校准页的 BF16 教师后缀在 B=1/8/16/24/32 各一次测无梯度 T=4，时间覆盖前向、不含加载。若生成提前结束，形状测量仅使用已出现的输入最后四个位置，actual_teacher_T 单列。显存包含重复 BF16 张量引用和真实的逐层临时堆叠，不包含任意数量的编码器缓存，不能用作 CF 上界。OOM 时留下失败档并停止更大批量。
- QOld 核对 R9 Qfixed 的 8 个原生 DEV 重合样本。只访问指定的 env 和按明确列表索引的 i 文件，不找旧烟测页。除原生完整路径外，还核对完整、全 2/2、全 3/3 归档的单条输出与旧批形状中 0、1、2 号位，仅用完整状态补余下 42 个槽。输入后缀、图前缀和位置摘要与 112 个旧格式片段合并哈希必须完全匹配。不能将同形状复核称为重新执行全部 45 条不同干预。若批形状复核 OOM，在保留原失败之后用 --no-batch45 另跑单条，批量一致性届时标为未完成。
- QQ8 先写出两个策略的 LS 与 IP 文件，分别读回并核对真实费用。1.25 位为 CF_LS 对 Q_swap，1.50 位对 K2V1。相同布局共用一份实测。每条路径单独贪心，两轮自行生成，对第二轮另在完整教师历史上记录首词 KL。sdpa00/11 用未改计算规则的注意力原语，cache00/11 用 HF 动态缓存预装前缀、完全关闭注册表替换。dense00/11 是统一显式联合归一。split 和 shift 各四格。每页保存实际序列、首步摘要、逐步前两名及间隔、同历史最大 logit 差和首个不同词。各区间首图另做局部误差、自换和重复；加 --audit-all 可在所有页记录该检查。局部误差统计为分块最大值分位，不代表所有标量的逐值分位。出现差异保留全部分支。只有真实生成和评分均符合事前口径时才能判闭合。
- 本地只验证 CPU 张量和模拟读口。单/批、左填充、增量生成、28 层查询捕获、显式四格、关闭替换的缓存路径及合成 128 维归档复核通过。CPU 逐头直接参考最大误差 FP32 为 $1.25\times10^{-6}$，FP64 为 $2.39\times10^{-15}$。历史形状模拟（N=3038、s=15、L=28）四格 FP32 最大绝对差 $6.62\times10^{-7}$ 以内。归档模拟 28 个独立来源、s=15、N=79，两个预算实际按字节恢复的长度为 1,307,520 和 1,378,304 B。CONST12 与 LS 的存储完全相同。上述均非真实 Qwen 模型成绩。没有访问服务器、模型候选或参考答案。

