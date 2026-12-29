# R10 只读校准输入接口

在 R10 目录导入 `dp10 as d`。普通 Python、NumPy，无 GPU 初始化。脚本不发现数据目录。锁文件只在调用方指定的 R10 子目录创建，不覆写。

```python
# K 为外层，V 为内层
actions=d.ACTIONS   # ((1,1),(1,2),...,(5,5))
# tag 取 B/E/N/M/Q，codec 取 rot/rtn，rate 为浮点 1.25/1.5/2.
# width 是物理源宽度整比，glob 是全局物理源索引，owner 为各读层对应的物理源索引
# joint 为原 R8 fit.risks.joint_rate，形状 [S,25]。Qwen 传 None
orig=d.initial(tag,codec,rate,width,glob,joint)  # Gemma 返回 J,F,J_K，布局均为 [[k,v],...]
meta=d.spec(tag,codec,rate,width,glob,owner,joint)
# cf[g] 与 cc[g] 都是 FP64 可转换的 [12,S,25] 数组，CAL12 原顺序
# 每页先均匀平均该页至多四个真实教师词位置。cc 可为相对 J 的差或绝对单源 KL
# rot+Gemma 的 cf 需要 LS/IP/CONST12；rot+Q 只要 LS/IP；rtn 1.5 需要 RTN/SHIFT
# rtn 2.0 无需 cf，传 {}。cc 仅 rot+Gemma 1.25 需 LS/IP，其他传 None
plan=d.make(meta,cf,cc)   # 自动读同目录哈希锁定的 dp10_seen.json
# plan['layouts'] 为 名称→布局，plan['pool'] 为 摘要→布局，plan['pairs'] 为 [{id,a,b,...}]
# 只需对 plan['endpoints'] 对应布局计算局部指标。endpoints 也是 摘要→布局
# rules = ('LS','IP') 或 ('RTN','SHIFT')
# local[g][sha][metric] 为长度12的浮点列表，metric = alpha/mse/mass/out
# alpha 为 P_alpha，mse 为相对 K MSE，mass 为 alpha 差平方，out 为完整读出平方差
# 输入已按页等权汇总。不变的 K1 占比由脚本按物理全局源标量数计算
pred=d.lock_local(folder,plan,local,cal_ids,protocol_sha)
# cal_ids 为 12 个有序身份字符串或不含答案的元数据字典；protocol_sha 为协议锁 SHA-256
# 仅完成上一步后跑整池两种规则，每布局向量同一 CAL12 原序，kl[g][sha] = [12]
frozen=d.lock_pool(folder,kl)
final=d.load(folder)
# final['layouts'] 含原布局和 POOL_LS/POOL_IP（或 POOL_RTN/POOL_SHIFT）、留一及交换别名
# final['deploy'] 每条含 name,rule,layout,sha,aliases，按布局和读法去重，aliases 包含 name 本身
# final['deploy_all'] 为去重前的 name,rule,layout,sha。BF16 由调用方单独处理
# final['pairs'] 保留方向和摘要，final['predictions'] 为局部规则和整页 KL 的按对预测
```

规范布局摘要用 `d.h(layout)`，源序嵌套整数数组、UTF-8、无空格。无向对用两个 SHA-256 十六进制串升序连接后再取 SHA-256，方向从锚点指向邻居。每个模型、编码器、预算单独使用新目录。局部锁为 `predictions.lock.json`，整池锁为 `pool.lock.json`。主分配按源顺序及 K、V 升序，K 优先敏感性按 K 降序、V 升序。相同模型的旧布局即使读法或编码器不同也保守标为已观察。单端布局曾出现只标记，旧的无向交换对才会在 B3 排除，不改变 B1 共池。两条锚点如果产生相同新邻居，按无向对摘要顺序只取首个。

## 旧记录与验算

- `dp10_seen.py` 只在工作站点名读取 R9 的 cal0、floors、Factor/Cross 计划、Forecast 表、Qfixed/Qequal 布局和 SearchB 两个池锁。只提取白名单布局字段，不遍历其他记录。输出 `dp10_seen.json`，其中 seen[tag].layouts 和 .pairs 分列完整布局与无向对的摘要及出处。B/E/N/M/Q 各自有 381/27/25/27/9 个已见布局，367/14/15/17/4 个旧动作对。上传计算只需已封存的摘要表和 dp10.py，不运行旧资料枚举。
- 旧对包括 J/F、floor_k 对已用变体、loc_k 对 loc_v、Cross 中同位宽交换、旧四格各边、SearchB 预指定两轮各自锚点到实际访问邻居。单独出现在静态列表不产生全连边。新 B3 对的 old_a、old_b 和 old_pair 保存旧身份，edge_log 逐对列出排除原因。旧单端标记不构成额外回避。
- 若额外定长字段或组尾补齐引起非比例收费，`d.spec(...,prices=cost,cap=amount)` 传每源 25 项真实整数价目及精确额度。全码定长开销应事先扣除。常规统一开销走 width 比例。图形接口只支持动作间字节差严格按有效码位计算的情况。
- 逐价目前缀状态只需保留两个不同的最低代价路径。任一更差前缀都有两条不劣前缀可接相同后缀，故不会产生更好的前两解。代价允许为负，严格用尽预算。每源平移常数不改变可行布局间的代价差，数值偏差以 translation_error 和 translation_same 留存。次优为另一条不同布局，并列时 gap 可为零。
- `python -B dp10_test.py` 覆盖 24 个小穷举例、次优和动作并列、费用不整比例、无解、独立邻居枚举、历史 2 位 J、六组锁与图形检查。锁与图形仅合成、内存中生成。四个旧检查点两档 J/F 已由原 R8 曲线逐项对齐 cal0 和 floors。脚本默认不读取任何旧输出成绩。

## B2、B3 离线统计模板

```python
import dp10_score as s3
import dp10_transfer as s2
import dp10_plot

# 已经由调用方按 allow10.json['dev'] 排列，DEV2 在前，DEV1 在后
# X[(sha,rule)] = 长度48列表，每项为 dict(U=...,first=...,second=...,both=...,kl=...,bytes=...)
# 完整基线 X[('BF16','BF16')] 同样结构，U = min(first, second) 为百分制
# both 用0/1、布尔或0/100，kl 用两问等权均值或含两问数列，bytes 用实付整数
panels2, panels3 = [], []
for folder, X, group, price, lengths in supplied_conditions:
    U={key:[row['U'] for row in rows] for key,rows in X.items()}
    panels2.append(s2.collect(folder,X,group))
    panels3.append(s3.collect(folder,U,group))
    totals={}
    for (sha,rule),rows in X.items():
        if sha=='BF16':
            continue
        bill=[int(v['bytes']) for v in rows]
        assert totals.setdefault(sha,bill)==bill
    # price = 每物理源每视觉位置的 BF16 K+V 字节 4Hd
    # lengths = 同样顺序的48个真实有效视觉长度
    dp10_plot.plot(folder,price,lengths,total_bytes=totals)
r2=s2.aggregate(panels2,'b2_fresh')
r3=s3.aggregate(panels3,'b3_fresh')
print(r2['gate']['primary'],r2['gate']['primary_controls'])
primary=[r for r in r3 if r['tag']=='Gemma4models' and r['codec']=='rot'
         and r['rate']==1.25 and r['group']=='DEV' and r['metric']=='mse'
         and r['endpoint'] in ('alpha_minus_U','alpha_minus_accuracy')]
```

每个条件只传一次。group 可为条件名、None，或逐父文档分组向量。真实标签由原评分端读取，这三个模块均不读取答案文件。B2 逐页检查预算和总差恒等式，按布局与读法复用，跨模型在同一父文档内等权。b2_gate.json 分拆各主要条件，不能单独给出最终判决。B3 的六种指标为 alpha、mse、mass、out、kl、k1。先比较一对布局，再对所有动作对等权，最后在同父文档上对四个固定检查点等权。K1 占比按全局物理 K 的标量数加权。两端校准方式相同时的零差保留。统计模块仅四个旋转码 Gemma 齐全时输出合并行，不混入外推。
 
`python -B dp10_score_test.py` 和 `python -B dp10_transfer_test.py` 在内存合成同向、异向、同布局、删校准页、故意不等费等数据，核验 50,000 次父文档配对重抽和判断逻辑。二者均使用种子 6122811，普通区间用 2.5% 与 97.5%，调整区间用 0.625% 与 99.375%。秩不定义不填零；若有重抽未定义，秩区间留空并报告有效次数。
