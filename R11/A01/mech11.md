# R11 统一 K/V 双通道机制

本组脚本只接受调用方交付的内存对象。没有数据发现、模型下载或读取答案功能。唯一的前期回归入口是 `mech11_fork.py`，限定 R10 已明确观察的原图 40。

## 运行接口

```python
# 由主程序按锁生成、写入、重开归档，之后才绑定当前页问题。
# p 采用 R10 的 Page 与模型接口，CPU 控制与正式模型均使用单条无补齐。
import torch, mech11
torch.backends.cuda.matmul.allow_tf32 = False
packets = {
    '12': {'ls': ls12, 'ip': ip12},
    '21': {'ls': ls21, 'ip': ip21},
}
m = mech11.run_page(p, packets, audit=(j in [0, 1, 24, 25]), probe=False)
record = dict(tag=p.model.tag, j=j, src=p.src, qids=qids, mech=m, files=costs)
```

每个叶值是 `(p.start,blocks)`，blocks 按物理源存 `[(K,V),...]`，含非视觉前缀。costs 与 packets 同键，叶值为 codec10.store_one 的费用回执。12 表示所有来源 K1/V2，21 为 K2/V1；两个数字都不是历史 J/F 的简称。Gemma 调用 R10 的单条通用执行器，其字典键参数检查只接受 J/F，因此在内存中临时按顺序传入，输出即恢复真实 R11 名称。所有实付和独立解码须由调用方记录。Qwen 的物理长度为 s+N，解码从 s+N+rope_delta 开始，站点从给定 K 表加载。Qwen 在本试验没有额外共享读层，切勿将连续 GQA 7 比 1 计作层间共享。

- 各角色重新创建缓存，首问自主生成，固定二问仅计算首个预测位置，真实二问使用当前角色自己的回答。每轮最多 24 个词元，停止和 top-2 间隔在 sequence 字段。首词完整词表 KL 固定教师使用同一对提示。
- native0 / native1 分别使用原始 LS、精算 IP。在 Gemma 上是旧归档原生 ORIG；Qwen 使用不替换注意力注册表的 HF DynamicCache，显式设置三个逻辑坐标轴。sham0 / sham1 保持同一套内容和总量。
- residual00/10/01/11 计算 Yⱼ+(αᵢ−αⱼ)(mⱼ−t)，保留物理内容端原生输出的浮点残差。nshift00/10/01/11 独立计算 LSEᵢ−LSEⱼ，施加在可见视觉 logits 上，之后调用原生联合 softmax。先选择当前布局的 LS/IP 文件，再按当前分支自己的查询计算，不允许取另一条生成轨迹的入端状态。所有端点与混合格执行相同的干预运算。
- Qwen 的普通重放 ordinary0/1 走显式全零增量掩码；rawshift00/10/01/11 保留直接施加逐头掩码的结果。原生单词增量可能省略掩码。为隔离该内核差异，Qwen 的 nshift **每个位置、每个分支**都用 Y_native+(Y_masked_shift−Y_masked_zero)。两个 masked 调用使用相同的逐头形状。rawshift 是第一项真实平移输出，不含这个残差校正。两种平移的结果和与原生差值分开留存，不用 rawshift 的正负替换主实现。不按 i=j 选回原始答案。
- 任一布局的 sham、两路 00/11 或共同历史的数值路径不符时，应先复核输入、码流、可见位置与逻辑位置。局部混合计算的严格容差为 atol=1e−5、rtol=1e−4。native 与显式 FP32 的内核舍入差单列，不能利用局部解析等式认定整网端点闭合。
- audit=True 时使用同输入 FP64 参照，并记录实际头映射、缩放、支持与每层最后有效位置的 Q、K、V、注意力输出、输出投影后和层后轨迹差。未关闭无效位置掩码。若仅作首行数值定位可传 probe=True，返回不参与正式评分。长序列或混合格异常应保留原结果，另建任务复核，不降低阈值。

## 旧页回归与 CPU 测试

在服务器的 R11/A01 和原已核库路径下调用 `python -Bu mech11_fork.py QPrior`。只读取旧运行的核对记录、既有白名单、已观察的压缩文件和旧问文；没有任何新布局或任务评分。核验无钩路径、存储前缀与外接前缀、显式零掩码与省略掩码，并留存首分叉时间、输入摘要和层级差别。

合成测试 `python -B mech11_test.py` 需要依赖 aa10、aa10_ops、aa10_native、aa10_repair、aa10_test、qq10。合成 Qwen 故意使单词全零与省略掩码有可见差异，验证保留原生残差的版本恢复两个端点、直接平移仍保留差异。CPU 合成值不能当作真实 GPU 结果。

## 独立机核和评分

```python
import mech11_stats as audit
# rows 限同一个模型，按已核 J=0..47 的实际白名单传入。
before = audit.aggregate(rows, None, allow=allow)
final = audit.aggregate(rows, score_id, allow=allow, out=folder)
```

allow 接收原白名单字典或其 dev 列表。score_id(qid,text) 返回 0 到 1 的原始 ANLS，仅在全部正式实验结束时由主机离线评分器提供。两种实现如实分别汇总 H，绝不能平均成更强的结论。详情、差值和分叉逐项保存。