# 备用批启用记录

**96 个新父文档、96 页、192 个原始问题。** 使用原有 [备用成员锁](reserve.lock) 中的顺序和前两问，没有重新择图、重选问题或依据模型表现筛选。启用后供低预算条件独立检验。原 [首批说明](README.md) 所说的备用“未打包”记录了封存时的状态。本次仅从已锁定成员重新取图和前两问，未导出第三问及参考答案。

| 无标签推理文件 | 字节 | SHA-256 |
|---|---:|---|
| [reserve96.zip](reserve96.zip) | 44,401,560 | 405e317d4e36695e9db7dbeef1da00a654713925ed3c97b216259b01133016b2 |
| [reserve96.json](reserve96.json) | 23,761 | 4ce6526b55434c72cb259b70123d994287dc0c3991477a743bef3fd0dccd6cc8 |

输入与 dialog96 相同，按 dialog_io.cases('reserve96') 读取。qs 每图两问，原始编号仅把 r8hold: 预留前缀换成 r8reserve:。96 张原图均为 PNG，以原始字节保存在 0.jpg 至 95.jpg，位图面积最小 603,670、中位 3,798,540、最大 5,054,960 像素。每个原始题号的对应图像均独立核对。ZIP 不含评分代码、参考答案或筛选元数据。

## 选取口径与外推限制

沿用 [事前规则](protocol.md) 和 [固定源版本](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e/DocVQA) 的 train-00003-of-00012.parquet。主样本已经选完后才安排后备父源。原备用顺序刻意优先满足能够替换首问的三问图，42 页有首问题型不相交且实词 Jaccard≤0.25 的可选替换，44 页实词低重合，另有 3 页合格三问、7 页只有双问。以上是候选第一问与第三问的差异，不能当作实际导出的第一问与第二问差异。实际两问有 17 页官方题型不相交，80 页实词 Jaccard≤0.25。不同问题并不代表一定关注到不同视觉区域。因优先选择三问图，备用批不能作为完全相同抽样分布的无偏重复。

与 R5/R6/R7 480 个父文档以及本轮另 108 个父文档逐项隔离，父源、docId、原题号、规范化问法、图像 SHA-256、RGB 和 dHash 均无重复。批内最小 dHash 汉明距离 5，到旧 480 和首批 108 各为 4。双问按规范答案和 ANLS 排除可直接复用的参考，参考答案在另一问题的题文中也不得以连续词序出现。该过程使用答案做离线筛选。问题为原始 DocVQA 标注，顺序按规则组织，非人工连续对话记录。该批属于项目独立确认材料，来源是公开训练样本，不当作官方测试集。

## 离线复算

[独立评分器](score_reserve.py) 只读取本地锁、构建辅助程序和公开原始分片，不导入 score_dialog.py 或原实验输出。调用 score_id(key,text) 得到 0 至 1 的 ANLS，严格超过 0.5 才计分。evaluate(predictions) 接受全部 192 个预测，图内双问先平均，另报分轮、逐图较小值和两问皆完全匹配的比例。配对区间按 96 个父源同步重抽，版本、模型和提问轮次均不增加父源样本量。

- python -B score_reserve.py --verify 核验材料、题号和评分。
- python -B score_reserve.py --replay 重放首批和备用批所有选取及排除步骤，已通过。
- python -B score_reserve.py --export 从原锁恢复两份输入，拒绝覆盖不同内容。
- python -B score_reserve.py --pred predictions.jsonl 读取每行含 id 和 pred 的本地输出，只报告汇总。

原 reserve.lock 散列仍为 f679549f2f816d0da4772e985f0c3ef312cd4efbe394ba73e53d0a1d4597b081，原 score_dialog.py 和六份首批输入核验无变化。未访问服务器或评估模型答案。
