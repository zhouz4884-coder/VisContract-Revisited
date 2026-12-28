# InfoVQA 第三任务开发探针

2026-12-28。可用 [48 图双问 ZIP](info_dev48.zip) 检验信息图中的细粒度文字、跨区域关系和数值问答。与新文档和自然场景文字任务的现有来源锁按原图 SHA-256 无交集。[异模型历史记录](../../baseline_matrix_v3/docs/MILESTONE_M1_FP16_ALL4_FULL_REFERENCE_v2.md) 的 InternVL3-8B 参考在完整 DocVQA 和 InfoVQA 分别为 91.40 与 72.10 分，仅提示难度可能不同，不是本模型或本子集结果。

## 独立性及限制

[四个本地官方分片](../../TrajKV/audit/a2/round8_infovqa_official_metadata_v1.json) 来自 lmms-lab-encoder/DocVQA 中 InfographicVQA validation，原行 data_split 为 val，revision `539088ef8a8ada01ac8e2e6d4e372586748a265e`。全表 2,801 问，500 图，429 图有至少两道不同题。按原图 SHA 和来源元数据依次排除另一课题已登记全部 196 图、旧 R8 的 64 图、固定 P1 的 128 图，剩余 233、202、146 图。再避开固定 P2 的 500 个已评题号后，仍有 132 图可组成双问。按固定散列顺序取 48 图，每图取两个不同题号及不同题文哈希，先锁定，再导出原图与原题，最后独立生成标签。没有依据答案、OCR、分数或图像尺寸选样，未读取封存原始内容。

固定 P2 对每张图都问过一道题，旧 M1 参考覆盖完整验证集。因此 48/48 图与旧 P2 图像重叠，题号交集 0/96；与全量原生银行题号重叠 96/96。只作本阶段的跨域开发探针，不宣称跨项目全新或独立确认。若满精度掉分，先按题号对照同模型、同输入和同预算的完整与压缩全读，区分任务本身难度和因压缩新增的损失。按图配对统计。

## 使用与复核

- [无标签输入](info_dev48.zip) 共 24,169,339 字节，SHA-256 `ba41b8ac531c2c3f6af107da1ed5a9f1b26311d0800d79fa98d243dc799bb3c8`。ZIP_STORED 内含 `index.json` 与 `0.jpg` 至 `47.jpg` 的原 JPEG 字节。索引的 id 为字符串，sha 为原图 SHA，qs 两项分别含 `id="info:官方题号"` 和 q。像素面积最小、中位、最大分别为 204,000、3,005,580、29,046,792，未在打包时调整分辨率。
- [独立标签](info_dev48.labels.json) 只留本地，SHA-256 `a413af94e01979398392bf1e9af97d5f5d8171a3720a79acb6c834ba57cabd78`。[锁定清单](info_dev48.lock.json) SHA-256 `383d4cbc45ee58a4b673b11279938d4d9302a152a2f4e2c177d9895fa1b1e3b8`。
- [评分入口](score_info.py) 支持 `score_id(qid,pred)`、`exact_id(qid,pred)`、`evaluate({qid: raw_pred})`、`labels()`。命令行 `python -B score_info.py --pred predictions.jsonl`，每行一个 id 和 pred。沿用新文档的严格 ANLS 大于 0.5，casefold 加折叠空白后在所有参考中取最佳值。返回 0–1；备选 vendor_rawlen 不是主指标。
- 依次执行 `python -B prepare_info.py`、`python -B score_info.py --labels`，或直接执行 [核验脚本](verify_info.py)。已重算排除清单与 ZIP，逐题核实 96 份参考与原始 Parquet 一致。768 项 ANLS/精确匹配交叉对照与 5 项错误拒绝全部通过。没有模型调用、下载或外发。
