# VizWiz 同题双图 · 32 组

**64 张真实验证集照片，32 对原始问题逐字相同，每对完整参考集合互斥。** 各组原题文互不相同，简化大小写、数字词、冠词和标点后剩 30 种，按题文聚类可做敏感性检查。问题和图片均来自 [VizWiz-VQA-Grounding 官方页面](https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/)与 [VizWiz-VQA 官方页面](https://vizwiz.org/tasks-and-datasets/vqa/)。[答题证据原论文](https://arxiv.org/abs/2202.01993)介绍了由视障者拍摄和提问的真实场景。VizWiz VQA 官网页列出 CC BY 4.0 与原始引用信息。请保留来源。本批只用于研究复核，未将照片或答案发往外部。

## 推理边界

仅 [viz64.zip](viz64.zip) 与 [viz64.json](viz64.json) 用于推理。ZIP_STORED 内有 0.jpg 至 63.jpg 和 index.json。每项含字符串 id、原图 sha 和单元素 qs，问题只含 id、q。外部问题清单另有零起始整数 index。题号为 `r8viz:000` 至 `r8viz:063`。图片保持原始 JPEG 字节，未另存处理后的像素。

**先做 EXIF 方向校正。** 第 39、40 张图片的 Orientation=6，存储为 2592×1936，官方标注坐标基于旋转后的 1936×2592。其余 62 张方向为 1。请按下式读取，再由模型原生处理器缩放。只在读取时确定图像方向。

```python
from PIL import Image, ImageOps
import io
image = ImageOps.exif_transpose(Image.open(io.BytesIO(blob))).convert("RGB")
```

第 i 张的配对编号为 `i // 2`，搭档为 `i ^ 1`。本地 [score_viz.py](score_viz.py) 提供 `score_id(key, text)`、`pair_id(key)`、`region(key)`。后者返回 width、height、polygon（正向原图像素坐标 [x,y]）和多边形面积占比。标签、原图编号、题对关系与证据只保存在 grounding.local.json、geometry.local.json 和评分端，勿将这些辅助文件或多边形用于模型选位、校准或给出答案。对每张图独立初始化，模型只看本张图和同组原题，不传分组、顺序、文件名和另一个答案。

## 抽样与验证

- 只读[官方定位标注](https://vizwiz.cs.colorado.edu/VizWiz_final/VizWiz_grounding/annotations.zip)的 val_grounding.json。1,131 个条目，743 种严格题文，其中 457 条所在题文在不止一张图出现。按源图编号连接[官方 VQA 验证投票](https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip)，核原题一致。没有查看模型结果。**选样使用官方参考**以保障题对互斥，不能称为无答案筛选。
- 要求对应众数归一后至少 4 份官方投票支持，排除不可答主标签。人工多边形至少三点，坐标在图内，面积占比为 [1%,50%)。用官方原始投票及定位数据里的回答原串、VQA 预测规范串、简化词串构成并集，要求配对两端不交。找到 34 种可用原题文。先按简化后不同的问法各取一组，再补齐 32 个原题文。图片内次序、每题一对和题组次序均用 [prepare_viz.py](prepare_viz.py) 的固定种子散列。原题文是字面完全相同，不是重写或翻译。
- 原图 JPEG 的 SHA、解码 RGB 各 64 个唯一值。按 EXIF 正向计算，跨全体最小 dHash 汉明距离 8，组内最小 14。面积比例最小 1.05%、中位 14.35%、最大 49.95%。多边形对应的是官方定位标注的众数，不能直接视作所有可接受同义答案都必须依赖的最小证据区。定位与普通 VQA 数据的 10 票串多重集有 57/64 完全相同。7 张有差异，故以正式 VQA 投票评分，同时用两类参考排除交叠。64 个定位众数在正式 VQA 中均获至少 5 票、得满分。

## 分数和可证伪检查

独立复写[官方 API](https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/API.zip)中 vqaEval.py 的预测端标点、数字词、冠词和缩写规范，使用十票留一软分。如果标准预测匹配 n 个真实投票，返回 min(1, 0.3n)，范围 0–1。正式投票保留原串。逐条对照 1,280 次显式留一公式及伙伴评分，配对另一图均得零分。与定位任务的 IoU 分开报告。

**无图确定性上限。** 固定输入与相同解码器在两道相同题文上只能给同一预测。因每对有效投票集合互斥，至多一图得正分，组均值不超过 0.5，组最低分与双满分率必为零。该界要求无图分支不携带图像尺寸、文件号或会话状态。每图独立随机猜测没有“组最低分必为零”的逐次保证。主统计建议按 32 个题对配对重抽，另报 30 个规范题文聚类。图像测量应先按原生缩放、裁剪和填充映射多边形，按覆盖面积、相对位置和形状匹配非目标区域，比较同一图像和相同干预预算。目标掩码不应由模型注意力反推。

## 文件与复现

```text
python -B score_viz.py --verify
python -B score_viz.py --pred predictions.jsonl
python -B prepare_viz.py
```

预测 JSONL 每行 id、pred。评分器不联网。准备程序仅访问公开来源，复用已有图像时重验 CRC 和摘要。没有下载完整的 3,488,913,457 B [验证集图包](https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip)，按 HTTP 206 取目录和 64 个入选成员。定位标注保存在本地元数据，未获取整包二值掩码或训练图像。API 脚本只静态读规范所需常量，未执行远端代码。

| 本地文件 | 字节 | SHA-256 |
|---|---:|---|
| viz64.zip | 28,122,189 | `1142898efaa9ebf5af1934cd6132076dfb52c0d2d586a336f6aee1d590a47d06` |
| viz64.json | 9,552 | `01f217cc7b6bb46aec6e778e18bd24ed5b3707da6468d944b39271ddccff55f3` |
| grounding.local.json | 本机核查 | `b44ac9081df28d02c3fd2edda485c6354531b07cf063d4b734c997b80576147c` |
| geometry.local.json | 本机核查 | `8949790461b5a660d2f61dd3aa5e142c6cc7a93617c21ae4f2c4a9b09f802959` |
