# 64 份 OCR 与纯文本配对查表材料

**64 个底表、每表两种载体、每表一道相同的问题。** 图像从空白画布直接排印同一份八行文本，没有旧图、题号、水印、答案提示或额外标题。8 个英文实体与 8 个被问行位完全交叉，每种组合出现 1 次。每个实体各问 8 次，每行各问 8 次。全库 512 个三位数互不相同，64 个被询问值也互不相同。同一句问题在 8 个底表上对应 8 个不同值。

## 输入和评分

- [pair64.zip](pair64.zip) 是 ZIP_STORED，含 `0.jpg` 至 `63.jpg` 的真实 RGB JPEG 和 `index.json`。索引为 64 项的数组，每项只有字符串 id 和对应 JPEG 的 SHA-256 字段 sha。
- [pair64.json](pair64.json) 是 UTF-8 JSON 数组，每项独占一行，字段为字符串 id、整数 index、八行 text、题号 qid 和原始问题 q。编号从 0 起，完整题号沿用 `pair64:000` 至 `pair64:063`。两个文件均无答案字段。索引可用 id 对齐，保存预测时用 qid。
- **图像分支仅传入图片与 q。纯文本分支仅传入 text 与同一 q。** 不把 text 作为图像描述或附加 OCR 输入传给图像分支。模板中的换行或图像边界应单独记录，不改变题文。每个分支独立建立会话和缓存。
- 只在本机用 [score_pairs.py](score_pairs.py) 的 `score_id(qid, text)` 返回 0 或 1。它校验文件摘要后从对应表格和题文重建参考，无需单独的答案文件。去首尾空白后允许一对包裹引号、括号或反引号，另允许一个末尾句读标点。主体必须是完全相同的三个 ASCII 数字。额外说明、负号、小数、百分号或多个数字不能通过。批评分 `evaluate({qid: prediction})` 要求覆盖全部 64 题。
- 推断按底表成对，每张表只贡献 1 个独立单元。图文两臂可报告各自正确率、只对其中一臂的表数和成对差。任务内容相同不能消除编码器、位置、模板和词元数量差异。

## 如何确定成员

[prepare_pairs.py](prepare_pairs.py) 使用固定前缀 `VisContract/R6/modality/pair64/20261228/v1`，各参数用斜线拼接成 ASCII 字符串，按 SHA-256 十六进制升序排列。所有随机化过程没有使用模型预测或成绩。

1. `target/word/row` 排列所有 8×8 种组合，row 从 0 到 7。实体为 Apple、Berry、Grape、Guava、Lemon、Mango、Olive 和 Peach，均为五个英文字母。
2. 每页用 `order/index/word` 对其余 7 个实体排序，再把目标实体插到已指定的行。行序受目标行平衡约束。
3. `number/value` 单独排序 100–999，依次取前 512 个，按页号和行号每页分 8 个。数值排序不使用实体或目标行，采用不放回抽样。
4. 每行固定为五字符名称、四个 ASCII 空格、三位数字。行间用一个 LF，无尾随换行。该字符串既是 text，也是画布唯一的字面内容。问题模板为 `What is the number for [word]? Reply with the number only.`，替换占位符后不保留方括号。

渲染在 1,092×1,092 纯白画布上使用 96 像素 DejaVu Sans Mono Bold，字色 RGB(17,24,32)，基线从 y=152 起，每行加 120，水平居中。JPEG 质量 100，色度不抽样。环境为 Pillow 11.1.0、FreeType 2.13.3、JPEG 9.0 和 BASIC 排版。字体来自本机 Windows Fonts 下的 `DejaVuSansMono-Bold_0.ttf`，SHA-256 为 `b908e119ab3a02a34f5ebeb479a1dcbf5682e90cdbdb5c13d68bb55b4d423326`。可用 `--font` 传相同字体。字体及 JPEG 编码库变化可能影响字节级重建。

## 本地核验

```powershell
python -B prepare_pairs.py --verify
python -B score_pairs.py --verify
python -B verify_pairs.py
```

- 重新生成 ZIP 和问题清单后逐字节一致。独立核对 64 份不同底表和图片、64 个唯一题号、每种实体与提问行的组合各一次。每题对所有 8 个表内数值逐个评分，目标全部命中，其余 448 项均拒绝。另通过 960 项格式评分对照。
- [verify_pairs.py](verify_pairs.py) 从实际 JPEG 解码灰度值，以 3×3 均值降至 364×364。独立用字体覆盖率生成 8 个单词与全部 900 个三位数的模板，按余弦相似度从图像反读。512 个单词和 512 个数字均与文本一致，64 个图像查表答案全部匹配。最优与次优的最小间距在单词上为 0.1797，数字上为 0.0341。该检查已知版式和字体，只验证输入可辨性与对齐。它没有测量通用 OCR 或视觉模型的准确率。

| 推理文件 | 字节 | SHA-256 |
|---|---:|---|
| pair64.zip | 15,903,834 | `d686361ccd41e5034f0d34b8b1af92832a9ff07c8e9ec740c18d35f93174b6f3` |
| pair64.json | 14,511 | `99096f30ec08694283d61664b6d83e57042de3a4df0faa318f0d4822bdd0c7a0` |
