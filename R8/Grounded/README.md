# GQA 同图双问，96 张真实照片

**可测的问题**　当颜色题与左右位置题询问同一对象或不同对象时，保留图像信息的策略能否维持两问正确率，遮住目标框是否比遮住另一个对象更影响当前答案？同框与分离各 48 张，共 192 个官方原题。源图、题面、框与标签已逐项复核，未用模型输出选样。GQA 的问题由场景图自动生成，每题都能独立问。此处测的是同图查询与对话历史的影响，不可据此推断原生对话中的指代消解。

**首要限制**　去掉虚词和题型模板后，有共享词就猜两问同框，只看题面即可正确区分 94/96 张。这项事后负控在同框组判对 46/48，在分离组判对 48/48。分组主效应混合了词语重复和对象切换。真正有解释力的是分离图同一道题上遮自己与遮另一个框的配对差，再与完整、无视觉、重置历史和携带模型自身回答对照。同框时两种遮挡应逐字一致，此处只检验执行一致性。位置题的真框横坐标本身给出了左右答案，遮挡痕迹也可能提示位置。**须单列颜色题**，所有真框只供独立诊断，不得输入决策或问答模型。框是对象矩形，包含背景，不能代表最小充分证据。这里未跑模型。

## 文件与运行

- `gqa96.zip` 含原始 JPEG（0.jpg 至 95.jpg）与无标签 `index.json`，字段为 `id,sha,qs`。每问只含 `id,q`。映射为 `r8gqa:<官方 questionId>`，前导零原样保留。`gqa96.json` 另含从 0 开始的 `index`。sha 为原始 JPEG 字节 SHA-256。
- `gqa_boxes.json` 每项只含 `index,sha,boxes`，两个框按两问顺序给出。坐标为从左上角起的归一化 `[x/W,y/H,(x+w)/W,(y+h)/H]`。原始矩形右、下边界不计入像素。10/192 个框在二进制浮点反算时会多遮一行或一列，对发生该现象的坐标向内移动一个可表示浮点单位，改变量 <2×10⁻¹⁶，已按实际前两项取整、后两项向上取整逐框反算，与场景图 192/192 完全一致。
- `gqa_refs.local.json`、`public/`、`verified.local.json`、评分及选样代码均只留本机。`score_gqa.score_id(key,text)` 对整条短答做大小写、空白与句末 `.,!?`标准化后精确匹配，返回 0 或 1。不抽取句中词、不映射近义词。`literal_id` 作原始字符串精确匹配对照。前者是本地生成式评分口径，不能直接称为官方排行榜分数。传入完整的 qid 到字符串预测字典 JSON 可汇总题均、两问全对及分题型准确率。

在本目录使用 Python 3、requests、Pillow。

```powershell
python -B verify_gqa.py
python -B score_gqa.py
```

重建请在独立空目录复制本目录的 Python 脚本后按下列顺序执行，避免覆盖现有包。第一步只从 Stanford 读取公开 ZIP 的必要分段，不需账号。若站点更新 ZIP，先核对分段与散列，禁止无校验替换。第二步中断可在已有选择文件上用 `python -B build_gqa.py --resume` 续传。

```powershell
python -B gqa_source.py
python -B build_gqa.py
python -B pack_gqa.py
python -B verify_gqa.py
```

## 选样与验证

1. Stanford 发布的 [GQA 题目与场景图规范](https://cs.stanford.edu/people/dorarad/gqa/download.html)对应 [questions1.2.zip](https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip)、[sceneGraphs.zip](https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip)、[images.zip](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip)。实取 balanced val 132062 题、10696 幅场景图、148854 张照片的归档索引，仅取入选的 96 张原图，共 14732607 字节。每个条目核对 ZIP 原名、长度、CRC32，原图尺寸与场景图一致。对照本机 benchmark_samples/gqa_images 中 398 张图，原始 ID 与解码 RGB 均无完全重复。此检查不能排除语义近重复或模型预训练见过。
2. 确定采用直接 `select → query`，仅一对象，无关系链、过滤、选项或是非判断。问题与长答案标注均须唯一指向同一个场景图对象，颜色短答须为对象属性，左右框须完全在对应半幅且中心横坐标小于 0.35 或大于 0.65。对象面积占图 1%–30%。同图两个短答互异，均不得出现在任一道题面中，包括忽略大小写后的字面子串。此步使用官方标注并按标签配平，不使用任何模型预测。
3. 候选同对象 83 对、异对象且无交叠 603 对。每个左右位置层按固定种子 `gqa-r8-balanced-val-color-left-right-v1` 的 SHA-256 排序选同框图，贪心匹配另一张颜色、位置短答均相同的分离图。按两对象的对数面积差和横向中心距离择近，禁用重复图。两组内先颜色/先位置 × 左/右四个格各 12 张，同一配对的提问顺序相同，最终图序再做固定散列打散。事后从原始标注独立重选，原记录逐项一致。两组每组 14 种颜色，最高频单色仅 7/48。目标面积中位数为同框 4.28%，分离颜色 3.86%、位置 3.77%，未严格匹配形状和名词。适合按图计算双问与干预差，比较组间差异时可按 48 个匹配对重抽样。
4. `verified.local.json` 保存交叉核验、分格计数和 SHA-256。若归档或脚本更新，请先独立校验已有记录再运行任何会写入的步骤。标签、框与题面分离通过字段白名单检查。公开来源的场景图及问题生成过程见 [GQA 官方说明](https://cs.stanford.edu/people/dorarad/gqa/about.html) 与 [Hudson、Manning 原论文](https://arxiv.org/abs/1902.09506)。[官方评估说明](https://cs.stanford.edu/people/dorarad/gqa/evaluate.html)特别指出已在 Visual Genome 训练的特征可能与验证集重合。选择 val 是为了核对对象标注，只作配对诊断，不主张独立测试集泛化。

## 归属

来源为 Drew A. Hudson 与 Christopher D. Manning 发布的 GQA 数据集及 Visual Genome 照片。GQA 下载页提供 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 链接。本地对原题与原图作筛选、重新配对、重排、编号和坐标归一化，未重编码照片或改题。此处不推定照片权利和所有上游材料均可另行公开分发。仅供本地研究，后续分享优先提供来源、选择程序和校验清单。
