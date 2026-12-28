# Gemma 4 E2B 投影落盘与逐轮合并预填

**只保存原生 BF16 视觉投影和模板必需的编号。** 不存完整视觉 K/V。每次回答重新计算语言前缀，第一轮来自 Q1，第二轮用模型自己的 Q1 回答和 Q2 重新渲染。两轮都单独从主机文件读取，不复用上一轮的 GPU 状态。使用 [Transformers 5.22.1 官方实现](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/models/gemma4/modeling_gemma4.py)。原生 get_image_features 已投影到语言入口，喂给 mm_encoder_outputs 的 image.pooler_output，保留真实占位 ID，让模型构造 PAD 替换、逐层输入嵌入和原生掩码。输出仍经原生 lm_head 与最终软截断。源码 SHA-256 a6d2bf3da6693806d91c29c8da34378565d6f1159cc2a483308228ded411ea55 与 R7 已测版本一致。

## 调用

从准备好 engine4、visual、dialog_io 和原模型依赖的 R8 工作目录，单进程只见一张卡，使用空闲卡。只需子目录下两个执行模块 [projection.py](projection.py)、[project_core.py](project_core.py)。输出目录需为新目录。用 --lo、--hi 指定左闭右开区间，默认取前 24 个测试父文档，每轮最多 24 token。--stem cal12 可用于调试。

```text
python -B -u Projection/projection.py build PJBuildB --hi 24
python -B -u Projection/projection.py read PJReadB --source PJBuildB --hi 24 --repeats 2
python -B -u Projection/projection.py compare PJReadB --source PJBuildB
```

建库需要双问 JSON 和同名 ZIP，先用空提问及固定模板提取视觉投影，不做语言预填，写出 pNNNN.bin 后再跑独立控制。每个文件含 32 B 固定头、每个前置文本和图后桥接 token 各 4 B、N×D×2 B 投影。首图核对实际送入语言模型的图像嵌入。每页两轮均验证原始处理器与重建 token 完全相同，并比较完整视觉前向、原生生成和冷投影回放。若首轮输出分叉，区分原生自己的历史与按投影历史配对的原生回答。

读取进程只取双问 JSON、每页 .bin、模型和固定代码。模型构造前将 vision_config 与 audio_config 关闭，视觉和音频塔以及两种投影模块均未构造。完整权重含多模态参数，加载时报告这些为 UNEXPECTED 是预期现象，缺失语言参数或任何形状冲突均应停止。compare 是离线独立核对，会另外读取建库控制记录，严格检查两端逐词输出和首步 logits 摘要。

## 时间边界

首图完整两轮预热一次。每个 trial 含两份记录。prompt_ms 单独计入 CPU 模板和分词，不进主要时延。每轮在 CUDA 同步并重置峰值后开始计时，先读主机文件，计入解析、张量传输、合并预填和生成，首 token 取出并同步后计 first_ms，完成文本解码并同步后计 total_ms。disk_ms 是主机文件读取时间，没有清理系统页缓存。gpu_first_ms、gpu_total_ms 只扣去这段读取时间，仍含解析、CPU 调度和传输，并非纯核函数耗时。peak 是相对该轮开始前的 CUDA 已分配峰值增量，单位 B，resident 另报。文件与 logits 的哈希在计时外。建库 build_ms 不含原始图片打开和解码、模型加载、诊断和文件哈希；写盘未要求耐久落盘。每个父文档的重复和两轮应成组统计。

## 已做的检查

在本机隔离的 Transformers 5.22.1 和 PyTorch 2.11.0 下运行 [CPU 小型模型控制](cpu_test.py) 与 [合成流程控制](cpu_integration.py)。小模型有视觉编码器、投影、PLE、混合层型与跨层 KV 共享。首次用直接构造后转 BF16 的模型对比按 BF16 加载的模型出现差异。统一两端从同一份本地权重按 BF16 加载后，两个输入长度、各 24 步贪心的首词 logits 摘要和完整 ID 序列完全一致。合成双问测试另用替代的图像预处理与分词接口，移走原 ZIP 和写端 JSON，以两轮两次读取验证输出与原生生成相同。CPU 时间不作服务结果。此处没有执行实际 E2B GPU 前向，真实模板、部署时延和对齐以正式执行记录为准。
