# InternVL2-4B / Phi-3 原生加载核查

**可做有条件的原生适配。** [加载器](internvl2_native.py) 直接创建 Transformers 4.57.6 的 `InternVLForConditionalGeneration`、`InternVLVisionConfig` 和 `Phi3Config`，按 [OpenGVLab 的固定修订](https://huggingface.co/OpenGVLab/InternVL2-4B/tree/6eb21ec278fbdb03b751a3d48d8dfc9724e05608) 映射权重。无需生成另一套模型文件。没有使用 AutoModel、trust_remote_code、pickle 或模型目录下的 Python 文件。只支持这一个模型、单图、单轮、每次一个样本、显式传入问题。R5 干预代码另需处理 32 层、32 个 Q 头与 32 个 KV 头、头宽 96。

**已经验证。** 官方 2 个 safetensors 仅通过 HTTP 206 读取完整文件头，未下载权重区。原始头的两个区间为字节 0–54575、0–11591。两个分片共 541 个 BF16 张量，4,146,855,936 个参数，8,293,711,872 字节。原始索引、文件头形状和偏移、映射后 637 个目标键逐一对应，在 meta 设备严格装载通过，无缺项、额外项或形状冲突。meta 模型有一个不随 checkpoint 保存的 RoPE 缓冲，实际加载需在 CPU 上重建，不能留下空张量。

**未验证。** 未连接服务器，未载入真实 4B 参数，未执行原始自定义模型、未测真实问答或 GPU 峰值。结构对应及随机模型前向不能证明两条真实权重路径逐 token 相等。原模型 attention 与 HF 原生 SDPA 的浮点归约可能有差异。只在已核验分片和官方 tokenizer 上继续。如真实分片摘要不同，先确认版本，不能放宽校验或改名冒用。

## 本地使用

只带 `internvl2_native.py` 和 [official](official) 即可。后者包含固定官方配置、分片索引及头部元数据、词表与特殊符号，不含任何模型实现或权重分片。模型目录本身只读取两个预期的 safetensors，校验 [官方大小和完整 SHA-256](official/pins.json) 后才交给 safetensors。权重读取先走 CPU 映射，只有目标器件通过参数指定时才搬运模型。首次校验需实际读取全部权重文件。

```python
import torch
from PIL import Image
import internvl2_native as adapter

tok = adapter.tokenizer()
model = adapter.load(local_checkpoint_directory, device=device, attn="sdpa")
with Image.open(local_image_path) as image, torch.inference_mode():
    batch = adapter.inputs(tok, image, question, max_num=6, device=device)
    out = model.generate(**batch, do_sample=False, max_new_tokens=24,
                         eos_token_id=adapter.END, pad_token_id=32000)
    new_ids = out[0, batch["input_ids"].shape[1]:]
    answer = tok.decode(new_ids, skip_special_tokens=True)
```

这里的 6 是控制开销的示例上限，官方动态分块缺省为 12。实际块数、缩略图数、视觉总位置和原始图像 SHA 都应记录。先保持原生 BF16，先测全量图文能力和拆分误差。不要把运行时四舍五入造成的 KL 归给视觉删除。

## 原生结构与易错点

- [原视觉塔](https://huggingface.co/OpenGVLab/InternVL2-4B/blob/6eb21ec278fbdb03b751a3d48d8dfc9724e05608/modeling_intern_vit.py) 的每个视觉块把 QKV 沿输出维合并。24 层的权重和偏置各拆三份，净增 96 键。保留分类位置、位置表、两个残差缩放及 LayerNorm，视觉层不额外追加末端归一化。对照 [HF 4.57.6 视觉塔与桥接实现](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/internvl/modeling_internvl.py)。
- [视觉接口](https://huggingface.co/OpenGVLab/InternVL2-4B/blob/6eb21ec278fbdb03b751a3d48d8dfc9724e05608/modeling_internvl_chat.py) 取最后层去 CLS，排列用 v2，448 像素分块、14 像素 patch、2×2 合并为每块 256 个图像位置。多块另附一个缩略图，每个位置 ID 为 32013，外侧标签为 32011 和 32012。图像先转 RGB 再按官方卡片动态分块、归一化。原投影器的 0、1、3 对应原生 LayerNorm、两层线性投影，保留中间 GELU。
- [原语言解码器](https://huggingface.co/OpenGVLab/InternVL2-4B/blob/6eb21ec278fbdb03b751a3d48d8dfc9724e05608/modeling_phi3.py) 保持合并的 qkv_proj 和 gate_up_proj，不按视觉塔再拆。原 su 通过 [Phi-3 官方配置](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/phi3/configuration_phi3.py) 转成 longrope。保留 4096/131072 位置范围和长短系数。若改变上下文跨越 4096，不能直接假设跨阈值缓存和整段前向一致。应做额外检查或把试验保持在同一区间。
- [官方使用说明](https://huggingface.co/OpenGVLab/InternVL2-4B) 指定慢分词器。按 [phi3-chat 模板](https://huggingface.co/OpenGVLab/InternVL2-4B/blob/6eb21ec278fbdb03b751a3d48d8dfc9724e05608/conversation.py) 手工生成单图、无历史字符串，使用 `LlamaTokenizer` 和官方 `legacy=False`。不能直接让 tokenizer 自带的 Jinja 模板代替 chat。原 chat 使用结束分隔符 32007，区别于 tokenizer 的 2 及 generation_config 的列表。本机慢版与临时转换的 fast 分词器在 11 条合成问题、5 种分块数量的 55 个组合中均不同。例为单图一块、英文短问，慢版序列长 334，BOS 后有 29871；fast 长 333。未将 fast 用作替代。中文路径下 fast 转换还遇到过词表路径错误，换成相对路径后才做了这项对照。

## 实测范围与复现

[check_mapping.py](check_mapping.py) 使用 CPU 随机缩小模型，2 层 ViT、2 层语言模型、语言头宽 96、词表 32020，实际分辨率、分块和模板不缩减。900×450 人工噪声图分两块加缩略图，768 个视觉位置、总输入 846。独立 PIL/torchvision 归一化与加载器输出相同。按原合并张量、残差与像素重排手算第一块视觉前向，FP32 与原生模型的最大绝对差为 2.61×10⁻⁸。BF16 视觉嵌入手工替换与原生首词 logits 逐元素相同，切在图像占位符后再重送文字时首词最大误差 0；原生生成运行 3 个新 token。位置长度 4096、4097、127 的独立长短频率计算最大误差 0。测试使用随机参数，真实模型还须逐题核对原生版本、输入、完整生成与同批空操作。

2026-12-28 复核所用环境为 Python 3.13、PyTorch 2.11.0+cpu、torchvision 0.26.0、tokenizers 0.22.2、Transformers 4.57.6、huggingface-hub 0.36.0、sentencepiece 0.2.1，另需 NumPy、Pillow、protobuf、safetensors。三份额外发行包单独从 PyPI 官方分发取得，未安装到系统环境。发布包 SHA-256 见下表。

| 官方发行包 | Windows 本次使用的 wheel SHA-256 |
|---|---|
| [transformers 4.57.6](https://pypi.org/project/transformers/4.57.6/) | `4c9e9de11333ddfe5114bc872c9f370509198acf0b87a832a0ab9458e2bd0550` |
| [huggingface-hub 0.36.0](https://pypi.org/project/huggingface-hub/0.36.0/) | `7bcc9ad17d5b3f07b57c78e79d527102d08313caa278a641993acddcb894548d` |
| [sentencepiece 0.2.1](https://pypi.org/project/sentencepiece/0.2.1/) | `10ed3dab2044c47f7a2e7b4969b0c430420cdd45735d78c8f853191fa0e3148b` |

本轮创建的临时依赖已从工作区移至本机 `%TEMP%\codex_phi3_4576_01a2b72d_6eb21ec`。移动前后均按三个发行包 RECORD 核对全部 2,431 个文件，共 57,197,032 字节。按相对 POSIX 路径字典序，每行以路径、制表符、文件 SHA-256 和换行串联，UTF-8 总 SHA-256 为 `cc0332cfd642a6c92f16e24f0e08953c9369744071850aa1ba70a3871b21cd78`。仅为本机复用的临时缓存，不作为待上传资产。以后若系统清理了缓存，请用含上述版本的隔离环境运行。

在该目录下开启独立 PowerShell 会话即可重跑 CPU 检查。

```powershell
$env:PYTHONPATH = Join-Path ([System.IO.Path]::GetTempPath()) 'codex_phi3_4576_01a2b72d_6eb21ec'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
python -B -X utf8 check_mapping.py
```
