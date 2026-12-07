# AIC 2026 多模态视觉定位

**第八届全球校园人工智能算法精英大赛 · 算法挑战赛道 · 全国一等奖**

给定同一场景的 RGB、红外、深度图和英文描述，系统定位描述所指的物体、部位或群组，输出原 RGB 图上的归一化矩形框。仓库整理自参赛主线的 R1 源码发布版。[官方赛题](https://www.aicomp.cn/tracks/3688.html)

## 推理流程

```mermaid
flowchart TD
    Q["题面与 RGB、红外、深度图"] --> T{"题目需要热信号？"}
    T -->|是| IR["RGB 与红外独立定位<br/>按需登记候选、放大和比较热信号"]
    T -->|否| R["按题意选择基础模型或微调模型"]
    R --> A["A / D / SceneA<br/>在 RGB 图上生成三路候选"]
    A --> C{"仍有关键分歧？"}
    C -->|是| N["按需补两种尺度<br/>最多九路"]
    C -->|否| S["候选融合、题型专项、同图冲突核对"]
    N --> S
    S --> L["基础模型收尾<br/>验证、修边、评分、Maximin"]
    S --> F["微调模型收尾<br/>按需复核群组与可见关系"]
    IR --> M["按题号合并当前框"]
    L --> M
    F --> M
    M --> D["按需核对指定参照物距离与镜头远近"]
    D --> O["导出 RGB 归一化坐标"]
```

- **RGB 候选**。A 直接定位，D 强调可见边界，SceneA 利用同图其他题面。存在可解决的两路对一路分歧时可先做 A/B 仲裁。按需扩展时，按长边 832、1080 像素等比缩放，各追加三路。
- **原模型后处理**。验证备选框，必要时通过像素对比度修边。Grounding DINO Tiny 为部分左右排序题提供同类候选。Maximin 在空间相容的候选间搜索最大化最小 IoU 的框，主线取补边前的输出。
- **工具辅助复核**。红外分支按候选轮廓内的原始灰度极值比较热信号。群组或关系复核通过叠框、裁图核对成员及空间条件。深度复核分为指定参照物和镜头远近两种。证据不足时保留当前框。

## 快速检查分流

建议使用 Python 3.12。在仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python main.py --stage plan --queries examples/queries.example.json --image-root . --out runs/demo
python -m routing examples/queries.example.json --per-query
```

示例题面及路径是虚构的。分流检查只读取题面，可以直接运行。实际推理时使用自己的查询文件与配准图像，目录结构如下。

```text
data/
├── queries.json
└── Images/
    ├── visible/
    ├── infrared/
    └── depth/
```

查询文件以题目 ID 为键，提供 `visible`、`infrared`、`depth` 和 `query`。图像路径相对于 `--image-root`。输出 ZIP 根目录包含 `submission.json`，在保留原题字段的同时为每题写入 `bbox: [x1, y1, x2, y2]`，坐标在 0 到 1 之间。

## 完整推理

GPU 服务使用 Linux、CUDA 和支持 FP8、LoRA 与 Qwen 工具调用的 vLLM 环境。准备本地 FP8 基座、兼容的 tokenizer 与 `chat_template.jinja`，以及第二阶段 LoRA 适配器。`serve.py` 会核对参赛适配器的权重哈希。启用符合条件的排序补候选时，还需准备对应的 Grounding DINO Tiny 权重，以及带 PyTorch、Transformers 的检测器环境。可通过 `AIC_DINO_PYTHON` 指定该环境的 Python。

以下命令以两张可分别承载模型的 GPU 为例，路径需替换为实际位置。两个服务各占一个终端。

```bash
CUDA_VISIBLE_DEVICES=0 python serve.py old \
  --weights /models/qwen-fp8 --tokenizer /models/qwen-tokenizer

CUDA_VISIBLE_DEVICES=1 python serve.py full \
  --weights /models/qwen-fp8 --tokenizer /models/qwen-tokenizer \
  --adapter /models/competition-adapter

python main.py --queries /data/queries.json --image-root /data --out runs/inference \
  --dino-model-path /models/grounding-dino-tiny --workers 16
```

单卡可依次启动服务并给 `main.py` 指定 `--stage`。所有阶段使用同一 `--out`，服务写入的模型身份清单需供推理入口读取。可以通过 `serve.py --identity-only` 提前生成清单。

| 运行环境 | 依次执行的阶段 |
|---|---|
| 基础模型服务 | `legacy`、`ir` |
| 微调模型服务 | `full`、`review` |
| CPU | `merge` |
| 基础模型服务 | `named`、`camera` |
| CPU | `export` |

输入、模型和代码一致时可以从同一运行目录续跑。替换它们时请使用新的输出目录。

## 训练

两阶段训练使用同一视频划分。第一阶段从 4-bit NF4 底座学习根据 RGB 图和题面输出框。第二阶段加载该适配器，继续训练直接定位、紧框定位、同图语境定位和双候选判别。两阶段都冻结视觉编码器与对齐层，只更新语言侧 LoRA。数据构造、配置和训练命令见 [训练说明](training/README.md)。

## 代码目录

| 目录或入口 | 职责 |
|---|---|
| `main.py`、`serve.py` | 推理编排与本地模型服务 |
| `routing/` | 根据题面分配模型、模态及复核范围 |
| `rgb/` | 三路／九路候选、专项选择与后处理 |
| `modal/` | 红外定位、指定参照物距离与镜头深度复核 |
| `review/` | 群组、可见关系复核以及换框约束 |
| `training/` | 监督样本构造与两阶段 QLoRA |

## 复现范围与第三方声明

仓库提供源码、运行说明和虚构示例。原始比赛数据、逐题预测、内部参考框、模型权重及推理缓存由各自的授权渠道管理。R1 从题面重新分流，与参赛时冻结分工存在差异。已验证分流、断点、归档重放和导出，尚未用这个发布版在 GPU 上从原图全量重推并核对参赛输出。

OpenVLHarness 的代码版本记录在 [OPENVLHARNESS_REVISION.txt](review/OPENVLHARNESS_REVISION.txt)，其授权和依赖声明随 [第三方代码](review/vendor/OpenVLHarness/THIRD_PARTY_LICENSES.md) 保留。
