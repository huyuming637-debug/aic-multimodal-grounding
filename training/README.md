# 两阶段 QLoRA 训练

使用独立的 RGBDT500 标注文件 `core_annotations.jsonl` 和 `SelectedFrames/<视频>/color/<帧>.png`。图像尺寸、像素框和归一化框会逐条核对。数据按视频固定划分，两个阶段共用训练视频。推理赛题及其结果不作为数据准备输入。

```bash
python training/prepare.py --annotations /data/train/core_annotations.jsonl \
  --image-root /data/train/SelectedFrames --out /data/prepared
```

使用 Linux、Python 3.12、CUDA 版 PyTorch、ms-swift 4.6.0、Transformers 5.15.1、PEFT、bitsandbytes、Accelerate、qwen-vl-utils 和 Pillow，在单卡训练环境内运行。四位底座取自 [固定模型版本](https://huggingface.co/unsloth/Qwen3.8-27B-unsloth-bnb-4bit/tree/8aa5f05d26b7205477066e1449e0af13f762a299)。原训练使用一张 48 GiB 显卡。

```bash
python training/train.py --stage direct --data /data/prepared \
  --base /models/qwen-bnb4 --out /models/direct --execute
python training/train.py --stage full --data /data/prepared \
  --base /models/qwen-bnb4 --adapter /models/direct/checkpoint-502 \
  --out /models/full --execute
```

省略 `--execute` 可打印实际命令。第一阶段用单图定位训练 8032 条，第二阶段加载第一阶段最终适配器并新建优化器。两阶段各训练一轮，各 502 步，学习率依次为 `5e-5` 和 `1.5e-5`；视觉编码器和对齐层均冻结。推理的 full 权重取第二阶段的 `checkpoint-502`。原模型路线加载独立的 FP8 底座。

第二阶段含 A、D 直接定位各 2812 条、同图上下文定位 2008 条、候选框二选一 400 条。上下文从同图随机取 2–4 条其他表达式；二选一由同图另一个标注物体生成干扰项，每对交换编号生成两条，并渲染整图和局部图。`parameters.json` 保存两个阶段的完整训练参数。
