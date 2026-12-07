# RGB 推理模块

总入口按题型选定模型后分别调用 `run.py`。原模型和微调模型使用独立的推理目录与模型服务。

| 模块 | 功能 |
|---|---|
| `engine/rgb_generation.py` | 原图三路定位、多尺度候选、第一次 A/B 比较与多路融合。 |
| `engine/fusion_rules.py` | 根据候选间的一致性、目标描述与范围选择融合框。 |
| `engine/SEMIFINAL_V3_2_PLUS_POST_REPAIR_CONFLICT_ONLY.py` | 大小框比较、视觉证据核验、题型专项与同图冲突修复。 |
| `specialist_first.py` | 微调路线先确定专项处理名单，进入专项的题跳过重复的通用证据核验。 |
| `legacy.py`、`post/` | 原模型路线的范围补全及验证、对比度修边、符合条件的 Grounding DINO 检测、候选评分与 Maximin 融合。输出停在补边前。 |

`--queries` 仅决定本路线交付哪些题。`--context` 传入完整任务文件。Scene 提示词使用当前题和至多 20 条同图其他题的文字。同图冲突需要其他题的候选位置，所以此实现还会为所选图的兄弟题生成本次模型的辅助框，最终只导出所属路线的题。恢复断点时校验输入、原图、模型标识及代码身份。

`predictions.json` 保存交付框。`inventory.json` 保存候选及来源，`semantics.json` 保存原分类器的专项类别。候选坐标均为原可见光图上的归一化 `[x1,y1,x2,y2]`。原始生成记录在 `core/fresh_checkpoint.json`，各轮选框记录在同一目录的相应子文件中。
