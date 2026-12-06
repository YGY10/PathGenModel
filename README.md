# PathGenModel

使用自车坐标系下的 BEV 折线、粗 Guide 和导航意图，预测未来 80 m 的路径，共 81 个采样点。项目包含数据生成与审计、模型训练与推理、BEV 场景编辑器，以及独立的 NLopt 路径优化工具。

## 使用入口

在项目根目录运行命令。Python 依赖见 `requirements.txt`，续研环境的版本见迁移指南。

| 任务 | 入口 | 文档 |
| --- | --- | --- |
| 生成与审计数据 | `python -m Scenario.build_dataset_v4`、`python -m Dataset.audit` | [数据指南](docs/data.md) |
| 训练 | `python train.py --config configs/train_v1.json` | [训练指南](docs/training.md) |
| 评估 | `python evaluate.py --help` | [评估指南](docs/evaluation.md) |
| 自定义输入推理 | `python infer.py --help` | [推理指南](docs/inference.md) |
| 绘制与导出场景 | `python scene_editor.py --open` | [场景编辑器](docs/scene-editor.md) |
| NLopt 路径优化 | `python -m NLOPT_model.run_nlopt_scene` | [NLopt](NLOPT_model/README.md) |

## 研究与维护

- [研究交接](RESEARCH_HANDOFF.md)记录当前结论、下一步和模型权重用途。
- [迁移指南](README_MIGRATION.md)说明如何校验和恢复训练数据与 checkpoint。
- [实验索引](docs/experiments/README.md)收录实验协议、复现命令及历史记录。
- [测试指南](docs/testing.md)提供核心回归、实验回归、编辑器和 NLopt 的运行命令。

`World/` 和 `Scenario/` 负责道路、路线及样本生成，`Dataset/` 负责审计和编码，`Model/` 定义模型与损失。专项实验入口在 `scripts/`，评估与诊断子命令位于 `scripts/diagnostics/`。配置在 `configs/`。

`outputs/` 存放本地实验输出，`research_artifacts/` 存放可迁移研究证据与分卷。当前编辑器存档在 `scene_editor/`，历史手绘原型存档在 `outputs/scene_editor/`。
