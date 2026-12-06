# PathGenModel 研究交接

## 当前模型研究

2026-11-28 完成城市左转原型 02 的固定 Guide 三道路拟合。仅训练同一原型的道路横移 −1、0、+1 m 三条样本，最佳训练 ADE 为 0.02341 m，出口道路响应为 0.99580，清空 BEV 后响应为 0。这三条训练输入支持道路条件拟合，独立道路及旧数据保持仍待评估。

下一步冻结这次最佳权重，先测同一原型未训练的道路位移，再单独改变 Guide，分别报告出口响应和轨迹误差。完成后再评估独立原型与旧数据保持。右转原型 07 已多次作为开发验证使用。

- [单原型诊断协议](docs/experiments/urban-single-prototype-fit.md)及[已保存的指标](research_artifacts/urban_single_prototype_fit_20261128/summary.json)。
- [手绘回放与城市 A/B](docs/experiments/handdrawn-replay.md)两组都退化，best 均落在 epoch0。B 组的左转及增道训练出口响应也没有改善。
- [独立城市成对监督](docs/experiments/urban-road-pairs.md)是另一条 1296 样本路线，正式训练待运行。
- [历史 Oracle](docs/experiments/oracle.md)验证 ADE 约 0.1192 m，供理想车道几何条件下的精度参考。

## 权重与结果

| 用途 | 路径或标识 |
| --- | --- |
| 混合基线 epoch90 | checkpoint SHA256 为 `ab1965af887610c8bba23afa631813682d83f14476db1f8d139b5eee0190e23e`。全新克隆恢复至 `outputs/training_road_mixed_guide_aug_v1/best.pt`。 |
| 本机已核验的 epoch90 | `outputs/diagnostic_assets_20261128/outputs/training_road_mixed_guide_aug_v1/best.pt`。本机常规路径的同名文件是 epoch56。 |
| 三道路诊断最佳权重 | `outputs/urban_single_prototype_fit/20261128_left_v1/best.pt`，最佳步 875。该权重保存在实验运行机，Git 中有输入、预测和报告副本。 |
| 半学习率回放与城市 A/B | 候选与失败诊断权重的用途及恢复位置见[迁移指南](README_MIGRATION.md#权重如何使用)。 |

继续研究前核实资产和最新评估。保留已有输出，新实验使用新目录；批量数据生成与完整训练通常由用户运行。

## 场景编辑器与 NLopt

2026-12-06 提交增加了 Guide 分叉语义，NLopt 新增硬净距不足时的路径恢复。最新编辑器默认使用 `scene_editor/` 存档，旧手绘原型仍在 `outputs/scene_editor/`。操作和接口说明见[场景编辑器](docs/scene-editor.md)及 [NLopt](NLOPT_model/README.md)。

[历史研究记录](docs/experiments/research-log.md)保留历次实验、评估和当时的研究判断。换电脑前先阅读[迁移指南](README_MIGRATION.md)。
