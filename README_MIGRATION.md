# 在另一台电脑继续研究

## 2026-12-25 最新真实数据与 V1 训练快照

最新快照位于 `research_artifacts/real_reference_20261225/`，沿用分卷和 SHA256 恢复机制。
包含 1675 帧已审核真实参考线数据（train 1071、val 199、test 405），以及本轮扩展姿态合成数据、
初始化权重、最新 V1 权重和同测试集对照结果。不包含原始 PACK、原始回灌日志、视频、环境或临时实验目录。

在仓库根目录恢复：

```bash
python scripts/restore_research_bundle.py --manifest research_artifacts/real_reference_20261225/manifest.json
```

恢复后可核验训练数据分组，不启动训练：

```bash
python -c "import json; from scripts.train_real_reference_pilot import load_real; c=json.load(open('configs/train_real_reference_matrix_expanded.json')); print({k:len(v) for k,v in load_real(c).items()})"
```

最新实验 checkpoint：`outputs/real_reference_matrix_expanded_20261224/best.pt`，step 160。
它是离线研究权重，不是正式部署基线。若重训，复制配置并指定新的 `output_dir`，以免覆盖历史结果。
本快照不代替下方 2026-11-28 的历史实验快照。

2026-11-28 迁移快照包含混合 epoch90 权重、精确旧数据、已认可的城市预览及实际 A/B 结果。当前研究状态见[研究交接](RESEARCH_HANDOFF.md)。

## 新电脑直接执行

建议使用全新克隆，预留至少6GB磁盘用于代码、分卷、恢复暂存和数据。

```bash
git clone https://github.com/YGY10/PathGenModel.git
cd PathGenModel
python scripts/restore_research_bundle.py
```

恢复仅需要Python3.10+标准库，无需先安装PyTorch。迁移包位于
`research_artifacts/continuation_20261128/`，约426MiB、54个≤8MiB分卷，不依赖Git LFS或外部下载链接。
恢复前核验全部分卷、归档及逐文件SHA256；所有内容通过后才安装。
已存在且内容相同的文件会跳过，遇到不同内容则报错并保留原文件。若旧工作区已有同名 epoch56 权重，可将 core 恢复到独立目录：

```bash
mkdir -p outputs/diagnostic_assets_20261128
python scripts/restore_research_bundle.py --root outputs/diagnostic_assets_20261128 --group core
```

使用此方式恢复时，下文的恢复路径需加上 `outputs/diagnostic_assets_20261128/` 前缀。
数据JSONL、checkpoint、配置与原始指纹保持字节一致，不批量替换里面的历史绝对路径。
历史绝对路径是溯源记录；当前命令的相对路径都从仓库根目录解析。

```bash
conda create -n torch310 python=3.10
conda activate torch310
pip install -r requirements_research_20261128.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

torch安装包应与新机器GPU/驱动匹配，CPU可以做恢复与小量推理核验；CUDA不可用时训练入口会明确报错。
本轮核验环境为Python3.10.19、torch2.9.1+cu128、numpy2.2.6、shapely2.1.2、matplotlib3.10.9、pytest9.0.3。
新依赖文件匹配这些数值库版本；TensorBoard是额外可选日志依赖，原机本轮未安装。旧requirements.txt仍保留供历史任务参考。
精确版本还记录在新bundle的manifest，不要把旧Oracle快照里的torch版本当成本轮环境。
独立冷克隆恢复、文件核验与CPU推理复核记录见[MIGRATION_VERIFICATION_20261128.json](MIGRATION_VERIFICATION_20261128.json)。

可选的恢复后完整指纹核验：

```bash
python scripts/restore_research_bundle.py --verify-installed
python -m pytest -q tests/test_research_bundle.py tests/experiments/test_urban_road_response_preview.py tests/experiments/test_urban_road_response_pilot.py tests/test_model.py tests/test_losses.py
```

## 单原型诊断资产

[城市单原型三道路诊断](docs/experiments/urban-single-prototype-fit.md)在本迁移快照打包后完成。输入、配置、预测和小型报告随 Git 保存在 `research_artifacts/urban_single_prototype_fit_20261128/`。该实验的最佳权重位于原运行机的 `outputs/urban_single_prototype_fit/20261128_left_v1/`。

## 权重如何使用

| 恢复路径 | 用途 |
|---|---|
| `outputs/training_road_mixed_guide_aug_v1/best.pt` | 正式比较基线和新诊断初始化，epoch90；旧验证ADE约0.23876m |
| `outputs/training_handdrawn_replay_half_lr_v1/epoch_001.pt` | 历史候选：较保留旧能力，07出口横偏有改善；不是广泛泛化证明 |
| 同目录 `best.pt` | 历史第2轮候选：07 ADE0.2903m，旧整体约+4.8% |
| `outputs/training_urban_road_response_v1_A` 和 `_B` 各自的 `best.pt` | 都是epoch0原模型；没有产生新的更优权重 |
| 上述A/B各自 `last.pt`、`epoch_001.pt` | 失败微调诊断，不能替代正式基线 |
| `outputs/road_conditioning/20261117_v2/*/best.pt` | 四个简化任务权重，只用来证明特定任务下的容量 |

基线SHA256必须为：

```text
ab1965af887610c8bba23afa631813682d83f14476db1f8d139b5eee0190e23e
```

其余权重及数据的原始SHA都在新manifest中。权重保持原始checkpoint，不只导出state_dict；
省略了较无用的旧last及与last同轮的epoch009权重副本，保留各轮指标/预测用于复核。
跨电脑的严格resume可能因绝对路径参与旧split指纹而拒绝；不要放宽校验伪装无缝续训。
当前下一步应从明确的baseline创建新目录开展诊断。

## 文件在哪，如何复核

- 已认可的27例：`outputs/urban_road_response_preview/20261125_v1/gallery.html`。
- 城市A/B精确数据：`outputs/urban_road_response_pilot/20261125_v1/{A_train,B_train,val}.jsonl`。
  A/B各120条训练记录，共用60条val；A真实不同输入40个、B120个，A重复以匹配Guide曝光。
- 实际A/B训练输出：`outputs/training_urban_road_response_v1_A` 和 `_B`。
- 已补训练集响应的结论：`outputs/urban_road_response_pilot/20261125_v1/training_review_with_train/summary.json`。
- 核心图片：同目录 `training_response.png`，可看到训练原型与验证原型的出口响应。
- 简化容量实验：`outputs/road_conditioning/20261117_v2/summary.json`。
- 精确旧回放池及验证/测试：`outputs/road_mixed_v2/audit/`，train51462条、val6291条。
- 用户原始手绘归档：`outputs/scene_editor/`，已直接由Git跟踪，不依赖新归档恢复。

不跑模型，直接从恢复后的预测重新生成A/B分析（必须使用全新输出目录）：

```bash
python scripts/review_urban_road_response_pilot.py \
  --output-dir outputs/urban_road_response_pilot/20261125_v1/review_new_machine
```

该脚本核对训练/验证文件SHA与保存的data_manifest一致；输出训练/验证各自的响应，不能只看验证ADE。
恢复后可重新推理用户的新左转案例：

```bash
python infer.py \
  --checkpoint outputs/training_road_mixed_guide_aug_v1/best.pt \
  --input outputs/scene_editor/20261116_164847_773889/input.json \
  --device cpu
```

该左转案例用户允许两个出口带，重点是避沿与平顺；没有唯一GT，不得根据Guide更近某带就称另一带错误。

## 两个容易混淆的备选/历史分支

另一台电脑提交的[独立城市成对监督方案](docs/experiments/urban-road-pairs.md)由独立物理生成器生成1296条样本，
与已运行的手绘A/B不是同一实验。其源码、配置、小型预览/准备报告已合并保留，正式训练尚未运行。
本包补齐了它当时缺少的epoch90基线与旧train/val，但不含那批完整391MB新生成数据；如改走该方向，
先运行文档中的生成命令并核对小型manifest，再 `python scripts/train_urban_road_pairs.py --check-only`。
当前研究优先级是拟合后的小范围未训练输入检查，不自动启动此备选长训练。

2026-10-25的Oracle/inside13旧快照继续保留在 `research_artifacts/manifest.json`，
历史ADE约0.1192m，验证记录在 `MIGRATION_VERIFICATION.json`。当前任务不需要先恢复它。
如需回看，建议另一个全新克隆运行 `python scripts/restore_research.py`；该脚本主要面向旧快照，
不是本次更新的恢复入口。
