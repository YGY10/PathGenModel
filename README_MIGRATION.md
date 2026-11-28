# 在另一台电脑继续研究

2026-11-28更新。最新结论与实验时间线见 [RESEARCH_HANDOFF.md](RESEARCH_HANDOFF.md)。
本次已同步正确的混合epoch90权重、精确旧数据、已认可的城市预览及实际A/B结果，不再只迁移历史Oracle。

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
已存在且内容相同的文件会跳过；不同内容会报错，保留原文件。尤其不要悄悄用另一台电脑的同名epoch56覆盖epoch90。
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
python -m pytest -q tests/test_research_bundle.py tests/test_urban_road_response_preview.py tests/test_urban_road_response_pilot.py tests/test_model.py tests/test_losses.py
```

## 接下来要研究什么

当前已完成第一步：**复杂城市输入下，同一原型三种道路，训练样本的出口响应可以学到接近1。**
新诊断见[README_URBAN_SINGLE_PROTOTYPE_FIT.md](README_URBAN_SINGLE_PROTOTYPE_FIT.md)，
小型报告/预测/图片在`research_artifacts/urban_single_prototype_fit_20261128/`。
本次迁移core包未修改，不含新诊断权重；权重保留在运行机outputs，源码和小型结果另由Git跟踪。

已经确认：

| 实验 | 实际结论 |
|---|---|
| 固定Guide、两条干净边界 | 同结构/XY Loss可以学会道路响应；独立参数测试ADE0.044–0.103m，响应约1 |
| 手绘城市A/B，14旧+2新回放 | 两组都退化，best均为epoch0；B训练原型的道路响应也未改善 |
| B训练左转/增道 | 第9轮响应仅0.041/0.140，即使训练ADE降低也不能说学会道路跟随 |
| 右转07开发验证 | ADE0.411→A0.528/B0.542，响应0.632→A0.523/B0.532 |
| 城市左转02、固定Guide三条训练输入 | 最佳ADE0.02341m、响应0.99580，清空BEV ADE0.95527m/响应0；仅拟合诊断 |

该诊断已经执行，CPU/seed42，1350步停止，保留原结构/编码/dropout/XY Loss，无旧回放。
完整城市BEV已能拟合这三条，暂不优先做两边界Oracle。
下一步先固定权重，检查同原型未训练的道路位移与Guide扰动，再研究独立原型和旧数据保持。
训练ADE有波动，最后三个检查点达到预设阈值不代表长期优化稳定或跨seed稳定。
不能直接认定“只是数据量不足”或“网络结构一定不行”。用户通常自行运行完整训练，未明确授权时不要启动长任务。

07已多次用于开发，不能当新独立泛化证据。27例审核只认可02左转、07右转、04增道这三类的本批变化；
不代表之前被否定的小开口、直角路口生成器获批，也不代表其他新物理World自动获批。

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

另一台电脑提交的 [README_URBAN_ROAD_PAIRS.md](README_URBAN_ROAD_PAIRS.md) 是独立物理生成器的1296条方案，
与已运行的手绘A/B不是同一实验。其源码、配置、小型预览/准备报告已合并保留，正式训练尚未运行。
本包补齐了它当时缺少的epoch90基线与旧train/val，但不含那批完整391MB新生成数据；如改走该方向，
先运行文档中的生成命令并核对小型manifest，再 `python scripts/train_urban_road_pairs.py --check-only`。
当前研究优先级是拟合后的小范围未训练输入检查，不自动启动此备选长训练。

2026-10-25的Oracle/inside13旧快照继续保留在 `research_artifacts/manifest.json`，
历史ADE约0.1192m，验证记录在 `MIGRATION_VERIFICATION.json`。当前任务不需要先恢复它。
如需回看，建议另一个全新克隆运行 `python scripts/restore_research.py`；该脚本主要面向旧快照，
不是本次更新的恢复入口。

## 新会话可直接粘贴

> 请先读README_MIGRATION.md和RESEARCH_HANDOFF.md，核实2026-11-28迁移包已恢复，
> epoch90基线SHA为ab1965af...0190e23e。当前城市A/B实验失败，B训练左转/增道道路响应也只有0.041/0.140，
> best均epoch0。后续城市单原型三道路诊断已完成，最佳训练ADE0.02341m、响应0.99580；
> 仅三条训练输入，不是城市泛化成功。下一步先检查同原型未训练位移/Guide扰动。
> 简化两边界容量实验成功不代表复杂城市输入已解决；07不是独立新测试。保留已有输出，暂不启动长训练。
