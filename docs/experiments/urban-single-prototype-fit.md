# 城市单原型三道路拟合诊断

目的：固定同一 Guide/nav，城市 BEV 与 GT 随道路变化，检查现有模型能否学会训练样本中的道路响应。
这是允许过拟合的容量/优化诊断，没有独立验证集，不报告泛化 ADE。

## 输入与控制

使用已审核城市配对 B_train 中的原型02、原始 Guide01，仅取道路 -1/0/+1m 三条。
保留每条完整的10个观测元素及原缺口、质量、语义，不新增 FOV 裁剪，不增加 token。
三条样本的 Guide/nav/同世界出口横截面完全相同，GT 全部81点有效。
道路变化是已审核观测/意图GT的形变假设，没有完整物理道路面。

初始化必须为混合 epoch90，SHA `ab1965af887610c8bba23afa631813682d83f14476db1f8d139b5eee0190e23e`。
继承原模型配置（含dropout0.1）和原XY PathLoss，不修改模型、编码、Loss源码。
不使用旧回放、其他原型、新Guide、旧val guard或独立val；全批3条，每步三条各曝光一次。
AdamW、LR前1000步1e-4/之后3e-5、weight decay0.01、clip1，最多2000步，seed42。
这些优化条件与历史A/B不同，不能把改善单独归因于去掉回放。

每25步eval模式检查训练ADE和出口响应；预算最后一步也检查。
成功条件事前写入配置：ADE≤0.05m、出口横偏MAE≤0.1m、响应0.8–1.2、三条出口全部可测。
连续3次检查通过才提前终止；否则执行完整预算。
`best.pt`按最低训练ADE保存，包括epoch0，`last.pt`保留实际终止步。
checkpoint中的epoch字段表示optimizer step，不能与旧训练epoch比较。

## 资产与运行

本机旧同名权重为epoch56，故将迁移core恢复到独立目录，保留所有旧输出：

```bash
mkdir -p outputs/diagnostic_assets_20261128
python scripts/restore_research_bundle.py --root outputs/diagnostic_assets_20261128 --group core
python scripts/run_urban_single_prototype_fit.py --check-only
python scripts/run_urban_single_prototype_fit.py
```

默认配置 `configs/urban_single_prototype_fit_v1.json` 明确选择CPU，不静默替换CUDA。
源B_train和初始化权重SHA均强制核验；编码后再次检查Guide/nav相同、BEV三条不同、无token截断。
恢复可重复执行相同文件；不同目标不会覆盖。训练输出目录必须全新，不自动续训或覆盖。
新实验应复制配置，改变output_dir；更换device/seed/学习率也作为新实验留档。

输出 `outputs/urban_single_prototype_fit/20261128_left_v1/`：

- `summary.json`：baseline/best/last/最佳权重空BEV指标及是否通过。
- `comparison.png`：三条道路分别展示完整路径与出口放大。
- `response.png`：相同世界横截面上的GT/预测横坐标，缺少或多次相交不算有效出口。
- `history.jsonl`：实际更新步、使用LR、loss、训练ADE、道路响应及覆盖率。
- `history.png`：训练ADE及响应随更新步变化；低ADE检查点之间仍存在波动。
- `predictions.npz`：带样本ID的baseline/best/last/empty BEV预测。
- `provenance.json`、`config.json`、`fit.jsonl`：精确输入、权重/源码SHA与实际运行库版本。

## 如何解释

若通过：现结构/编码/XY监督至少能拟合这三个复杂城市输入，后续再检查更多Guide、独立道路布局及旧数据保持。
空BEV若丢失道路响应，支持该三样本拟合确实依赖BEV差异，但不证明具备通用几何算法。
若未通过：只说明当前优化预算下未拟合；下一步才考虑目标两边界Oracle对照，不能直接断言结构无能力。
单seed、三条同源样本不证明跨原型/pose泛化、不证明物理安全，也不证明全数据ADE能达到0.05m。

## 2026-11-28 实际结果

已在CPU执行，seed42，实际1350步约49秒；最后1300/1325/1350三次检查达到预设条件。
最佳训练ADE位于875步，严格重载best.pt重推三条输入，与保存预测最大坐标差0。

| 指标 | epoch90基线 | 最佳训练ADE权重 | 最后1350步 | 最佳权重空BEV |
|---|---:|---:|---:|---:|
| ADE / m | 1.796777 | 0.023412 | 0.047672 | 0.955271 |
| 出口横偏MAE / m | 1.791813 | 0.015901 | 0.055513 | 1.021226 |
| 出口道路响应 | 0.061120 | 0.995802 | 1.030506 | 0 |
| 出口可测比例 | 100% | 100% | 100% | 100% |

最佳三条各自ADE为0.029002/0.018923/0.022311m（道路-1/0/+1m）。
完整BEV可拟合该任务，空BEV不能区分三道路；可能是对三个输入的记忆，不能据此声称学会通用道路几何。
降低LR、增加新数据曝光、去掉回放共同改变，尚未分离各因素的因果作用。
波动仍存在，不把连续三次过门槛写成长期收敛稳定。未评旧val，不替代正式基线。
本轮环境Python3.10.21/torch2.13.0+cu132（CUDA不可用）/numpy1.26.4，区别于历史GPU环境，详见provenance。

小型结果副本位于 `research_artifacts/urban_single_prototype_fit_20261128/`。
完整权重位于outputs新目录，本轮未改历史迁移包、未提交或推送Git。
