# 数据生成与审计

从项目根目录执行。V4 生成器输出世界几何、路线、GT、Guide 和模拟感知，审计脚本按 World 分割样本，并记录分布与几何问题。

```bash
python -m Scenario.build_dataset_v4 --worlds 20 --seed 20261023 --perception-config perception_v4.example.json --output-dir outputs/generation
python -m Dataset.audit --input outputs/generation/samples.jsonl --worlds-dir outputs/generation/worlds --output-dir outputs/generation/audit --seed 42
```

审计输出包括 `train.jsonl`、`val.jsonl`、`test.jsonl`、`split_manifest.json`、`summary.json`、`per_sample.csv`、`visibility_by_group.csv` 和 `issues.csv`。划分基于 `world_id`，由种子和划分比例固定。加载各划分的 JSONL 时使用 `split='all'`，以保留 World 归属。

## 位姿和 Guide

V4 位姿依次为 `approach_30`、`approach_20`、`approach_10`、`entry`、`inside_8`、`inside_13` 和 `exit_5`。`inside_13` 位于入口之后 13 m 的 GT 弧长处，达到或越过出口时跳过。每 World 三种转向和三种感知质量最多生成 63 条样本，预览会标记跳过的位姿。旧六个位姿的感知随机编号保持稳定，FOV 补充生成也支持新位姿。

每条路线跨位姿共享一个 `guide_world`。样本只截取该路线并转换到自车坐标系，`reference_line[0]` 可以非零。GT 和模型预测从自车原点起步。元数据记录 `world_fixed_ego_transform_v1` 与 `guide_start_s_m`。该约定保留原世界 Guide 几何及最近顶点裁剪规则，局部横向偏差取决于实际曲线。旧版 `Scenario.build_dataset` 沿用原采样行为。

## 修复旧 V4 Guide

将旧数据复制到独立输出目录并重导出 Guide，保留世界几何、GT 和原感知。审计时使用原划分种子。

```bash
python -m Scenario.reexport_guides --source outputs/v4_world300 --output-dir outputs/v4_world300_fixedguide
python -m Dataset.audit --input outputs/v4_world300_fixedguide/samples.jsonl --worlds-dir outputs/v4_world300_fixedguide/worlds --output-dir outputs/v4_world300_fixedguide/audit --seed 42
python -m Dataset.audit_extended --input outputs/v4_world300_fixedguide/samples.jsonl --worlds-dir outputs/v4_world300_fixedguide/worlds --routes-dir outputs/v4_world300_fixedguide/routes --output-dir outputs/v4_world300_fixedguide/audit_extended
```

重导出会检查非 Guide 字段、根据保存的世界路线重建 Guide 并生成预览。扩展审计检查世界 Guide 一致性及 GT 闭合性。旧 checkpoint 及评估对应其训练时的 Guide 约定，新约定下的对比应使用同约定的数据训练。

## 感知与审计指标

- 停止线和斑马线由矩形观测器单独处理，使用 `box_miss_rate` 和位置、角度、范围参数。矩形观测以完整四角或漏检保存，开放线的 `line_miss_rate`、`curb_miss_rate`、`break_rate` 另行配置。非对称 FOV 边缘处，旧矩形估计器内部使用保守的对称横向范围。
- `visibility_proxy` 和 `two_sided_future_points` 衡量未来 GT 附近的双侧观测支持。附近无关的标线也可能计入，目标车道可见性应结合车道身份另行核对。
- `detected_box_counts` 是检测数量。计算检测率还需要按位姿和 FOV 匹配真值及可观测机会。
- 默认审计只按 `world_id` 隔离，几何相近、同模板的道路可能跨划分。目标车道多边形合法性需要单独的几何校验。
- V4 每 World 每个方向选择一条路线。部分随机种子会遇到不合法的几何，生成后应先审计。单 World 的冒烟样例可能没有验证集或测试集。
