# NLopt 路径优化

在项目根目录运行 `python -m NLOPT_model.run_nlopt_scene`。
在 `run_nlopt_scene.py` 中设置 `INPUT_JSON` 和 `CONFIG`：

```python
CONFIG = NloptConfig(half_vehicle_width=1.0, curb_safety_margin=0.5)
```

- `half_vehicle_width`：统一半车宽，单位 m，必须大于 0。车道实线的硬净距等于该值。
- `curb_safety_margin`：路沿额外安全余量，单位 m，必须非负。路沿硬净距为两者之和。
- 默认值保持原有路沿 1.5 m 的硬净距；实线默认为 1.0 m。
- `curb_margin=0.001` 仍是求解使用的数值缓冲，不是路沿安全余量，实线也使用它。

车道线通过 `line_style="solid"` 启用硬约束；`dashed` 或未标明类型的车道线保留软惩罚。
绘图中 solid 为连续线、dashed 为虚线，未指定类型的车道线在图例中单独标注。
硬约束检查采样点和完整连接线段，初值搜索、联合恢复、最终净距校验均使用各线自己的距离。
历史诊断字段 `curb_constraints`、`curb_clearance` 等保留名称，但现在也包含实线；
每条距离诊断的 `required_clearance_m` 表示该边界实际要求的硬净距。

窄车道不自动降低净距。车道宽度不足以同时满足两侧要求时返回失败。
净距约束作用于给定边界折线和路径中心线，不包含完整车身转弯扫掠验证。
`curb_repel_distance` 现在是由两个参数计算的只读属性，不再作为构造参数单独设置。

针对性验证：

```bash
python -m pytest -q NLOPT_model/test_ego_station_recovery.py
```

实际求解测试依赖 `nlopt`；扫描脚本还需要 `shapely`。结果写入 `NLOPT_model/outputs/` 的新目录。

## Guide 分叉语义（最小改动）

`rebuild_guide_path_by_nlopt(..., guide_s=..., guide_segments=...)` 支持编辑器的连续语义区间。
仅 `lane_type="split"` 调整明确标记 `line_style="dashed"` 且不是硬边界的车道线软排斥：

- `split_dashed_repel_scale=0.0`：默认取消分叉段内的虚线软惩罚；设置0.2可恢复此前的20%权重，设置1可关闭语义调整。
- `split_transition_m=3.0`：分叉段前后各3m，以三次 smoothstep 平滑过渡至正常权重。
- Guide、斜率、平滑权重和所有实线/路沿硬净距保持原值；未知线型保持原惩罚。
- `in_junction` 暂仅记录，不改变优化。无语义输入保持旧行为。

语义与 `guide_s` 必须使用同一弧长站点坐标，核心接口要求显式传入站点。
运行入口对编辑器导出的81点输入（带对应 `coordinate_system` 标记）使用原始采样站点0..80，
避免折角处重新累加点间弦长造成语义错位。其他带语义的输入必须自行提供 `guide_s`。
`summary.json` 保存语义及每个采样站点的 `dashed_repel_scales`；偏移图以浅紫底标出分叉区间。
当前默认场景是 `scene_editor/20261130_155911_425542/input.json`。

测试：`python -m pytest -q NLOPT_model/test_split_semantics.py NLOPT_model/test_ego_station_recovery.py`。

## 硬净距不足恢复

初始 Guide 与路沿或实线相交时，先搜索可行初值并精修，恢复失败后再尝试零偏移求解。
初始 Guide 未相交但硬净距不足时，先做零偏移求解，失败后再进入恢复。
保持原有局部可行初值搜索、联合搜索、连续优化和最终净距校验；不降低任何安全距离。
正负里程使用原采样网格；所有 Guide 采样点（含首尾）均允许调整，s=0 没有特殊锚点含义。
为兼容现有调用，开关仍叫 `repair_crossings`，设为 False 会关闭这两类恢复。

`repair.trigger` 区分 `initial_crossing` 与 `initial_clearance_violation`。
`repair.baseline.attempted` 记录是否实际运行了零偏移求解。相交场景直接恢复成功时，该字段为 `False`。
恢复不检查自车原点与 Guide 的连接，也不固定首点或自车附近、后方的采样点。
净距仅检查优化后的 Guide 自身及其完整连接线段。
局部搜索失败时，即使只有一条边界初始净距不足，也会尝试现有联合网格搜索。
恢复按每条边界与原始 Guide 全段重叠的线长投票。距 Guide 横向 0.10 m 以内计为中性，某侧至少占 60% 且长达 1 m 时优先向另一侧避让。
只有初始净距不足的硬边界参与候选排序，优先方向不可行时仍可接受另一侧。净距和偏移上限照常验收。
有明确投票方向时，先用现有网格按硬净距连接逐站偏移，优先让路径接近 Guide。搜索和精修结果都检查是否跨过优先侧最近一条原 Guide 未跨过的虚线。
这个初值在诊断中记为 `clearance_grid`。找不到合格结果时，继续用原局部及联合恢复流程。`joint_repair=False` 时只运行局部恢复。
运行脚本逐条打印左右、中性占比和优先方向，`summary.json` 的 `line_side_votes` 保存同一组诊断。
