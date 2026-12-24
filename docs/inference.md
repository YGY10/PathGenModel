# 自定义输入推理

支持通过[BEV 场景编辑器](scene-editor.md)绘制道路、编辑语义属性和导航，再导出JSON。启动：`python scene_editor.py --open`。

从项目根目录运行。示例路径适用于全新克隆恢复的混合 epoch90 权重。本机若做过隔离恢复，按[研究交接](../RESEARCH_HANDOFF.md#权重与结果)替换 checkpoint 路径。

```bash
python infer.py \
  --checkpoint outputs/training_road_mixed_guide_aug_v1/best.pt \
  --input examples/custom_input.json
```

输出在新的 `outputs/custom_inference/<时间>/`：

- `prediction.json`：81 个预测点、相对 Guide 的残差、输入/保留元素数量和权重/输入 SHA256；有 GT 时附预测与 Guide 的 ADE/FDE 及 ADE 增益。
- `prediction.png`：实际编码后进入模型的 BEV、Guide、Prediction；提供 GT 时也绘制 GT。
- `input.json`：本次使用的输入，便于复现。

也可指定 `--device cpu`、`--output-dir outputs/my_custom_case`。输出目录必须尚不存在。
脚本仅做推理，不修改 checkpoint、训练数据或原始输入。

## 修改示例 JSON

坐标单位为米，采用统一的自车坐标系：原点为自车当前位置，**x 向前，y 向左**。
例如 `[20, -3]` 表示前方 20 m、右侧 3 m。图片横轴取 `-y`，纵轴取 `x`。
输入中不应包含世界坐标、像素坐标或未经转换的其它坐标系。

| 字段 | 格式 |
| --- | --- |
| `guide`（或 `reference_line`） | 81 个 `[x,y]`，通常按前方路径每 1 m 一个点，共 80 m |
| `navigation`（或 `nav`） | `straight` / `left` / `right` |
| `lane_markings` | 车道标线对象列表 |
| `road_boundaries` | 路沿/道路边界对象列表 |
| `stop_lines` | 停止线矩形或多边形对象列表 |
| `crosswalks` | 斑马线覆盖区域的矩形或多边形对象列表 |
| `gt_path`（可选） | 81 个 GT 点，仅用于画图和计算排除起点的 ADE、末点 FDE，不作为模型输入 |

四类道路元素均可省略或设为 `[]`，包括完全空的 BEV。
每个对象用 `points` 给出按几何连接顺序排列的点；不是将所有元素的点混为一组：

```json
{"points": [[0, 1.75], [30, 1.75], [80, 1.75]],
 "color": "white", "line_style": "dashed", "confidence": 1.0}
```

可选属性：`confidence` 为 0–1（默认 1）、`color` 为 `white` / `yellow`、
`line_style` 为 `solid` / `dashed`。缺省颜色或线型对应编码中的未知属性。
开放折线至少两个点；停止线/斑马线按训练表示使用闭合多边形，至少三个不同顶点，
通常填写矩形四个角，沿周长顺序排列。**停止线不能直接只填两个端点**，应提供实际宽度的矩形。
所有点和 Guide 必须位于同一坐标系；Guide 起点允许偏离原点，模型预测起点固定为 `[0,0]`。

Guide 若只有少量折点，可以加 `--resample-guide`：按弧长取前 80 m、每 1 m 一个点。
折线总长不足 80 m 时会报错，不自动拉伸或外推。默认不重新采样已给定的 81 点 Guide。

编码完全复用 `Dataset.dataset.encode_sample`：按 checkpoint 配置限制容量，
常见为最多 32 个元素，每个重采样成 32 点。超限时沿用训练的筛选规则：
停止线/斑马线优先占位，再按距离保留开放折线。脚本报告实际保留数量，图片显示实际编码输入。

## 使用现有数据直接试跑

```bash
python infer.py \
  --checkpoint outputs/training_road_mixed_guide_aug_v1/best.pt \
  --input outputs/v4_world300_inside13/audit/val.jsonl \
  --index 0
```

`--index` 从 0 开始。这个方式会同时绘制 GT，便于与自定义输入比较。
checkpoint 为参数，因此也能换成 control 或 Oracle 模型。一般场景建议先用 mixed/control；
Oracle 模型训练时仅见过筛选出的理想入口/目标出口边界，其在任意道路元素输入下的结果
不能代表相同的精度条件。随意输入可以检验运行及响应，定量精度仍需有 GT 的合理场景。

## matrix-lite 实际道路输入

先用独立适配器将 `matrix-lite/pathgen-sample-v1` 转成模型标准输入，再运行同一个 `infer.py`。
转换不加载权重、不启动训练或推理；原始 JSON 保持只读。示例：

```bash
python scripts/prepare_real_input.py \
  --input /home/yihang/pathmodel_data/PNC_20261204-095017_276_56_frame_180379/sample.json \
  --output-dir outputs/real_inputs/frame_180379_new

python infer.py \
  --checkpoint outputs/training_road_mixed_guide_aug_v1/best.pt \
  --input outputs/real_inputs/frame_180379_new/input.json \
  --device auto
```

`--device auto` 在 CUDA 可用时使用 GPU，否则使用 CPU。转换目录必须是新目录。
2026-12-07 本机已生成 `outputs/real_inputs/20261207_frame_180379_v1/input.json`，可直接用于第二条命令。
为保证与旧结果可比，先使用同一混合 epoch90 权重，勿换成三道路拟合权重。

适配器复用 `Dataset.input` 的标准输入校验及现有 `Dataset.dataset` 编码：

- 校验坐标声明为 anchor ego，x 向前、y 向左、单位米；未知坐标需先在导出端转换。
- 保留已对齐的感知点、断裂、点序、Guide、可选 GT；不裁剪视野、拉长感知或用 GT 补 Guide。
  导出中的 `source_geometry` 是可能尚未对齐的诊断副本，不带入标准输入。
- 映射有定义的颜色及实/虚线属性。双实线等降为模型支持的粗类别并记录信息损失；
  单双混合线、未支持颜色/特殊线型保留未知，不猜成实线。
- 依据导出源定义，将车道线/路沿的 raw confidence 按 0–1 使用，停止线/斑马线按 0–100 除以 100。
  原始分数优先；例如 box 的 raw score=1 应为 0.01，即使旧导出器误填 confidence=1，也会修正并记录。
  缺失置信度使用配置明确的默认值并报告，越界值报错。
- 导航未确认、Guide 缺失或格式错误会拒绝。单文件可以显式 `--navigation left/right/straight` 覆盖已核实的导航；
  批量模式不允许统一覆盖导航。推理通过不代表训练审核通过，保留源端质量和人工审核状态。

映射依据与源代码指纹保存在 `configs/matrix_lite_input_v1.json`，运行时不依赖外部导出工程。
今后导出协议变更时应核实新规则并建立新配置，不凭分数大小猜测量纲。

每帧保存 `input.json`、`model_input.npz` 和 `report.json`。NPZ 为六个实际输入张量，不包含 GT；
推理仍从 JSON 按 checkpoint 的容量编码。报告列出源文件/配置/转换结果指纹、语义变化、未知属性、
置信度范围、保留与丢弃的对象 ID、Guide/GT 长度和特征形状。默认容量 32×32，
用 `--max-lines` / `--max-points` 与非默认 checkpoint 配置对齐；不改变原始 JSON 对象数量。

批量检查目录下的 `sample.json`：

```bash
python scripts/prepare_real_input.py \
  --input /home/yihang/pathmodel_data \
  --output-dir outputs/real_inputs/batch_new
```

根目录的 `manifest.json` 区分 ready/rejected；子目录保留源目录结构。拒绝的帧仅有报告，
不会生成可推理输入。2026-12-07 本机五帧中，一帧通过、两帧缺 Guide、两帧导航未确认。

当前直行帧原始接口的对照结果在 `outputs/custom_inference/20261207_real_frame_180379_v1/`，
预测 ADE 0.13367 m，Guide ADE 0.14222 m。新输入只补齐语义，是否改善须由相同权重的推理验证；
单帧 Guide 本已接近里程计轨迹，且无路沿，不能据此证明避障或路沿冲突修复能力。
