# 城市道路与 Guide 成对监督实验

把固定 Guide 的道路响应实验扩展到既有四臂路口和城市增道生成器，检验监督关系能否改善道路跟随，同时保持旧任务能力。

## 当前已完成

首轮数据：`outputs/urban_road_pairs/20261117_v1/gallery.html`。
训练576条/24族，验证288条/12族，测试432条/12族，共1296条。
路口左/直/右与增道左/直/右六类各占相同数量；每族含接近入口前10m和入口两个姿态。
本轮没有覆盖 inside/exit 姿态、移除车道、任意拓扑或真实道路噪声统计。

数据生成、特征编码和训练入口已验证，正式训练尚未运行。准备该方案的另一台电脑当时缺少
`road_mixed_v2` 的旧train/val，同名混合权重也是旧epoch56；2026-11-28迁移包现在包含精确旧划分
及要求的 epoch90 权重，可按[迁移指南](../../README_MIGRATION.md)恢复。
本次迁移包不含此独立方案的完整391MB新数据；如需要运行，先按下文生成并核对小型manifest中的SHA。
独立目录的一步CPU集成测试仅用于验证接口，不能当作正式训练结果。

此方案与2026-11-25用户执行的手绘原型A/B是两项实验：后者已运行且失败，前者仍是未训练的备选。
当前优先单一城市原型的可拟合性诊断，见RESEARCH_HANDOFF.md，不因恢复文件完成而自动启动本方案长训练。

## 数据和两组对照

道路由已有物理生成器独立建立，连接GT先于感知/Guide确定；不使用手绘坐标。
路口保留四个道路分支、标线、curb、停止线及斑马线；增道使用2→3、2→4或3→4及物理无标线段。
增道导航表示下一动作的车道准备，并非在增道段内完成90度转弯。

对出口道路施加可逆平顺横移，入口自车位置和朝向固定。物理边界、可行道路面、box和GT共同变换；
Guide来自独立的车道端点/连接参数，不随道路横移。每个道路族在训练和验证中成对横移±0.8m。
测试使用-1/0/+1m，包含对幅度的小范围外推；仍共享生成公式，不称规则外道路泛化。
同一物理道路有三种Guide偏差（-0.25/0/+0.25m），感知、GT和导航逐字段不变。
检查Guide末端仍明确指向选定出口车道；歧义生成例会被拒绝并记录。

`clean` 为准确几何；`fragmented` 使用温和、平顺的法向形变、缺口和少量漏检。
新观测按VCS前100/后15/左右100m裁剪，令转弯后出口可见；这不是对人工存档二次裁剪。
所有保留输入均通过32-token无截断、路径弧长采样、物理道路内GT及配对一致性校验。
所有变体/姿态/感知质量按道路参数族整体划分，训练、验证、测试不共享族。

准备两组训练：

| 组别 | 新训练数据的Guide | 道路、GT、感知 |
|---|---|---|
| `paired` | 固定Guide，改变道路时保持不动 | 相同 |
| `guide_follows_road` | Guide随道路共同变换 | 与paired逐字段相同 |

两组从同一个已核对的混合checkpoint初始化，模型和原XY Loss不变；同seed、相同旧/新采样序列与预算。
每批12旧+4新，80步/轮×30轮=2400次更新。为匹配预算，默认不提前停止；保留可选 `early_stop_patience`。
各自按新val ADE改善且旧val ADE≤初始值×1.05选择best，epoch0也保留。
测试集仅在选定权重后评估，不控制epoch或best。两个种子42、43可分别运行，避免仅凭一次结果判断。

## 在有最新旧数据/权重的电脑执行

```bash
# 新电脑若尚无这批数据，先生成；输出目录必须不存在。
python scripts/build_urban_road_pairs.py \
  --output-dir outputs/urban_road_pairs/20261117_v1

python scripts/train_urban_road_pairs.py --check-only

python scripts/train_urban_road_pairs.py --condition paired --seed 42
python scripts/train_urban_road_pairs.py --condition guide_follows_road --seed 42

python scripts/compare_urban_road_pairs.py \
  --paired outputs/training_urban_road_pairs_v1/paired_seed42 \
  --control outputs/training_urban_road_pairs_v1/guide_follows_road_seed42 \
  --output-dir outputs/training_urban_road_pairs_v1/comparison_seed42
```

配置：`configs/urban_road_pairs_v1.json`、`configs/train_urban_road_pairs_v1.json`。
初始化SHA必须为 `ab1965af887610c8bba23afa631813682d83f14476db1f8d139b5eee0190e23e`；
旧数据路径是 `outputs/road_mixed_v2/audit/train.jsonl` 和 `val.jsonl`，运行时还检查与初始化checkpoint中记录的划分哈希一致。
不得把当前电脑的旧epoch56同名文件当成epoch90，也不自动用旧mixed_v1代替缺失的旧数据。
可以在另一台电脑直接运行这组命令，或先同步上述文件再在本机运行。

断点：`--resume outputs/training_urban_road_pairs_v1/paired_seed42/last.pt`；配置、数据指纹和条件必须一致。
CPU需要显式 `--device cpu`；配置要求CUDA时不可用会报错。终端逐轮输出，同时记录TensorBoard：

```bash
tensorboard --logdir outputs/training_urban_road_pairs_v1
```

## 评价与判定

- 全程ADE与分类型/质量/pose ADE。
- 同一固定出口横截面上的道路响应增益：按配对组去均值后回归，理想为1，复制Guide为0。
- 固定道路的Guide变化引起的输出路径差，GT不变，应尽量小。
- 出口横截面可测率、目标出口带误差，以及物理道路面外中心线长度。
- 选中模型的空BEV对照，及旧完整val的路口/分流分组结果。

事前门槛写在配置：新test ADE至少比初始值下降20%，响应0.7–1.3、出口横截面全可测、
中心线出道路案例≤5%、Guide输出变化≤0.2m、旧val整体退化≤5%。这些是诊断选择，不等于车身安全保证。
旧val分组即使整体通过仍可能退化，需分别审阅。

数据拒绝记录见 `rejections.json`：当前首轮57个候选seed因几何合法性或32-token容量被拒绝，48族通过。
这是有意限定的干净、目标明确、观测足够任务，不能据其结果排除受限感知、多车道歧义等模型瓶颈。
只有 paired 相比同预算control在独立族上有稳定收益，才更支持监督关系改动的效果。

## 跨电脑复现

小型manifest/准备报告/预览保存在 `research_artifacts/urban_road_pairs_20261117/`；完整数据约391MB，在outputs内。
用生成脚本重建后，应与小型manifest中的JSONL SHA逐项核对；不一致时不能声称同一份数据。
所有正式训练保存配置、数据和源码指纹，A/B比较脚本核对初始权重、协议、旧池、验证和测试ID。
自动生成器不会改动人工检查集；如后续把人工案例用于训练，需另外保留独立案例评价。

```bash
python -m pytest -q tests/experiments/test_urban_road_pairs.py tests/test_replay.py tests/experiments/test_road_conditioning_experiment.py
```
