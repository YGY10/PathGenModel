# PathGenModel 研究交接

## 当前模型研究

2026-12-13 [V4 局部路段实验](docs/experiments/urban-road-pairs.md#v4-局部路段实验)完成。seed42 同轮新验证 ADE 和响应均略优于 V1 w002，但第 15 轮起旧任务持续超限。V4 第 14 轮测试 ADE 0.55735 m、响应 0.10044，弱于 V1 第 23 轮。末轮关闭局部分支后增道响应降低、路口几乎不变，旧验证仍退化 6.59%。保留 epoch90 和 V1 w002，建议先验证降低 V1 继承参数学习率、保留局部分支学习率的效果。训练在 `outputs/urban_response_v2_v4/w002/paired_seed42/`，复核在 `outputs/frozen_review/20261213_v4_vs_v1_w002_seed42/`。

2026-12-13 [V2 距离消融](docs/experiments/urban-road-pairs.md#v2-距离消融)完成。w002 在 576 条 clean 增道上保留车后观测，前视从 20 增至 60 m 时响应由 0.050 提升至 0.178，85 m 为 0.183。前视 85 m 时去掉后方观测，响应升至 0.312，但 ADE 从 0.517 升至 0.593 m。优先检验折线裁剪、重采样和局部几何编码的影响，保留 epoch90 与 w002。原始和补充结果在 `outputs/frozen_review/20261213_distance_ablation_v1/`、`outputs/frozen_review/20261213_distance_check_w002/`。

2026-12-13 [V2 小权重对照](docs/experiments/urban-road-pairs.md#v2-小权重对照)完成。seed42 的 w002 第 23 轮测试 ADE 0.52247 m、响应 0.1448、Guide 轨迹差 0.5024 m。旧验证整体退化 4.73%，旧分流退化 30.80%。保留 epoch90 正式基线，w002 作为新任务实验对照。建议暂停调响应权重，优先验证增道入口和路口对前方道路几何的利用，同时单独监控旧分流。结果在 `outputs/urban_response_v2/w002/paired_seed42/`，复核在 `outputs/frozen_review/20261213_urban_response_v2_awc_seed42/`。

2026-12-12 [V2 成对数据 A/C 对照](docs/experiments/urban-road-pairs.md#v2-数据上的-ac-对照)完成。按旧验证整体退化不超过 5% 选模，A 第 25 轮测试 ADE 0.53058 m、响应 0.1230，C 第 7 轮为 0.59027 m、0.0977。两组均未通过响应及 Guide 稳定性门槛。A 旧分流单项仍退化 26.78%。同轮比较，C 的新验证 ADE 和响应在 30 轮中均更好，但第 8 轮起持续超限。保留 epoch90 为正式基线，A 为 V2 对照。建议先在验证集检验较小响应权重（如 0.02），同时单独跟踪旧分流、增道入口和路口，暂缓 D 组。复核在 `outputs/frozen_review/20261212_urban_response_v2_ac_seed42/`。

2026-12-12 [城市成对数据 V2](docs/experiments/urban-road-pairs.md#城市成对数据-v2) 生成和 V1 训练均已完成。C 组 seed42 选中第 7 轮，测试 ADE 下降 14.44%，响应 0.0977，Guide 变化引起的轨迹差 0.7145 m，旧验证退化 4.996%。未通过全部门槛。第 30 轮验证增道响应 0.3713，路口 0.0610，旧验证退化 13.63%。增道入口前和入口处仍明显受 Guide 起点偏差影响。保留 epoch90，暂缓 D 组。建议先在 V2 上补同预算权重 0 的 A 组，区分数据和响应损失的影响。数据在 `outputs/urban_road_pairs/20261212_v2/`，训练结果在 `outputs/urban_response_v2/C/paired_seed42/`，复核在 `outputs/frozen_review/20261212_urban_response_v2_c_seed42/`。

2026-12-12 [分流数据与冻结权重复核](docs/experiments/urban-road-pairs.md#分流复核与后续优先级)发现新数据的训练、验证、测试共 24 个增道族全部是左侧 2→4，旧数据没有该布局。旧分流的 Guide 起点几乎直接给出末端横向偏差，新数据取消了这条关系。保留 epoch90，暂缓加强旧分流监督。优先独立指定布局、检查各划分的布局覆盖，再在重叠布局上比较 Guide 与感知条件。诊断脚本和结果在 `outputs/frozen_review/20261212_transition_audit/`，未重训、未对测试集追加模型评估。

2026-12-12 完成 C 组（响应权重 0.1，V1，seed42）。第 30 轮验证响应 0.2423、新验证 ADE 0.44352 m、旧任务退化 7.70%。旧路口改善 5.9 mm，旧分流退化 28.8 mm。第 12 轮起旧验证持续超出 5% 上限。选中的第 11 轮测试 ADE 0.55859 m、响应 0.07947，均未优于 A 组。三组都未通过全部门槛。最初计划固定 C 的采样与响应权重，单独加强旧分流监督，现因上述数据复核结果暂缓。C 组在 `outputs/urban_response_ab_v1/C/paired_seed42/`，三组复核在 `outputs/frozen_review/20261212_response_abc_seed42/`。

2026-12-12 已完成 V1 固定学习率[成对响应损失实验](docs/experiments/urban-road-pairs.md)，seed42。第 30 轮 A（权重 0）和 B（0.5）的验证响应分别为 0.0769、0.5201，旧验证 ADE 相对 epoch90 分别增加 2.73%、11.93%。B 组增道响应 0.801，路口 0.239，旧任务误差增量约 92% 来自分流。B 的 best.pt 是第 3 轮，last.pt 是第 30 轮，切勿将后者的验证结果归给前者。两组正式测试均未通过。结果在 `outputs/urban_response_ab_v1/`，复核和图表在 `outputs/frozen_review/20261212_response_ab_seed42/`。

2026-11-28 完成城市左转原型 02 的固定 Guide 三道路拟合。仅训练同一原型的道路横移 −1、0、+1 m 三条样本，最佳训练 ADE 为 0.02341 m，出口道路响应为 0.99580，清空 BEV 后响应为 0。这三条训练输入支持道路条件拟合，独立道路及旧数据保持仍待评估。

2026-12-12 已完成冻结评估。本机报告保存在 `outputs/frozen_review/20261212_v1/README.md`。第 875 步在原型 02 的六个插值位移上 ADE 为 0.08071 m，换 19 个 Guide 后 ADE 为 0.09172 m。合成城市验证集 288 条上，epoch90 与第 875 步的出口响应分别为 0.0156 和 0.0130，旧验证集 ADE 分别为 0.23875 和 0.52651 m。继续以 epoch90 为基线。右转原型 07 已多次作为开发验证使用。

2026-12-12 [V1 与 V3 成对训练对照](docs/experiments/urban-road-pairs.md)已完成 paired seed42，均选中第 29/30 轮。测试 ADE 分别为 0.55474 / 0.55649 m，出口响应 0.0541 / 0.0482，中心线越界均为 8/432，旧验证 ADE 为 0.24086 / 0.23837 m。两组均未通过预设标准。关闭 V3 局部 Value 后验证集预测平均变化 2.44 mm。本轮未观察到明确的 V3 优势。V3 从第 22 轮起实际学习率较低，只有单个种子，无法分离架构和优化影响。保留 epoch90 为比较基线。本机旧回放数据已恢复到 `outputs/diagnostic_assets_20261128/` 下。

- [单原型诊断协议](docs/experiments/urban-single-prototype-fit.md)及[已保存的指标](research_artifacts/urban_single_prototype_fit_20261128/summary.json)。
- [手绘回放与城市 A/B](docs/experiments/handdrawn-replay.md)两组都退化，best 均落在 epoch0。B 组的左转及增道训练出口响应也没有改善。
- 城市 V3 与 V1 对照分别在 `outputs/training_urban_road_pairs_v3/paired_seed42/` 和 `outputs/training_urban_road_pairs_v3_v1_control/paired_seed42/`。V3 消融与两组对比在 `outputs/frozen_review/20261212_v3_paired_seed42/` 和 `outputs/frozen_review/20261212_v1_vs_v3_seed42/`。
- [历史 Oracle](docs/experiments/oracle.md)验证 ADE 约 0.1192 m，供理想车道几何条件下的精度参考。

## 真实输入检查（2026-12-07）

一帧已确认直行的实际导出数据通过当前推理入口，26个道路元素全部保留。使用核实的epoch90混合基线，
相对JSON提供的未来里程计轨迹，Guide ADE为0.14222m，预测ADE为0.13367m、FDE为0.06799m。
结果与输入检查记录在 `outputs/custom_inference/20261207_real_frame_180379_v1/`。
这只是单帧试跑：Guide本身已接近轨迹，不能证明道路冲突修复或泛化；该帧无路沿输入。

真实输入适配已完成：`Dataset/matrix_lite.py` 根据核实的导出/协议定义映射 raw 颜色、线型与置信度；
`Dataset/input.py` 共享标准校验，编码仍复用未修改的 `Dataset.dataset`。配置保留来源指纹，无外部运行依赖。
命令入口 `scripts/prepare_real_input.py`，操作说明见[实际道路输入](docs/inference.md#matrix-lite-实际道路输入)。
已转换第三帧至 `outputs/real_inputs/20261207_frame_180379_v1/`：26元素全保留，仅语义属性改变；
两条黄色/16条白色，13条实线/5条虚线，box置信度从默认1改为0.22–0.65。
五帧批量审核在 `outputs/real_inputs/20261207_batch_audit_v1/manifest.json`，另四帧因缺Guide或导航未确认拒绝。
用户已运行标准化输入，CUDA ADE=0.10374m、FDE=0.09383m，较旧接口ADE降低约22.4%。
同CPU复核ADE=0.10376m，CUDA坐标最大差0.000061m，接口收益得到同设备确认。
随后冻结epoch90完成28组Guide扰动/空BEV对照与7组固定Guide道路横移，结果位于
`outputs/real_guide_probe/20261207_frame_180379_v1/`（`review.json`、曲线图、逐例输入/预测、CSV及协议）。
保持Guide起点、前20m平滑达到±1m偏移时，full BEV ADE右偏/左偏为0.439/0.225m，
empty BEV为0.793/0.644m，表明有感知能部分抑制偏移；但整体Guide左移0.25m时预测反向右移0.425m（21–80站均值）。
固定Guide、道路左移0.5m时预测反向右移0.086m。模型有感知响应，但几何响应的方向与稳定性仍不足以支持道路中心跟随解释。
道路横移为无新GT的反事实探针，不据此计算ADE或判断出界；这帧无路沿，结论不外推到碰撞修复。
下一步沿用固定Guide的独立道路成对验证，分开控制Guide起点与远端形状；不因单帧结果直接扩大训练或改架构。
临时实验脚本已删除，原输入、权重及此前结果保持不变。
人工审核pending状态保留，推理就绪不代表可以直接加入训练。
神经网络当前不使用编辑器的Guide分段语义；NLopt对split有单独处理，不能混为已学能力。

## 权重与结果

| 用途 | 路径或标识 |
| --- | --- |
| 混合基线 epoch90 | checkpoint SHA256 为 `ab1965af887610c8bba23afa631813682d83f14476db1f8d139b5eee0190e23e`。全新克隆恢复至 `outputs/training_road_mixed_guide_aug_v1/best.pt`。 |
| 本机当前已核验的 epoch90 | 2026-12-07 实测 `outputs/training_road_mixed_guide_aug_v1/best.pt` 的 SHA 与上行一致，epoch=90。隔离恢复路径仅代表另一台机器当时的资产位置；使用前按 SHA 核实，不根据同名路径判断版本。 |
| 三道路诊断最佳权重 | `outputs/urban_single_prototype_fit/20261128_left_v1/best.pt`，最佳步 875。该权重保存在实验运行机，本机尚未同步；Git 中有输入、预测和报告副本。 |
| 半学习率回放与城市 A/B | 候选与失败诊断权重的用途及恢复位置见[迁移指南](README_MIGRATION.md#权重如何使用)。 |

继续研究前核实资产和最新评估。保留已有输出，新实验使用新目录；批量数据生成与完整训练通常由用户运行。

## 场景编辑器与 NLopt

2026-12-06 提交增加了 Guide 分叉语义，NLopt 新增硬净距不足时的路径恢复。最新编辑器默认使用 `scene_editor/` 存档，旧手绘原型仍在 `outputs/scene_editor/`。操作和接口说明见[场景编辑器](docs/scene-editor.md)及 [NLopt](NLOPT_model/README.md)。

[历史研究记录](docs/experiments/research-log.md)保留历次实验、评估和当时的研究判断。换电脑前先阅读[迁移指南](README_MIGRATION.md)。
