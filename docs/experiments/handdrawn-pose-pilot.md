# 手绘原型 × Guide × 位姿：小样本微调

数据已生成，**没有启动训练**。

- 数据：`outputs/handdrawn_pose_pilot/20261112_v1`
- 预览：该目录 `gallery.html`，每类展示原Guide下的-5/0/+5/+10m观测。
- 560条 = 7原型 × 20Guide × 4位姿。
- train 480：01–06；val 80：整个07路口右转，所有Guide/pose均留出。
- 04/05/06分流形态相关，共同归到训练侧；不是把所有行随机拆分。

01位姿已由用户审核；其余六类的位姿观测是推测，尚未人工确认。新增线段仍标紫色，
新增GT点仍标点线；这批用于有明确限制的小样本试验，不代表真实数据。
原始七份存档、140Guide、旧训练数据、模型及评估输出全部保留。

## 开始训练

项目根目录执行：

```bash
conda activate torch310
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python scripts/train_handdrawn_pilot.py \
  --config configs/train_handdrawn_pose_pilot_v1.json
```

要求CUDA可用，否则明确报错，不会静默退回CPU；若确实想用CPU，可额外传 `--device cpu`。

初始化权重：`outputs/training_road_mixed_guide_aug_v1/best.pt`。
本机核对为epoch90、原验证ADE约0.23876m。**这是微调，不是从头训练，也不是旧任务的严格续训。**
模型结构与既有XY PathLoss不改。新训练入口复用其valid_mask能力，
使用每行gt_valid_mask屏蔽超出手绘范围的推测GT：位置项和二阶差分项均不会学习这些点。
其他可信位置及Guide、BEV仍参与训练。GT标签不作为模型输入。

学习率2e-5、batch16、最多40轮、8轮留出ADE不改善早停；num_workers=0，seed42。
输出：`outputs/training_handdrawn_pose_pilot_v1`，非空时拒绝覆盖。

脚本会自动完成：
1. 同一划分上的初始模型评估，包括完整/清空BEV。
2. 微调并保存best.pt、last.pt、history.jsonl。
3. 最后权重与最优留出权重分别评估，保存微调前后comparison.json、comparison.png及预测档案。

基线本身也参与best选择；若微调始终不能改善留出，best.pt会保留epoch0权重。
此时看last_metrics.json和训练集变化，可区分“能拟合但没泛化”与“尚未拟合”。
不要因为best仍是基线就误认为没有进行优化。

## 续训与复评

```bash
python scripts/train_handdrawn_pilot.py \
  --config configs/train_handdrawn_pose_pilot_v1.json \
  --resume outputs/training_handdrawn_pose_pilot_v1/last.pt
```

```bash
python scripts/train_handdrawn_pilot.py \
  --config configs/train_handdrawn_pose_pilot_v1.json \
  --evaluate-only \
  --checkpoint outputs/training_handdrawn_pose_pilot_v1/best.pt
```

这轮优先使用上述专用评估，主指标ADE仅统计手绘覆盖内的可信点，排除起点。
last_valid_point_error_m是最后一个可信站位的误差，不一定等于80m FDE。
常规evaluate.py会把延伸GT也当真值，不宜混用主指标进行比较。

## 怎么判断结果

- train可信ADE下降：说明原型扩展能够被当前模型吸收，不说明新道路泛化成功。
- 完整留出07的ADE下降：仅支持对这一未参与微调的原型有改善。
- 完整/清空BEV、不同位姿/原型分组及叠加图一起看，避免只看总平均。
- 不能只凭ADE下降断言路沿碰撞已解决；本轮没有独立物理道路或真实车身碰撞标注。
- 不要把560变体称为560个独立道路，不能反复调07后仍将它称为未用过的最终测试集。

## 重建数据

```bash
python scripts/build_handdrawn_pose_dataset.py \
  --output-dir outputs/handdrawn_pose_pilot/new_batch
```

默认使用原七例存档与已有140Guide，不修改原文件；新目录必须不存在。
按道路站位移动可见窗口、保留物理/观测短片段终点，不额外XY FOV裁剪。
停止线/斑马线作为完整多边形刚体变换，不当作开放折线延长。
每个原型同pose的20Guide拥有完全相同BEV/GT/nav/可信掩码，原位逐项复现原140Guide输入。
