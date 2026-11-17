# 只用原位的匹配训练量对照

已完成数据准备和07位姿审核，**没有启动训练**。

## 审核结论

报告：`outputs/handdrawn_zero_pose_control/20261112_v1/findings.md`及`pose07_audit.json`。

- 四个位置的可信GT回到同一世界后，最大差约1.2e-13m，没有发现漏变换或站位错配。
- 同一Guide在共同出口横截面的变化最多约1.6mm；Guide目标并没有随pose换到别的道路。
- 07的+5/+10m含车头相对原位-32.55°/-38.18°旋转，保留原GT相对ego初始角度偏差；不是简单平移，也未经动力学验证。
- 候选Guide远端用了切向补全，尽管原scene还有额外长度；本例该部分距已有完整Guide曲线最多约5.8mm，不支持把米级误差主要归因于这个尾部几何偏差。
- 共同感知片段回世界后最大偏差约3.7cm，符合设定的≤5cm平顺拟合误差；停止线/斑马线顶点变换正确、语义未变。未发现感知和GT使用不同变换。
- 可见性/朝向约定仍是推测。数学坐标检查通过不等于真实感知序列已得到验证。

## 数据与控制变量

数据：`outputs/handdrawn_zero_pose_control/20261112_v1/audit`。
直接从上一轮560条提取原位行，保留原JSON行，不重新造线/采样/延伸：

- 120训练：01–06，每类20Guide。
- 20主验证：完整07，每类20Guide。
- 140条独立样本，GT掩码全部有效，无推测GT扩展点。
- 04/05/06相近分流仍共同归训练侧。

为避免训练量减少4倍造成混淆，每个训练原位样本每轮重复4次，共480有效行、batch16、每轮30步。
固定9轮/270步，匹配上一轮实际执行量；学习率前6轮2e-5、后3轮1e-5。
注意旧history的lr是在scheduler.step后记录，第6轮日志虽为1e-5，该轮实际使用2e-5。
本轮显式逐轮LR，不让新验证分数改变学习率；禁用早停以保证9轮。
模型结构、XY PathLoss、初始化checkpoint、seed、优化器和权重衰减沿用旧实验。
重复不会变成新数据，必须仍按120独立训练样本描述。

主val用原位20条选best。另在训练前/结束时复评旧07四pose80条，命名`heldout_all_poses`，不进入训练。
额外保存并评估第1、第9轮，提供和旧实验同训练步数的可比结果。

## 用户执行

```bash
conda activate torch310
python scripts/train_handdrawn_pilot.py \
  --config configs/train_handdrawn_zero_pose_control_v1.json
```

默认CUDA；如明确使用CPU可额外传`--device cpu`。不静默降级。
输出：`outputs/training_handdrawn_zero_pose_control_v1`，原输出不会被覆盖。
预期初始原位train/val ADE约1.0983/0.3799m；少量设备浮点差异正常。
本轮从原始mixed_guide_aug权重开始，不从上一轮微调best继续。

## 看哪些结果

- `epoch_001_metrics.json`、`epoch_009_metrics.json`：固定训练步数的train/val与heldout_all_poses，以及空BEV对照。
- `best_metrics.json`、`last_metrics.json`、`comparison.json`、`comparison.png`。
- `val`是原位07；`heldout_all_poses`是旧07四pose。比较时必须对齐这个范围。
- 旧第1轮原位07 ADE约0.3625m，第9轮约0.7736m；旧四pose平均分别1.1123/1.3810m。

如果原位控制在相同训练量下明显优于多pose实验，支持位姿增广产生干扰；不能进一步只归因于朝向或可见性某一个因素。
如果两者在未训练07上都退化，而训练原型均能拟合，则应优先增加独立道路覆盖并检查模型的几何泛化。
这仍是一个反复用于开发的验证原型，不能称最终独立测试。

重建数据用`scripts/prepare_zero_pose_control.py`，需要旧数据和训练history，现有输出/配置存在时拒绝覆盖；通常无需重建。
