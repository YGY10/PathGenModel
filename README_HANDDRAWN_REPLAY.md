# 旧数据14 + 自定义2：回放微调对照

入口已准备并通过读数据/采样检查，**没有启动训练**。

```bash
conda activate torch310
python scripts/train_handdrawn_pilot.py \
  --config configs/train_handdrawn_replay_v1.json
```

默认CUDA，不可用时明确报错；若明确想用CPU，可加`--device cpu`。
输出：`outputs/training_handdrawn_replay_v1`，非空时拒绝覆盖。
初始化仍是`outputs/training_road_mixed_guide_aug_v1/best.pt`，不从已经退化的微调权重继续。

## 输入与训练量

- 自定义训练：原位01–06共120条；验证：完整07原位20条。
- 旧训练池：`outputs/road_mixed_v2/audit/train.jsonl`，51462条，逐条懒加载，不缓存整个训练池。
- 每个batch精确14旧+2自定义，batch16，旧样本来自整个旧池的随机排列，不直接拼接后全量遍历。
- 固定9轮，每轮30批、480次样本读取；每轮420旧/60自定义，合计3780旧/540自定义抽取。抽取数不是独立样本数。
- 对齐上一轮270次优化更新和实际LR：前6轮2e-5，后3轮1e-5。
- 同一采样源在排列耗尽前不重复；每批索引去重。按seed和epoch确定采样，断点续训可重现。
- 模型结构、XY SmoothL1及二阶差分损失不变。旧GT全有效，自定义原位GT也全有效。
- 没有加入几何约束损失、RL或新的位姿生成，也不重新叠加旧感知/Guide缓存增强。

与仅原位实验相比，本轮同时减少自定义样本的更新占比并加入旧数据回放。
即使有效，也不能把收益单独归因为“回放内容”而排除减少自定义梯度暴露的作用。

## 评估及best选择

自动评估：
- `train`：120条自定义训练原位，不是整个旧训练池。
- `val`：07原位20条。
- `heldout_all_poses`：旧07四pose80条，只用于评估。
- `old_val`：旧验证6291条，包括`by_scene_type`下路口/分流分组。

完整/清空BEV对照仅用于自定义组；旧验证不额外跑空BEV，减少耗时。
旧验证会逐轮评估，所以运行时间主要可能花在评估而不是30步优化上。

保存best的条件：07主val优于当前best，且旧整体ADE不超过初始化基线的1.05倍。
这个5%是实验选型阈值，不是安全保证；只约束旧整体ADE，路口和分流分组仍须分别检查。
基线自己也参与best选择。若没有满足条件的更新，best.pt保持epoch0，
不能因此认为没有训练；last.pt和epoch_001.pt、epoch_009.pt照常保存。
日志中的`[guard rejected]`指旧验证性能超过上述阈值，不是权限审批拒绝。

自动输出baseline/best/last及第1、第9轮的指标、预测文件、`comparison.json`和自定义原位叠加图。
最后会打印`Old validation ADE baseline/best/last`。
初始化参考：自定义train/07约1.0983/0.3799m，旧整体约0.23876m；5%阈值约0.25070m。

## 续训

```bash
python scripts/train_handdrawn_pilot.py \
  --config configs/train_handdrawn_replay_v1.json \
  --resume outputs/training_handdrawn_replay_v1/last.pt
```

重新评估某个已完成checkpoint：

```bash
python scripts/train_handdrawn_pilot.py \
  --config configs/train_handdrawn_replay_v1.json \
  --evaluate-only \
  --checkpoint outputs/training_handdrawn_replay_v1/epoch_009.pt
```

验证记录：`outputs/replay_preparation/20261112_v1/validation.json`。
检查旧train/val和人工train/val无World交集、9轮所有batch14/2、真实batch编码一致/有限值。
只构造过DataLoader和读取张量，没有调用模型forward、backward或optimizer.step。
旧数据/权重/输出均保留。

## 学习率减半对照（2026-11-16）

```bash
python scripts/train_handdrawn_pilot.py \
  --config configs/train_handdrawn_replay_half_lr_v1.json
```

从同一原始混合模型重新初始化，不续训上一轮。仅学习率整体减半：前6轮1e-5，后3轮5e-6。
14旧/2新、9轮270步、seed、数据、模型/Loss及5%旧验证选择阈值全部保持。
输出独立目录`outputs/training_handdrawn_replay_half_lr_v1`，原输出保留。配置已准备，未启动训练。
