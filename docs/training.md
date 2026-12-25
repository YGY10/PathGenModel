# V1 training

For the matched control/mixed-context experiment with TensorBoard and early
stopping, use the [context training protocol](experiments/context-train.md). The prepared
configs are `configs/train_context_control.json` and
`configs/train_context_mixed.json`; original configs remain valid.

Run from the repository root, with Python, PyTorch and NumPy available:

```bash
python train.py --config configs/train_v1.json
```

For the repaired 300-world dataset (world-fixed guides with nonzero first points):

```bash
python train.py --config configs/train_v1_world300_fixedguide.json
```

This writes to `outputs/training_v1_world300_fixedguide/`. It retains the V1
architecture and loss settings; only data/output paths differ. Train from scratch:
old checkpoints were trained on per-pose reanchored guides. The model accepts a
nonzero guide start while keeping prediction index 0 at the ego origin. Do not
subtract the guide's first point in a custom loader or preprocessing step.

The supplied config uses the existing world-disjoint train/val JSONL files.
The script checks world overlap, duplicate sample IDs and empty splits before
training. It never re-splits data or uses the test set for model selection.
Config paths are relative to the current working directory. Change nested
`model` / `loss` JSON fields to configure architecture and supervision; omitted
fields use their dataclass defaults. Unknown fields fail rather than silently
being ignored. This version uses one CPU or CUDA device and FP32.

Useful overrides:

```bash
python train.py --config configs/train_v1.json --device cuda:0 --batch-size 16 --epochs 100
python train.py --resume outputs/training_v1/last.pt --epochs 200
python train.py --config configs/train_v1.json --output-dir outputs/another_run
```

`device=auto` selects CUDA when available, otherwise CPU. The default is zero
DataLoader workers for portability; increase `--num-workers` if data loading is
slow. Batch size can be lowered for GPU memory limits. Resume restores the saved
config unless `--config` is supplied. Epochs, device, num_workers, output_dir,
TensorBoard settings and early-stop patience may change during resume; other
training changes require a new run.
Load checkpoints created by this script from trusted sources only.

Outputs:

- `config.json`: resolved settings, including complete model/loss configuration.
- `data_manifest.json`: split world IDs, sample counts and SHA256 fingerprints.
- `history.jsonl`: per-epoch train/val losses, raw and weighted loss terms,
  ADE/FDE, distance-range ADE, guide baseline and per-navigation model ADE/FDE.
- `last.pt`: latest completed epoch, optimizer, scheduler and RNG states.
- `best.pt`: checkpoint with lowest validation ADE.

ADE excludes the fixed origin; FDE measures the final point. The distance
groups correspond to GT indices 1–20, 21–40 and 41–80 at the current 1 m
sampling. All distance metrics are in metres. Scheduler and optional early
stopping monitor validation ADE. A training interruption can be resumed from
the latest completed epoch; partially completed epochs are not saved. An
existing run is protected against accidental fresh-run overwrites.

Random seeds and shuffle RNG states are saved. CPU resume consistency is tested;
GPU runs may still differ due to nondeterministic kernels. Compare validation
ADE with guide_ADE and inspect FDE alongside it; lower loss alone does not prove
that the model uses BEV. Do not tune hyperparameters against the held-out test set.

An existing environment in this workspace can also be used directly:

```bash
/home/ygy/miniconda3/envs/toybev/bin/python train.py --config configs/train_v1.json
```


## 去 Guide 捷径的 V1 对照（2026-12-24）

旧增减道数据的起点偏差固定为末端偏差的 0.65 倍。新生成的世界用独立的起点和终点偏差，保留固定世界 Guide、同一目标车道和原 GT。旧 JSONL 不改写：实验配置在 ReplayDataset 读取旧增减道数据时依据记录的地图参数和自车位姿重建 Guide，不读取 GT 或感知决定偏差。同一 world 的所有帧和感知质量共用偏差。

先运行干净感知的独立道路族试验：

```bash
python -m scripts.build_urban_road_pairs --config configs/urban_road_pairs_debiased.json --output-dir outputs/urban_road_pairs/20261224_debiased
python -m scripts.train_urban_road_pairs --config configs/train_urban_response_debiased.json --check-only
python -m scripts.train_urban_road_pairs --config configs/train_urban_response_debiased.json
```

V1 结构、epoch90 初始化不变；每批 4 旧 / 12 成对新数据。旧验证的 5% 阈值仅记录，不阻止选模。新验证优先比较出口命中且全线感知净距通过的比例、穿线比例、对道路变化的响应、Guide 扰动稳定性，最后才以 ADE 决胜。净距为有限感知线段距离（路沿 1.50 m、实线 1.00 m）；不是车身包络或闭环安全认证。记录曲率和原始/去捷径旧监控样本的 ADE。独立测试仅在验证选定后执行；旧历史协议仍可复现。新实验是小预算 pilot，不代表量产权重已选定，更不等同于真实回灌验证。

### 路口姿态与响应监督消融

`configs/train_urban_response_balanced.json`：每批六类各一对（相同旧样本和总预算）。
`configs/train_urban_response_region_balanced.json`：同采样，成对GT位移 >0.25m 的站点占响应损失75%，其余25%保持稳定；两区域各自按有效站点归一化，仅在训练loss使用标签。
`configs/train_urban_response_v4_region_balanced.json`：同区域监督，只换已有 V4 结构。
`configs/urban_road_pairs_expanded_poses.json` / `configs/train_urban_response_expanded_poses.json`：补路口内25/55/85%与出口后5m，沿出口方向在ego前方开始局部道路干预（同一帧成对比较，不是序列训练）；原早期姿态保留。

### 真实参考线适配（离线诊断）

```bash
python -m scripts.train_real_reference_pilot --config configs/train_real_reference_pilot.json
python -m scripts.train_real_reference_pilot --config configs/train_real_reference_clearance_pilot.json
```

两组严格按录制分割，训练只用校验过的同周期 NLopt 参考线，使用有效长度 mask；不以自车实际驾驶轨迹为真值、不改原始数据。净距loss是有限线段的可微站点/中点近似，低于安全距离才产生惩罚。最终评价使用完整折线的最小净距与实际穿线；通过训练 loss 不等于保证安全。当前数据只有极少独立左转，禁止把本次留出集当作重复调参依据。
