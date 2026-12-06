# 测试

从项目根目录运行。测试使用各自的小型输入或临时目录，手绘几何回归有少量用例读取已跟踪的原始场景。

```bash
# 常用回归：数据、编码、训练、评估、场景编辑器及迁移
python -m pytest -q tests --ignore=tests/experiments

# 实验协议与专项诊断回归
python -m pytest -q tests/experiments

# NLopt（实际求解用例依赖 nlopt）
python -m pytest -q NLOPT_model

# 全部 Python 测试
python -m pytest -q
```

编辑器前端单测使用 Node.js。

```bash
node tests/editor/test_guide_semantics.cjs
node tests/editor/test_scene_editor_geometry.cjs
node tests/editor/test_scene_editor_measurement.cjs
```

可选浏览器冒烟测试见[场景编辑器](scene-editor.md#验证)。
