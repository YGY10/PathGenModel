# Project continuity

开始研究前阅读 `RESEARCH_HANDOFF.md`；换电脑时先阅读 `README_MIGRATION.md`。
固定Guide、城市左转02三道路拟合诊断已完成：训练ADE0.02341m、出口响应0.99580，空BEV响应0；仅三条训练输入，非泛化证明。下一步先检查同原型未训练的道路位移/Guide扰动，再讨论跨原型与旧数据保持。详见README_URBAN_SINGLE_PROTOTYPE_FIT.md与交接。
历史 Oracle 验证 ADE 约0.1192m仅保留作精度参考；最新失败A/B与权重用途见交接记录。
先核实文件和最新评估，再执行后续工作。已有输出保留，新实验使用新目录。
用户通常自行运行完整数据生成和训练；仅在明确要求执行时启动这些长任务。

## CodeGraph

若仓库根目录存在 `.codegraph/`，定位和理解代码时先用 CodeGraph，再用 rg/文件读取。
若没有该目录，跳过 CodeGraph，不自动建立索引。
