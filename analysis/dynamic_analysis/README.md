# 动力学分析方法代码

本目录按四步组织：RNN反事实更新与M3.1拟合后验的反转比较、单元证据相关、群体证据解码、投注读出零空间的证据方向扰动。研究对象为30个冻结的自主奖赏训练GRU16网络，四种第二轮冲突条件。

| 步骤 | 入口 | 主要计算 |
|---|---|---|
| 前提 | [reversal_model_comparison](reversal_model_comparison/README.md) | 同一拟合轨迹上的RNN反事实更新与M3.1后验反转比较 |
| 1 | [unit_correlations](unit_correlations/README.md) | 各单元与反馈前证据的相关及网络异质性 |
| 2 | [population_decoding](population_decoding/README.md) | 跨单元证据解码、解释率增量和反馈更新预测 |
| 3 | [null_perturbation](null_perturbation/README.md) | 在当前投注logit不变时扰动候选证据方向 |

[方法变量和数据布局](METHODS_AND_DATA.md)说明公式、输入、输出和复现边界。`source/`保留原Python包路径及必要导入依赖；`source_manifest.csv`逐文件记录原仓库位置和SHA256。阶段`run.py`只暴露本研究使用的任务。安装`requirements.txt`后，先运行`python tests/test_methods.py`做无数据数值检查。

此仓库发布分析代码与各阶段 `results/` 中的轻量化结果表（2026-12-09补齐）。请另行准备原始状态提取NPZ及其JSON、30个冻结checkpoint、M3.1参数后验和拟合来源文件；完整重算所需的大型输入仍须另行提供；已上传表格可直接查看。原权重和数据缺失时，不能以通过导入测试代替完整结果复现。原提取是conflict_only轨迹，不能视作完整两轮历史；episode0–139用于训练/调参，140–199用于评估，119个反馈转移用于下一决策分析。

运行时从本目录执行各阶段`python <阶段>/run.py <任务>`。先使用`--help`查看任务；详细先后依赖见各阶段README。原分析代码含来源哈希门槛，必须提供与原结果匹配的数据；不能通过修改历史哈希绕过验收。本次提供与现有源码对应的既有结果和来源记录，不包含新增full/parallel方向实验、重复归档、大型缓存或本地打包器。文件级来源与SHA256见 [发布清单](../result_file_manifest.csv)。
