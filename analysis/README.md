# 分析代码与结果

各子目录收录相应分析的代码、指标和图表。运行命令默认从 `formal_run_001` 根目录执行；模型拟合的 R 命令以 [拟合目录](fitting_NN/README.md) 为工作目录。

| 目录 | 分析内容 | 主要结果 |
|---|---|---|
| [prerun_analysis](prerun_analysis/README.md) | 预测试训练曲线、投注行为及先验×环境正交测试 | `metrics/`、`figures/` |
| [formal_behav_analysis](formal_behav_analysis/README.md) | 正式训练摘要、冻结测试行为、反转及隐状态解码 | `metrics/`、`figures/` |
| [fitting_NN](fitting_NN/README.md) | M1–M3 Stan 拟合、模型比较和学习率时序 | `data/`、`fits/`、`metrics/`、`figures/` |
| [counterfactoral_lr](counterfactoral_lr/README.md) | 冻结 actor 的反事实单步重放 | `outputs/result/` |
| [dynamic_analysis](dynamic_analysis/README.md) | 反转轨迹比较、证据解码与零空间扰动 | 四阶段源码、results/轻量结果表与来源记录 |

`analysis/__init__.py` 标记 Python 包。正式行为分析中的 `loading.py` 也供反事实分析读取冻结测试数据。

## 2026-12-09 主要结果数据清单

本次按现有分析目录补齐可直接读取的CSV/JSON结果，保留原结果字节和缺失值；行为seed×trial表为从完整原记录生成的新增描述性聚合。未重新拟合、重做扰动或重新绘图。逐文件位置、来源、大小、行数及SHA256见 [result_file_manifest.csv](result_file_manifest.csv)，本次结构和覆盖核验见 [result_release_checks.json](result_release_checks.json)。

| 分析 | 已公开的轻量结果 | 完整复算仍需要 |
|---|---|---|
| 正式投注与反转 | formal_behav_analysis/metrics：网络级指标及seed×trial轨迹 | 全部逐episode行为和隐状态；本次不上传训练/先验专门结果 |
| 正交测试 | prerun_analysis/metrics：6张网格及容量CSV | 原始cell逐episode数据尚未在本地项目找到；汇总不等同原始数据完整 |
| 模型拟合、比较和M3后验 | fitting_NN/metrics及fits/*_final中的摘要CSV | 原始RDS和联合后验样本 |
| episode抽样稳健性 | fitting_NN/validation test：远端已有当前结果，核对一致 | 完整36拟合诊断和完整trajectory_by_draw等缺口仍以验证包README为准 |
| 反事实学习率 | counterfactoral_lr/outputs/result与robustness_20261109 | 原始状态、权重与逐episode反事实大表 |
| RNN与M3轨迹/反转比较 | dynamic_analysis/reversal_model_comparison/results | 联合后验、同episode原始状态及来源验收输入 |
| 单元证据相关 | dynamic_analysis/unit_correlations/results | 原始反馈前状态 |
| 群体解码 | dynamic_analysis/population_decoding/results | 原始状态、划分、方向及交叉拟合缓存 |
| B3_null扰动 | dynamic_analysis/null_perturbation/results | 权重、方向、原始状态及逐状态扰动缓存 |

以上是主要分析的轻量结果发布，不是完整原始数据归档。12月7日/8日新增方向比较依用户确认暂不上传；正交测试独立于正式30网络。训练摘要和单独先验响应依用户选择不纳入。数据在GitHub存在不代表原统计已重新验证；需同时查看诊断、支持域、有效网络数和历史版本限制。
