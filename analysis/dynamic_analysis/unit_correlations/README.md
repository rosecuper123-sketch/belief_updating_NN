> 2026-12-09：已补齐 `results/` 下对应版本的 CSV 结果与必要 JSON 来源记录；未上传图像、完整后验抽样及大型状态缓存。文件清单见 [发布清单](../../result_file_manifest.csv)。

# 1．单元激活与历史证据相关

保留最初单元分析及后续特异性核查，不只呈现最优单元。每个网络、条件、单元分别计算反馈前h_j与C或E的Pearson相关；原始相关与逐trial跨episode去均值相关分别报告。固定窗口前120和前60 trial；训练集选择候选、评估集核验，不能在评估集重新挑最高单元。

`python unit_correlations/run.py --help`显示任务。准备提取数据后按顺序运行`correlations`、`log_evidence`、`heterogeneity`、`unit_gap`、`sorted_bars`。从包根调用，例如：

```text
python unit_correlations/run.py correlations
python unit_correlations/run.py log_evidence
python unit_correlations/run.py heterogeneity
python unit_correlations/run.py unit_gap
python unit_correlations/run.py sorted_bars
```

`results/`保留全单元相关表、候选核验、E/C比较、最优单元与其余单元差距。完整排序图册不上传，代码保留。排序只是展示，不能据此认定特异单元。

重点解释：不同单元或网络正负相关可能来自坐标方向和混合表征；相关广泛分布且最优单元优势较小，是开展群体解码的动机，不足以证明所有单元功能相同。E去同trial均值后与C正比例等价，两种相关不是独立的重复验证。结果不得只用平均最高相关掩盖网络异质性。
