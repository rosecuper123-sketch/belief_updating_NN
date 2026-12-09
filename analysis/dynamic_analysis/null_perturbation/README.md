> 2026-12-09：已补齐 `results/` 下对应版本的 CSV 结果与必要 JSON 来源记录；未上传图像、完整后验抽样及大型状态缓存。文件清单见 [发布清单](../../result_file_manifest.csv)。

# 3．证据方向在投注logit零空间中的扰动

仅纳入旧B3_null候选及对应零空间对照，排除full/parallel四方向与M3.1理论后验。30网络×四条件×60条评估轨迹，119个反馈前状态；每时点从自然状态独立分支，不累积扰动。

令a为actor权重、w为候选证据方向在a零空间的投影，u=w/||w||。δh=dose×SD_train(s)/||w||×u，使候选读数改变指定SD且aᵀδh≈0。正向提高旧证据读数，不是按结果符号翻转方向。对照含20个随机读出零空间方向和20个同时与u正交的零空间方向，匹配隐藏L2位移。

固定自然action，保持反馈和reward等输入逻辑一致，分别计算win/loss下一logit。当前logit不变；D采用未扰动基线，与原程序计算等价。负δD表示相对更新优势向先验不一致反馈移动，不等于已经触发整个行为轨迹提前反转。

运行顺序：

```text
python null_perturbation/run.py causal
python null_perturbation/run.py causal_pairs
python null_perturbation/run.py large_dose
python null_perturbation/run.py natural_scale
python null_perturbation/run.py summarize_large_dose
```

原小剂量±.5/±1；较大剂量为±1、±1.5、±2、±4、±8、±16，不改变原方向。`causal`保存单状态响应、控制方向、支持掩码和梯度，`causal_pairs`仅调用原汇总模块的相关函数，避免执行其无关分析；`natural_scale`比较扰动效应与相邻自然D变化。`causal_dose.png`是既有静态图快照，其完整原绘图入口在依赖源码中；本包不自动运行该混合入口。

筛选同时检查自然和扰动状态的训练min/max、训练Mahalanobis距离99%范围、扰动后绝对隐藏值<=1，以及D的p∈[.01,.99]有效性。分析应分别保留支持率、配对支持、有符号和绝对效应，避免正负抵消。自动微分用多步长有限差分核验，旧float32存档采用相应保存容差。

本包结果保留原群体候选/对照汇总、梯度、剂量和自然D尺度。时序效应不等于门控阈值因果证明；大剂量越出经验状态范围不作为自然机制证据。检验网络均值时以网络为独立单位。

## 时序展示

`plot_timecourses.py`读取已有每网络`causal_trial_curves.csv`，只整理旧候选方向的±.5/±1剂量δD，不重新进行扰动。`results/timecourses/`保存小型均值表和120份来源哈希；每网络/时点至少10条有效episode，再等权平均网络，另画有效网络数量。不平滑、不插值、不做新的显著性推断。此曲线是扰动导致的D变化，不是D本身或反转时点。提供原输入后可用`python null_perturbation/plot_timecourses.py --input <原population_followup目录>`重画。
