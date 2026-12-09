# 方法定义、数据来源与发布边界

## 共同变量

反馈前证据：E_t=Σ_{u<t}[o_u log(.5/cue)+(1−o_u)log(.5/(1−cue))]。它比较中奖概率.5与先验cue，不是实际true概率相对cue。当前反馈不进入当前E。冲突反馈次数C与E在固定条件及trial下是正比例仿射关系，因此去同trial均值后的相关等价，不是两项独立机制证据。

网络读出L=aᵀh+b，p=sigmoid(L)。隐藏状态16维，actor零空间15维。证据读数s=w_Eᵀh不包括时间/历史基线预测。s增加不保证真实外部证据增加；几何正交也不等于统计独立。

α_win=(p_next,win−p)/(1−p)，α_loss=(p−p_next,loss)/p。先验>.5时D=α_win−α_loss，否则D=α_loss−α_win。D是概率归一化有效更新增益差，非logit差本身，也非行为模型原生α参数。δD=D扰动−D自然；负值表示相对更新优势向先验不一致反馈移动。

## 前提：RNN与M3.1拟合后验轨迹比较

`source/.../checks/fit_reversal_agreement.py`从冻结提取文件取得每个已拟合episode的自然当前logit与win/loss反事实下一logit；由M3.1既有参数后验重建原生学习率差和经过投注读出转换后的有效更新增益差。前者与RNN指标仅比较反转事件和定性趋势，后者可在同一数学口径上比较轨迹。按先正后连续5次负定义主反转，1/3次作为敏感性检查。缺失事件保留缺失；后验时间区间条件于样本发生反转。M3.1侧必须提供原参数后验、拟合输入及原RDS文件以通过来源验收。见[阶段0](reversal_model_comparison/README.md)。

## 三阶段实现定位

|任务|source内路径（formal_run_001/analysis/dynamic_analysis/checks/下）|
|---|---|
|单元原始/去trial均值Pearson相关|evidence_correlations.py：corr、centered、main|
|log证据及与计数等价性|m31_evidence.py：evidence、main|
|网络异质性、最佳单元差距、排序展示|evidence_heterogeneity.py、evidence_unit_gap.py、plot_sorted_unit_bars.py|
|群体特征、ridge、方向及单元子集|population_evidence.py：make_features、Context、select_model、direction|
|证据读数对D/Δlogit预测增量|population_response.py：cell|
|正交扰动及自动微分/有限差分|followup_causal.py：response、cell|
|较大剂量、自然变化尺度|large_dose.py、natural_D_scale.py、summarize_large_dose.py|

## 解释力与统计

R²=1−SSE/SST；ΔR²是增强减基线；剩余误差减少=1−MSE增强/MSE基线，均可为负。它们不是证据机制的因果贡献比例。解码基线与反馈响应预测基线不同，分别以阶段README和代码为准。网络是统计单位，episode和后验样本不能充当独立网络；保留四条件重复测量，报告有效覆盖和方向个体差异。排序展示不能替代训练内选择，早期窗口不能按显著性调整。

## 已发布结果与重建边界

|类别|本次处理|恢复原结果需要|
|---|---|---|
|轻量结果CSV和必要JSON|各阶段results目录已提供|文件来源、原始字节SHA256见../result_file_manifest.csv|
|冻结best.pt、原始任务轨迹|外部输入，不上传|原权重、原轨迹及checkpoint对应关系；重新训练不保证同一数值|
|stage1提取状态NPZ+JSON|外部输入，不上传|源轨迹及权重，或原已验证提取文件；source保留提取器及依赖|
|方向NPZ、交叉拟合预测、joblib|派生缓存，不上传|阶段2程序、同一训练数据/划分和版本|
|causal_states及大剂量数组|派生缓存，不上传|阶段2旧B3_null方向、冻结模型、状态与一致反事实输入|
|全量逐状态CSV、PDF图册|本次不上传|原缓存与汇总脚本|
|归档复制包、平行方向实验|不属于本次四阶段主线|不纳入运行顺序|
|M3.1参数后验和原拟合文件|外部输入，由数据包单独提供|模型反转比较需要相应参数样本和拟合来源核验|

阶段1/2读取source/formal_run_001/analysis/dynamic_analysis/outputs/stage1_20261126/extracted/seed_<seed>/<group>.npz及同名JSON。阶段3还读取source/formal_run_001/outputs/runs/arms/h16_b200/runs/formal_osla_seed<seed>/best.pt；方向按阶段2默认输出路径提供。模型比较另需source/formal_run_001/analysis/fitting_NN中的原拟合索引、参数样本和来源文件。源码原始位置与哈希见source_manifest.csv。

源码中的固定输出目录、来源哈希、少量历史绝对路径是原实验复现限制；历史代码包通过了无数据测试与导入检查；2026-12-09另核对结果文件结构和发布哈希，未重跑科学分析。取得外部输入后，还需按原程序完成全量结果核验。主要包配置没有独立训练/推断API变更。
