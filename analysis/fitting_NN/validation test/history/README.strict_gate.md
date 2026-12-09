# 网络行为拟合：episode 抽样稳健性核查

核查日期：2026-12-09。此目录保存原方法代码、冻结抽样清单、精选小型结果及来源哈希；未重新运行 MCMC。

## 结论与证据边界

当前证据**不能支持 M3 学习率后验对 episode 抽样稳健**。额外十次 mac2B/M3 拟合仅一次通过预定义完整收敛门槛，因而不存在两次合格拟合可供后验稳定性比较。未收敛与真正的抽样敏感性尚不能分离，也不能据此断言 M3 机制本身不稳定。

本目录的“验证通过”指来源哈希、文件完整性及已保存诊断表的独立复算通过，不表示所有拟合收敛，也不表示重新读取完整后验复核了诊断。

## 轨迹抽取与替代方案

原抽取器由网络索引确定 episode；现有 `main_extraction/extract_m3_subjects.py` 改为按记录种子随机、组内不放回抽取，每组30个网络各对应一条完整120 trial轨迹，来自200个候选 episode。`choice` 取原始 `action`，拟合字段 `reward` 取二元 `outcome`，不是任务收益。保留每条轨迹历史，不平均策略概率、不生成合成行为。相同组中相同 episode 编号共享 outcome 序列，抽样需避免重复序列。

当前主分析中，其他三组使用 20260930；mac2B 使用经收敛筛选的替代 draw 20261003，并将 adapt_delta 提高至0.99（其他组0.95）。见 `results/main_fit/fit_provenance.csv`、实际 sampling manifest 和 `history/REPRODUCIBILITY_AUDIT_2026-10-10.md`。这是一项数据依赖的抽样选择，不能描述为所有条件完全相同的无筛选抽样。

**同编号 draw 不等于同一拟合。** 主分析选中的 20261003 与后续独立三次重抽样验证中的 20261003，属于不同运行和拟合设置背景。仅凭 draw 编号不能将其收敛结论互换。

## 已实施检验

| 检验 | 方法与结果 | 本目录证据 |
|---|---|---|
| 三次预定重抽样 | 20261002–20261004，四组×三模型，共36拟合。历史日志记录27/36通过clean门槛，mac2B/M3三次均失败 | sampling_pipeline/config、manifests、拟合/审计代码及 history 日志摘录；本地未找到完整36拟合结果表，因此27/36是历史记录，非本次完整重算 |
| mac2B/M3额外十次 | 20261010–20261019；四链，每链2000 warmup＋2000 sampling；Stan seed 13283435，adapt_delta=.99，max_treedepth=14 | sampling_pipeline/config/mac2b_m3_extra10.json；results/extra10/summary |
| 完整clean门槛 | max R-hat≤1.05，min bulk ESS≥400，零divergence、零treedepth hit；结果1/10，仅20261010合格，Wilson 95%区间约.018–.404 | convergence_by_draw.csv 与 EXTRA10_STABILITY_REPORT.md |
| 严格补充诊断 | R-hat≤1.01、bulk/tail ESS≥400、E-BFMI≥.3，结果同为1/10 | 配置与诊断表；属于补充解释门槛 |
| 后验参数和轨迹稳定性 | 合格拟合仅1个，合格两两比较数为0，不得把0/0当成稳定 | group_parameters_by_draw.csv、parameter_pairwise_shifts.csv、原报告及图 |
| R-hat≤1.05探索性轨迹比较 | 纳入6次，其中5次ESS不足；仅1/6有几何交叉，首次约trial117.92，该次并非clean；不支持交叉一致性 | results/extra10/trajectory_similarity_rhat105 |
| episode异质性 | 4组×30网络×200 episode×120 trial；概率和action分别分析。mac2B平均投注概率的网络内episode SD中位数.278；网络/共享episode/交互描述性变异份额约16.2%/50.4%/33.4% | episode_heterogeneity/results；不能据此证明不收敛原因 |

多episode共享网络参数的扩展曾作为后续识别性检验方案提出；现有材料不足以认定它已解决单episode收敛问题。本包聚焦抽样验证，不将该提案作为成功结果。

## 文件与复现

`SOURCE_MANIFEST.csv` 逐项记录原项目相对路径、文件大小和SHA-256。源码保持原样，`sampling_pipeline` 保留服务器包的相对目录布局。Python依赖见其 requirements；正式拟合还需R、CmdStanR及CmdStan2.38.0。原服务器README提及的部分环境安装入口在本地源包已缺失，故这里不是开箱即用的完整服务器发行包。

轻量核验（仅需PowerShell，不启动拟合）：

```powershell
powershell -NoProfile -File ".\verify_bundle.ps1"
```

原审计单元测试位于 `sampling_pipeline/fitting_NN/tests/test_audit_stability_results.py`；具备Python及requirements后可运行 `python -m unittest discover -s sampling_pipeline/fitting_NN/tests`。本次未运行这些Python测试；轻量核验记录见 `VERIFICATION.json`。

要重跑科学分析，需另行恢复原始冻结 `raw_data/frozen_tests`、后验 fit.rds 和结果输入，并按原脚本要求布置路径。当前本地缺少 `trajectory_by_draw.csv` 和完整36拟合结果，不能单凭这些精选结果复算全部轨迹图。零字节临时 trace-rank PDF、下载中 `.###`、后验RDS、原始trial数据、编译文件和大型中间表均未纳入。

`episode_heterogeneity/results/EPISODE_HETEROGENEITY_REPORT.original.md` 保留原报告，其中混入了一段服务器报错终端输出；保留它用于原样追溯，不将那段输出作为成功验证证据。history日志为历史摘录，包含当时的计划和限制，应与已完成结果区分阅读。
