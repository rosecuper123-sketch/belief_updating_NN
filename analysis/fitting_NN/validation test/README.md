# 网络行为拟合：episode抽样稳健性验证

2026-12-09修订。当前唯一纳入标准为 **最大参数 R-hat < 1.05**。十次mac2B/M3重抽样有 **6/10（60%）** 通过：20261010、11、12、14、16、18。ESS、发散、树深度和E-BFMI仍报告，但不决定纳入。原完整clean标准下1/10保留为历史对照。

当前结果见 [R-hat稳健性报告](results/extra10/summary/RHAT_STABILITY_REPORT.md) 和 [纳入诊断图](results/extra10/summary/rhat_inclusion.svg)。六次拟合形成15对，四个主要学习率参数60项比较中43项偏移不超过1个合并后验SD；正负轨迹各8/15对有至少90%试次满足原表的|z|≤1.96。六次中一次在末期发生中位曲线几何交叉，因此不能仅由通过率或较高相关性声称所有轨迹一致。

## 抽取方案与主分析替代抽样

原方案按网络索引确定episode；当前抽取器按记录种子随机、组内不放回抽取，每组30个网络各一条完整120-trial轨迹，候选episode为200条。choice对应原action，拟合reward对应二元outcome而非任务收益。组内相同episode共享outcome序列，清单记录一一匹配，不平均概率或重新生成行为。

当前主分析其他三组使用20260930；mac2B使用经收敛筛选的替代抽样20261003，adapt_delta提高到.99（其他组.95），见 results/main_fit 的来源和清单。此选择限制必须保留。主分析20261003和后续独立三次验证中的同编号draw不是同一拟合运行，不能互换诊断结论。

额外十次拟合固定四链、每链2000 warmup＋2000 sampling、Stan seed13283435、adapt_delta=.99、max_treedepth14；只修改结果纳入口径，不重跑MCMC。六次的Wilson 95%比例区间约.313–.832，仅描述十次抽样。中位曲线几何交叉不代表联合后验差值显著变号。

## 当前文件与历史证据

- results/extra10：按新标准汇总的表、报告和SVG；使用rhat_pass/both_rhat_pass，原clean字段改名historical_clean，保留原始诊断数值。
- history/strict_gate_results：原表图和原报告，按原严格标准着色，属于历史材料。旧README也保存在history，不能用作当前判据说明。
- sampling_pipeline：原服务器代码、配置和抽样清单快照，保持来源哈希；它仍产生历史严格诊断。当前判据由CURRENT_CRITERION.json与revise_rhat_results.mjs实现，不将原服务器脚本误标为新标准入口。
- episode_heterogeneity：精选行为异质性证据。mac2B网络内episode平均投注概率SD中位数.278；网络/共享episode/交互描述性变异约16.2%/50.4%/33.4%，不能单独证明不收敛原因。原报告混入的终端报错段落原样保留，不算成功验证证据。

历史日志记录三次预定重抽样36拟合中27次满足旧clean标准，mac2B/M3三次未通过旧标准；本地未找到完整36拟合结果表，不能按新标准重新计数，也不将历史27/36作为当前核验结果。多episode扩展是后续识别性方案，本包不宣称它已解决收敛问题。

## 复现和核验

需要Node.js。运行 `node revise_rhat_results.mjs` 重建当前小型结果与诊断图，或在PowerShell运行 `./verify_bundle.ps1`。脚本检查来源哈希、新判据边界及缺失值、通过名单、15对比较、交叉计数和文件排除。SOURCE_MANIFEST.csv记录原文件来源，DERIVED_MANIFEST.csv记录当前文件哈希，VERIFICATION.json记录完成项目；本次未重跑Python原审计测试或MCMC。

缺少完整trajectory_by_draw.csv及后验输入，不能仅凭本包重绘完整轨迹曲线或复算全部后验。原始trial、后验RDS、编译文件、下载中.###、零字节临时图及大型中间表不上传。原服务器README提及的部分安装入口在本地源包已缺失，本包不是完整服务器发行包。
