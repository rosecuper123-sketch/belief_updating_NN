# Episode间异质性审计

## 范围与方法

本分析读取冻结测试集的4组×30网络×200 episode×120 trial，共2,880,000条trial记录。每个episode均保留原始完整历史；分析未平均logit、未重新伯努利抽样、未拟合或修改M3。`choice_probability`与二元`action`分开报告。输入文件的SHA-256见`input_sha256.csv`。

同组30个网络的相同episode编号具有完全一致的outcome序列，因此使用平衡的network×episode交叉分解。这里的方差分量是有界行为摘要的描述性分解，不是潜在学习率参数的方差，也不能单独证明异质性导致MCMC不收敛。

## 网络内episode差异

| group | median_sd_P | median_90pct_span_P | median_sd_action | median_sd_late_P | median_trial_IQR | max_trial_IQR |
| ----- | ----------- | ------------------- | ---------------- | ---------------- | ---------------- | ------------- |
| mac1A | 0.190       | 0.743               | 0.192            | 0.219            | 0.032            | 0.785         |
| mac1B | 0.088       | 0.251               | 0.093            | 0.016            | 0.020            | 0.768         |
| mac2A | 0.264       | 0.746               | 0.267            | 0.365            | 0.425            | 0.905         |
| mac2B | 0.278       | 0.781               | 0.281            | 0.350            | 0.379            | 0.936         |

`mac2B`具有四组中最大的网络内episode平均P(bet)标准差。mac2B的30个网络均显示episode概率差异，其SD范围为0.121–0.354；概率SD中位数为0.278，action SD中位数为0.281。两者非常接近，说明mac2B的episode间差异主要已经存在于策略输出概率中，而不只是最后一步伯努利action抽样噪声。action仍包含策略抽样噪声，因此不能把action变异全部解释为学习策略变化。

## 变异来源：网络、共享episode序列与交互

| group | variance_fraction_network | variance_fraction_shared_episode | variance_fraction_network_x_episode |
| ----- | ------------------------- | -------------------------------- | ----------------------------------- |
| mac1A | 0.296                     | 0.346                            | 0.358                               |
| mac1B | 0.086                     | 0.586                            | 0.328                               |
| mac2A | 0.156                     | 0.410                            | 0.434                               |
| mac2B | 0.162                     | 0.504                            | 0.334                               |

`variance_fraction_shared_episode`表示相同outcome顺序在不同网络中产生的一致方向变化；`network_x_episode`表示不同网络对同一outcome序列反应不同及未建模剩余。若后两项较大，多episode完全共享参数拟合需要特别检查后验预测，而不能假定增加episode必然改善收敛。

对于mac2B，episode平均P(bet)变异中网络成分约16.2%、共享episode序列成分约50.4%、network×episode成分约33.4%。因此，其异质性主要与episode outcome顺序及网络对该顺序的不同反应有关，而不是单纯的固定网络间差异。

PS D:\Belief_updating\belief_rnn_m3_multi_episode_windows_v2_20261015\belief_rnn_m3_multi_episode_windows> Set-Location "D:\Belief_updating\belief_rnn_m3_multi_episode_windows_v2_20261015\belief_rnn_m3_multi_episode_windows"

>> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
>>
>> .\server\00_validate.ps1
>> .\server\01_smoke_test.ps1
>>

执行策略更改
执行策略可帮助你防止执行不信任的脚本。更改执行策略可能会产生安全风险，如 https:/go.microsoft.com/fwlink/?LinkID=135170
中的 about_Execution_Policies 帮助主题所述。是否要更改执行策略?
[Y] 是(Y)  [A] 全是(A)  [N] 否(N)  [L] 全否(L)  [S] 暂停(S)  [?] 帮助 (默认值为“N”): Y
Package root: D:\Belief_updating\belief_rnn_m3_multi_episode_windows_v2_20261015\belief_rnn_m3_multi_episode_windows
Rscript: C:\Program Files\R\R-4.3.3\bin\x64\Rscript.exe
CmdStan: D:\cmdstan_env\cmdstan-2.34.1
不能对 Null 值表达式调用方法。
所在位置 D:\Belief_updating\belief_rnn_m3_multi_episode_windows_v2_20261015\belief_rnn_m3_multi_episode_windows\server00_validate.ps1:14 字符: 5

+ $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Has ...
+ ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  + CategoryInfo          : InvalidOperation: (:) []，ParentContainsErrorRecordException
  + FullyQualifiedErrorId : InvokeMethodOnNull

## 三次既定抽样的mac2B代表性

| draw         | n_probability_rate_extreme_5pct | selected_minus_full_probability_rate | probability_trajectory_rmse_vs_full | probability_trajectory_max_abs_vs_full |
| ------------ | ------------------------------- | ------------------------------------ | ----------------------------------- | -------------------------------------- |
| 20261002.000 | 4.000                           | -0.033                               | 0.040                               | 0.091                                  |
| 20261003.000 | 3.000                           | 0.049                                | 0.056                               | 0.114                                  |
| 20261004.000 | 1.000                           | -0.027                               | 0.048                               | 0.087                                  |

极端计数是在每个网络自身200个episode分布中落入最低或最高5%的所选episode数。若每次抽样在分布中均匀，30个网络的双尾5%极端episode期望数约为3；三次mac2B分别观察到4、3和1个，没有显示整批抽样被极端episode主导。20261003的平均概率轨迹偏离最大，但仍只有表中的有限偏移。这里只有三次draw，不能用它与M3收敛状态建立统计关联。

## 解释边界与下一步

1. 如果`choice_probability`本身的episode差异很小，而action差异较大，主要问题更可能是单条二元序列信息不足；多episode联合似然可能改善识别。
2. 如果共享episode或network×episode成分较大，完全共享参数M3可能形成折中后验；应先做M3生成数据的参数恢复，再比较1、5、10、30个episode。
3. 即使异质性明显，模型设定错误通常也可以收敛到折中值；高R-hat和低ESS不能被本分析直接归因于异质性。
4. 只有“同质M3模拟可恢复、异质模拟使共享模型失败、层级模型恢复正常”这一组合，才能较强地支持异质性是链混合失败的重要来源。
