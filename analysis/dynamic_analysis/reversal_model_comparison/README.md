> 2026-12-09：已补齐 `results/` 下对应版本的 CSV 结果与必要 JSON 来源记录；未上传图像、完整后验抽样及大型状态缓存。文件清单见 [发布清单](../../result_file_manifest.csv)。

# 0．RNN反事实更新与M3.1拟合后验的反转比较

本阶段主要检查M3模型拟合得到的后验与反事实学习率回放获得的两套轨迹是否在相同网络、相同条件、相同episode和相同反馈历史下呈现相近的反馈更新优势及过零事件。原始程序`source/.../checks/fit_reversal_agreement.py`；入口为`python reversal_model_comparison/run.py compare`。脚本使用既有拟合及后验，不重新拟合行为模型。

RNN侧**直接读取**`outputs/stage1_20261126/extracted/seed_<seed>/<group>.npz`中的自然当前logit与win/loss反事实下一logit；`counterfactual_source_index.csv`和`counterfactual_source_verification.json`记录并核验来源。M3.1侧读取`fitting_NN/metrics/m3_sampling_manifest.csv`确定每网络/条件的episode和subject，并验证对应选择、结果、cue及原拟合源文件哈希。此处120个网络×条件单元各用一个已拟合episode；它不等同后续60条评估轨迹平均。

两个M3.1量必须分开报告：

- `m3_native`：模型原生两类阶段学习率后验轨迹的**先验一致减不一致**差，即cue>.5时α_pos−α_neg，cue<.5时α_neg−α_pos。
- `m3_policy`：将每个后验样本的模型信念与反事实win/loss更新经τ映射到投注logit，再转换为与RNN相同的**投注概率归一化有效更新增益差**；主数值比较应优先用它。`m3_policy_unmasked`是未按p∈[.01,.99]筛选的代数稳定性补充，不替代主口径。

RNN的`cf_same`是与模型拟合部分采用的同一条episode的反事实差值，`cf_mean60`为评估集60条轨迹的平均对照。各量均按先验一致减不一致方向编码。模型原生α与RNN概率归一化增益不同，曲线数值幅度不能直接互比；图中`agreement_m3_native.png`只用来展示理论阶段性参数趋势与反转事件。

反转定义为先有正值，随后连续5个有效反馈转移为负；1、3次连续阈值作为敏感性检验。未反转保留缺失，不插值，不用最后trial替代。`paired_crossings.csv`含逐网络事件与缺失状态；`posterior_crossings.csv`分别报告后验样本过零比例与**条件于过零**的时间区间；`agreement_summary.csv`给网络级时点差、状态一致率和误差，不能把8000个后验样本当8000个网络。`paired_curves.csv`是119试次的同episode RNN、模型后验均值及后验负值概率轨迹。

`results/fit_reversal_agreement_20261130/`收录上述小型原结果及来源验证记录。原参数后验CSV.GZ、RDS拟合、状态NPZ、每网络的后验过零NPZ留在外部；单靠本目录不能重算这些表。`source/.../fitting_NN/stan/M3.1.stan`与拟合来源索引供方法审阅。评估轨迹已被用于此前探索，本比较不构成独立确认。若后验支持反转而RNN某轨迹不反转，应如实报告不一致。
