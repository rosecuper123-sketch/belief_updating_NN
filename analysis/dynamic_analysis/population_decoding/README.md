> 2026-12-09：已补齐 `results/` 下对应版本的 CSV 结果与必要 JSON 来源记录；未上传图像、完整后验抽样及大型状态缓存。文件清单见 [发布清单](../../result_file_manifest.csv)。

# 2．群体证据方向及解释力

主线保留条件性群体解码、单元子集规模检查和反馈更新预测增量。使用既有200条conflict_only轨迹；前140条训练，后60条评价。按训练episode五折选择ridge强度{.01,.1,1,10,100}，预处理仅由训练数据估计。完整h和actor-null投影分别建模。

B0使用全局截距；B1开始控制试次均值；B3包括前5次outcome、action及有效性标记，同时控制trial；B4才加当前logit，B5再加K和近期reward。不能将B3写成已控制当前价值。s=w_Eᵀh仅是隐藏分量，完整预测还含相应基线。

原代码保存1/2/4/8/12/16单元的训练内排序与随机子集比较，不按评估性能选单元。提高解码性能说明跨单元信息可被利用，不自动证明特定内部维数或独立记忆模块。

输入是阶段1同源提取状态。运行：

```text
python population_decoding/run.py decode
python population_decoding/run.py response
python population_decoding/run.py summarize
python population_decoding/run.py summarize --response
```

`decode`生成evidence_directions.npz与交叉拟合读数；`response`使用训练episode交叉拟合的s预测D及带符号反馈Δlogit，不能直接使用全训练拟合值代替交叉拟合分数。响应基线包含当前L、p、自然action、K、trial、输入时间变量、近期反馈和有效标记，以`population_response.cell`为准。比较加入外部E、内部s和完整h后的预测增量，不是预测当前logit本身。

`results/`保留绝对R²、基线增量、权重/单元数与响应汇总，负结果完整保留。full/null和B0—B5的全部既有比较留在表中。本次主线没有纳入另外一版hidden-only直接解码预实验，避免与第三阶段旧B3_null方向混用。

阶段3必须使用此阶段`120_B3_null_weight`和对应训练读数SD。解释边界：控制部分历史后的可解码性不排除未控制历史、价值及混合状态解释；解释率不是因果效应。
