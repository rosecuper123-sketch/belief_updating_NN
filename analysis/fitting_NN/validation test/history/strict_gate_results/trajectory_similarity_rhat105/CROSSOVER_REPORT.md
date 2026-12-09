# mac2B/M3学习率后验中位曲线交叉检查

本分析按最大R-hat不超过1.05纳入6次拟合：20261010, 20261011, 20261012, 20261014, 20261016, 20261018。
其中仅1次满足原预定义完整clean门槛；其余拟合ESS不足，因此以下结果属于探索性描述。

1/6次拟合的正、负反馈学习率后验中位曲线发生至少一次几何交叉。
交叉状态是否在全部拟合中一致：否。
发生交叉的拟合中，首次交叉方向为：pos_to_neg。

这里的交叉是后验中位曲线的几何交叉，不代表学习率差值在联合后验意义上显著改变符号。
R-hat合格但ESS不足的轨迹不能被视为已经完整收敛，也不能单独支持机制性结论。

## 逐拟合结果

| draw | clean | max R-hat | min bulk ESS | crossover | first trial | direction | n crossings | early order | late order |
|---:|:---:|---:|---:|:---:|---:|:---|---:|:---:|:---:|
| 20261010 | yes | 1.0076 | 480.3 | no | NA | none | 0 | pos>neg | pos>neg |
| 20261011 | no | 1.0103 | 162.0 | no | NA | none | 0 | pos>neg | pos>neg |
| 20261012 | no | 1.0449 | 126.9 | no | NA | none | 0 | pos>neg | pos>neg |
| 20261014 | no | 1.0281 | 134.8 | no | NA | none | 0 | pos>neg | pos>neg |
| 20261016 | no | 1.0124 | 204.9 | yes | 117.92 | pos_to_neg | 2 | pos>neg | pos>neg |
| 20261018 | no | 1.0196 | 113.4 | no | NA | none | 0 | pos>neg | pos>neg |
