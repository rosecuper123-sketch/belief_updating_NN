# Belief-RNN episode 抽样稳定性验证（Windows 服务器包）

本包用于在三套预先确定的 episode 抽样上运行 4 个组别 × M1/M2/M3 共 36 个正式拟合，并比较模型排名以及 mac2B 的 M3 学习率后验轨迹。

## 服务器要求

- Windows 10/11 或 Windows Server 2019+
- 64 位 Python 3.11 或 3.12
- R 4.5.x 与对应 Rtools/C++ toolchain
- 建议至少 32 GB RAM、25 GB 可用磁盘、16 个逻辑 CPU；并行数较高时建议 64 GB 以上 RAM
- 解压路径必须只含 ASCII 字符，例如 `D:\belief_rnn_sampling_stability`

如果服务器使用新版 Python install manager，请先显式安装受支持版本：

```powershell
py install 3.12
py list --one 3.12 --format=exe
```

不要直接执行未指定版本的 `python` 来触发自动安装；安装管理器可能安装尚未经过本包验证的更新版本。预检脚本只接受已安装的 64 位 Python 3.11/3.12，并会在外部命令返回非零状态时立即终止。

## 运行顺序

在 PowerShell 中进入解压后的包目录：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\server\00_check_environment.ps1
.\server\01_setup_environment.ps1
.\server\02_validate_package.ps1
.\server\03_dry_run.ps1
.\server\04_run_analysis.ps1
```

中断后再次执行 `04_run_analysis.ps1` 会跳过已经通过完整性检查的拟合。完成后运行：

```powershell
.\server\06_audit_results.ps1
.\server\05_package_results.ps1
```

## Independent stability audit

Run `06_audit_results.ps1` only after all three draws and the cross-draw summary are complete. The audit is locked to the approved 3 draws x 4 groups x 3 models. It does not refit models or read `fit.rds`; it hashes the frozen summaries, per-fit parameter/diagnostic files, and provenance before independently checking the predefined convergence gate.

Outputs are written only to `results/audit/`. The command stops if the input set is incomplete, duplicated, no longer reproduces 27/36 clean fits and the nine approved failures, or if any audited input changes during execution. Re-running replaces the generated `results/audit/` directory but does not modify `results/draw_*`, `results/summary`, fit files, or metric files.

结果位于 `results\draw_<seed>` 和 `results\summary`。运行日志位于各 draw 的 `logs` 目录。

主程序会先在主进程顺序预编译 M1/M2/M3，再在每个 draw 内并行拟合不同的模型×组别任务。默认最多同时运行 2 个拟合，每个拟合为 4 条并行链、每链 1 线程，因此最多使用约 8 个逻辑核；程序还会预留 2 个逻辑核，并在核数不足时自动降低并发任务数。每个拟合拥有独立日志和 CmdStan 输出目录，不会并发写同一个结果文件。

## 固定分析规则

- 抽样 manifest：20261002、20261003、20261004。
- 每套抽样含 4 组，每组 30 个网络，每个网络选择 1 个 episode，每个 episode 为 120 trials。
- 所有拟合：4 chains、2000 warmup、2000 sampling、`max_treedepth=14`。
- 仅 `M3 × mac2B`：`adapt_delta=0.99`；其余组合：`adapt_delta=0.95`。
- Stan seed 固定为 `13283435`。
- 不替换失败抽样，不筛选“最好”的结果。
- 默认并行资源：最多 2 个拟合 × 4 chains × 1 thread/chain；该设置只改变任务调度，不改变模型或采样长度。

## 常用高级命令

```powershell
# 查看精确的 36 个拟合命令，不运行
.\.venv\Scripts\python.exe .\fitting_NN\scripts\run_sampling_stability.py --dry-run

# 只运行一个组合
.\.venv\Scripts\python.exe .\fitting_NN\scripts\run_sampling_stability.py `
  --draws 20261002 --models M3 --groups mac2B --resume

# 明确重跑一个组合；--force 只允许单 draw、单 model、单 group
.\.venv\Scripts\python.exe .\fitting_NN\scripts\run_sampling_stability.py `
  --draws 20261002 --models M3 --groups mac2B --force

# 例如 32+ 逻辑核且内存充足时，最多同时运行 4 个拟合
.\server\04_run_analysis.ps1 --max-concurrent-fits 4 --threads-per-chain 1

# 若只想使用链内 reduce_sum，并关闭模型级并行
.\server\04_run_analysis.ps1 --max-concurrent-fits 1 --threads-per-chain 4
```

建议先对一个非正式组合分别测试 `threads-per-chain=1,2,4` 的墙钟时间。当前数据每次只有 30 个网络，通常优先增加独立拟合并发数比给单链分配更多线程更有效。若服务器出现换页、内存不足或磁盘持续满负载，应首先降低 `--max-concurrent-fits`。

## 解释边界

三次重复用于评估 episode 抽样敏感性。它可以支持“在这三套预定抽样中结论稳定”，不能证明结果在所有可能抽样下完全不变。PSIS-LOO 出现高 Pareto-k 时，应以警告后的有限结论和 WAIC 旁证为准。

## mac2B/M3新增10次episode抽样

该扩展只拟合 `mac2B × M3`，使用预先冻结的episode抽样种子 `20261010` 至 `20261019`。它不会读取、改写或合并原三次抽样结果，也不计算M1/M2、WAIC或LOO。正式参数固定为4 chains、每链2,000 warmup加2,000 sampling、`adapt_delta=0.99`、`max_treedepth=14`、Stan seed 13283435。最多同时运行4个拟合，每条链3线程，峰值请求48个逻辑核。

建议分步执行：

```powershell
.\server\07_validate_mac2b_m3_extra10.ps1
.\server\08_dry_run_mac2b_m3_extra10.ps1
.\server\09_smoke_mac2b_m3_extra10.ps1
.\server\10_run_mac2b_m3_extra10.ps1
.\server\11_report_mac2b_m3_extra10.ps1
.\server\12_package_mac2b_m3_extra10.ps1
```

也可以执行 `.\server\run_mac2b_m3_extra10_all.ps1`。正式结果位于 `results\mac2b_m3_extra10\`；`--resume`只跳过带完整输出哈希和完成标记的拟合。线程模型会在每次启动批次前强制以 `stan_threads=TRUE` 编译一次；任何 `threads_per_chain` 未生效警告都会使采样立即停止。新增10次的非clean结果仍会保留，但不得作学习率的实质解释。
