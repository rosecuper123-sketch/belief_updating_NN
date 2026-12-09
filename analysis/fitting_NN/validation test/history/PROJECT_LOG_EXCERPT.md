原因：正式结果包的 Python 源代码和正式产物齐全，但此前没有声明 Python 依赖，审稿人将文件夹独立移植后无法仅凭包内资料可靠地创建运行环境。

预期影响：可在 Python 3.11/3.12 的新虚拟环境中执行 `pip install -r requirements.txt` 安装网络及 Python 分析依赖；放在原项目旁时仍可复用原项目虚拟环境。

验证：依赖名称和最低版本已与源项目 `pyproject.toml` 对照；没有改动模型、任务环境、训练、checkpoint 选择或分析逻辑。

剩余风险：R/Stan 流程仍需另行安装 R、`cmdstanr`、`posterior`、`loo`、`jsonlite` 和 CmdStan 2.38，详见拟合 README；跨平台和数值库版本差异也可能影响逐位复现。

### 2026-10-10：新增正式结果部分初稿 RESULT.md

修改：新增 `formal_run_001/RESULT.md`，并新增对应的结果写作设计说明。未修改网络结构、任务环境、训练、测试、拟合、CSV 或图像产物。

原因：为论文正式撰写建立以“反转任务中正负反馈学习率的动态重组”为主线的结果初稿，将训练与行为、M1/M2/M3拟合以及冻结actor反事实重放组织为连续证据链。

预期影响：明确区分强证据条件族 `mac1` 与弱证据条件族 `mac2`；把 `mac1` 中稳定的正负学习率交叉作为主要结果，同时如实报告 `mac2` 不交叉、`mac2A` 两种方法仅部分一致，以及PSIS/Pareto-k限制。

验证：正文数值重新从正式训练历史、behaviour-analysis CSV、fit summary、IC comparison、M3 learning-rate sequence和counterfactual diagnostics中提取；图像只引用既有正式PNG。自然分支replay、actor输出、代数恒等式与分母有效比例的数值按正式诊断表报告。

剩余风险：M3参数和direct-actor有效更新率处于不同尺度，不能比较绝对量级；部分M3拟合存在高Pareto-k，特别是mac2B还使用经筛选的episode draw与不同的sampler设置；actor有效更新率是policy-level局部响应，不能直接等同于latent-belief learning rate。

### 2026-10-10：按 Nature/Science 叙事规范重写 RESULT.md

修改：重写 `formal_run_001/RESULT.md` 的结果标题、段落衔接和术语表达；以“线索建立初始策略—冲突证据驱动行为反转—正负反馈更新权重交换—冻结网络反事实验证”为主线重新组织正文。保留全部正式数值、分析结论和8幅既有图像，不修改训练、测试、拟合或反事实分析代码与产物。

原因：原稿的数据报告完整，但部分段落仍按分析模块排列，中英文术语混用较多，学习率更新机制的核心主题出现较晚。Nature/Science 风格要求用发现驱动的标题、面向非专门读者的术语和清晰的跨段落因果链组织结果。

预期影响：读者可从行为层面的反转直接过渡到动态学习率模型，再过渡到不依赖认知模型的 direct-actor 验证；强证据条件中的稳定学习率交叉成为贯穿全文的主要发现，弱证据条件则作为机制边界。

验证：改写不改变任何数值；继续区分 M3 后验学习率与策略层有效更新率，并保留 Pareto-k、mac2B 抽样设置及 mac2A 跨方法仅定性一致等限制。全部图片仍直接引用正式分析目录。

剩余风险：当前稿件是中文结果初稿，尚未按目标期刊的最终字数、图版编号和英文术语表统一；“更新机制”仍是行为与策略层面的计算证据，不能解释为已识别 GRU 单元内部的具体神经实现。

### 2026-10-11：在论文初稿中补充先验×环境正交预测试

修改：在 `writing/METHODS_DRAFT_v3.md` 的训练与冻结测试部分新增先验线索×真实环境概率正交预测试方法，并将原正式冻结测试小节顺延；在 `writing/RESULT.md` 中新增对应结果及既有 `orthogonal_grid_heatmaps.png` 图像引用。未修改训练、环境、测试或分析代码，也未重新生成数据。

原因：现有初稿只报告了一次性先验操控和正式四条件测试，没有交代正式实验前用于分离“初始先验读取”和“反馈后环境适应”的9×9正交预测试。

预期影响：明确记录6个冻结候选网络、9个先验水平、9个真实概率、每格50个单轮序列、120个反馈试次、空白隐状态起点和matched-feedback控制；结果区分首试次的纯先验效应与晚期的环境主导策略。

验证：新增数值由 `outputs_prerun/metrics/orthogonal_grid_{summary,per_network}.csv` 和 `orthogonal_capacity_{per_network,summary}.csv` 复核；同一先验下首试次跨真实概率极差为0，192个方向性冲突的网络×条件单元均跨越决策中点，中位跨越试次为8，第90百分位为18。

剩余风险：该预测试仅含6个候选网络（h=16与h=32各3个种子），属于描述性构念检查而非正式30网络推断；投注概率反映策略输出，不能据此断言隐藏状态在数值上等于真实环境概率。真实概率为0.5时两种行动期望收益相同，先验残留不应解释为未学会唯一正确行动。

### 2026-10-11：准备 Windows 服务器 episode 重抽样稳定性验证包

修改模块：`正式版网络代码/server_packages/belief_rnn_sampling_stability_windows/`、`正式版网络代码/tools/build_windows_server_package.py`、服务器迁移设计与实施计划文档。新增三套既定抽样的可恢复批处理、manifest 驱动的数据重建、36 个 M1/M2/M3 拟合、逐 draw 模型比较、mac2B M3 后验轨迹和跨抽样稳定性汇总。未修改网络权重、任务环境、冻结测试数据或 Stan 模型定义。

原因：当前 mac2B M3 主结果曾受 episode 抽样与收敛难度影响，需要在三套预先保存的抽样上完整重复四组、三模型分析，并迁移到资源更充足的 Windows 服务器执行。迁移包保留每个网络全部 200 个 episode，以便服务器独立复核抽样，而不携带历史拟合结果。

预期影响：三次抽样均使用 4 chains、2000 warmup + 2000 sampling、固定 Stan seed；仅 `M3 × mac2B` 预先固定为 `adapt_delta=0.99`，其余为 0.95，避免根据结果选择性调参。结果将分别报告收敛、LOOIC/WAIC、Pareto-k、学习率参数漂移和逐 trial 轨迹差异，不以额外抽样替代失败结果。

验证结果：迁移包已通过 Python/R/PowerShell 语法检查；确认 120 个原始 `trials.csv`、每文件 200 episodes，三套 manifest 各为 4 组 × 30 个不同 episode；dry-run 精确列出 36 个拟合且只有三次 `M3 × mac2B` 使用 0.99；20261002 的 manifest 已成功重建四个 30×120 长表和四个 Stan RDS。本机未启动正式 MCMC。

剩余风险：三次重复只能提供抽样敏感性证据，不能证明所有可能抽样均不改变结果；固定 2000+2000 设置下 mac2B M3 仍可能出现低 ESS 或高 Rhat，必须保留并报告；PSIS-LOO 的高 Pareto-k 仍会限制差值解释；服务器需至少约 25 GB 可用磁盘、建议 16 GB 以上内存，并使用纯 ASCII 路径。

### 2026-10-11：为 Windows 稳定性验证增加受控的模型级并行

修改模块：`正式版网络代码/server_packages/belief_rnn_sampling_stability_windows/` 中的任务调度、模型预编译脚本、配置与服务器说明；不修改 Stan 模型定义、抽样 manifest、数据、链数、warmup、sampling、`adapt_delta` 或 `max_treedepth`。

原因：初版服务器主程序按 36 个拟合任务完全串行执行，只在单个拟合内并行 4 条链且每链使用 4 个线程。参照既有 `main_parallel_newest.R` 的稳健做法，应在主进程先顺序编译全部 Stan 模型，再以少量独立 worker 并行运行多个拟合，并显式按“worker × chains × threads_per_chain”限制逻辑核占用，避免嵌套并行超配和并发编译竞争。

预期影响：默认改为每链 1 线程、最多同时 2 个拟合，即最多占用约 8 个逻辑核；在每个 draw 内并行其 12 个模型×组别任务，draw 间仍顺序执行。服务器可通过命令行调整并发拟合数和每链线程数，调度器会根据逻辑核数和预留核数自动下调 worker。每个拟合使用独立日志、运行目录和结果目录，单个任务失败不会终止同批已启动任务，之后可用 `--resume` 续跑。

验证计划：执行 Python/R/PowerShell 语法检查；dry-run 核对仍为 36 个任务且仅三次 `M3 × mac2B` 使用 0.99；以模拟命令或小范围 smoke test 核对并发上限、预编译复用、失败隔离、完整性标记及断点续跑。本机不执行正式 MCMC。

剩余风险：每链 1 线程与原先 4 线程的相对速度取决于 CPU、内存带宽及 `reduce_sum` 粒度；当前每个模型只有 30 个 subject，外层任务并行预计更合适，但正式服务器仍应先用一个非正式组合比较 1/2/4 threads-per-chain 的墙钟时间。提高并发可能显著增加 RAM 与磁盘 I/O 压力；若出现换页或 I/O 拥塞，应降低 `--max-concurrent-fits`，而不是继续增加 worker。

### 2026-10-11：修复 Windows Python 安装管理器误判

修改模块：服务器包的 `server/common.ps1`、`00_check_environment.ps1`、`01_setup_environment.ps1` 与 README；不影响数据、模型或拟合设置。

原因：服务器上的 `python.exe` 是新版 Python install manager 的应用执行别名。旧预检调用该别名后自动安装了 Python 3.15；版本断言虽返回非零状态，但 PowerShell 的 `$ErrorActionPreference` 不会自动将原生程序非零退出码转换为异常，导致脚本错误地继续报告预检通过。

预期影响：脚本不再调用可能触发自动安装的 WindowsApps `python.exe`；优先用 `py list --one ... --format=exe` 只查询已经安装的 3.12/3.11 解释器，并对所有 Python、pip、R 外部命令显式检查 `$LASTEXITCODE`。既有不兼容 `.venv` 会被拒绝而不会被静默覆盖。

验证：本地完成 PowerShell 语法解析、包校验和重建及 ZIP 独立解压验证。服务器需执行 `py install 3.12` 后重新运行新版预检。R 4.3.3 可继续进入依赖安装；其 C++ toolchain 是否完整由 `cmdstanr::check_cmdstan_toolchain()` 在 setup 阶段判定。

剩余风险：旧版 `py.exe` launcher 不支持新版 `py list --format=exe` 语法；脚本仍会继续检查 `python3.12.exe`、`python3.11.exe` 和非 WindowsApps 的 `python.exe`，若均不可用则要求显式安装。Python 3.15 已被服务器安装管理器添加，但只要使用包内 3.12 虚拟环境，不会影响正式分析。

### 2026-10-11：修复并行 worker 的 CmdStan 版本漂移与线程编译识别

修改模块：服务器包 `run_sampling_stability.py` 与 `fit_model.R`；不修改 Stan 模型、数据或采样参数。

原因：服务器并行运行日志显示 worker 继承了机器级 `CMDSTAN=D:/cmdstan_env/cmdstan-2.34.1`，而非包内 2.38.0；同时 `fit_model.R` 以 `compile=FALSE` 重建模型对象时未声明 `stan_threads=TRUE`，导致 CmdStanR 报告模型未编译，并警告 `threads_per_chain` 无效。

预期影响：Python 驱动无论经 PowerShell 启动还是直接调用，都会强制设置包内 `M31_R_LIB` 和 CmdStan 2.38.0，并在环境目录缺失时于启动并行任务前停止。worker 使用 `cpp_options=list(stan_threads=TRUE), force_recompile=FALSE` 加载主进程已编译的模型；正常情况下复用可执行文件，缺失时才编译。

验证计划：重新执行 Python/R/PowerShell 语法检查、36任务 dry-run、包校验和与独立解压验证；服务器端先显式运行预编译脚本，确认三个 `ready ...exe` 和 CmdStan 2.38.0 后再 `--resume`。失败任务没有 `COMPLETE` 标记，不会被误当作已完成。

剩余风险：若未先完成包内环境安装，驱动将有意拒绝复用机器级旧 CmdStan；若多个同模型 worker 在预编译可执行文件缺失时同时启动，仍可能竞争编译，因此正式恢复前必须确认顺序预编译成功。

### 2026-10-11：修复 CmdStan 输出子目录未创建

修改模块：服务器包 `fit_model.R`；不修改数据、模型或采样参数。

原因：服务器正式并行运行时，CmdStanR 在验证 `output_dir` 阶段发现各任务的 `runtime/<draw>/<model>_<group>/cmdstan_csv` 尚不存在并立即停止。原脚本只创建了父级 runtime 目录；该行为在当前服务器的 CmdStanR 版本中不会自动递归创建输出子目录。

预期影响：每个 worker 在调用 `sample()` 前显式递归创建其独立 `cmdstan_csv` 目录。路径仍按 draw、模型和组别隔离，不产生并发写冲突；成功保存并验证 `fit.rds` 后仍按既定规则清理临时 CmdStan CSV。

验证：R 语法解析、包校验和及 ZIP 重建；服务器用同一 `--resume` 命令恢复，失败任务因无 `COMPLETE` 标记而重跑，已完成任务保持跳过。

剩余风险：本次报错发生在采样启动前，不影响统计结果；若服务器磁盘权限阻止创建目录，`dir.create` 后仍会由 CmdStanR 给出路径错误，此时需检查包目录写权限。
### 2026-10-13：实施 episode 抽样稳定性独立审计

修改模块：Windows 稳定性验证包新增只读审计程序与服务器入口，输出限定在 `results/audit/`；更新运行说明和包校验和。不会重跑拟合、修改 M3、覆盖 `results/draw_*` 或改写论文主文。

原因：三次抽样的36个拟合中仅27个通过预定义 clean 门槛；三个 mac2B/M3 均未通过，其中20261003和20261004存在明显链混合失败。现有总报告将“抽样差异”和“MCMC未收敛”汇总为布尔稳定性结论，不能支持关键学习率后验对episode抽样稳定的主张。

预期影响：独立重算36个拟合的R-hat、bulk/tail ESS、divergence、treedepth和E-BFMI；保留原clean门槛，并明确区分事后严格诊断。对mac2B/M3、学习率参数偏移、轨迹交叉及WAIC/LOOIC与Pareto-k生成专门表格、哈希清单、Markdown报告和色盲安全多面板图。模型排名仅作描述性报告。

固定解释：关键后验的抽样稳定性未获支持，且受MCMC未收敛混杂；不得把差异写成随机抽样导致机制改变，也不得宣称M3已被证明不稳定。20261003的不交叉结果来自收敛最差的mac2B/M3拟合，不作为机制证据。

验证计划：以合成的3 draw × 4 group × 3 model快照复现27/36和九个既定失败组合；强制验证三个mac2B/M3非clean、`lr_neg_mu1`恰有两个跨draw偏移超过1 pooled SD，以及20261002/20261004交叉、20261003不交叉。输入缺失、重复、tail ESS/Pareto字段不可评估时必须显式报告或停止；审计前后输入哈希必须一致。

剩余风险：本地没有服务器实际结果，最终报告需在服务器结果目录上运行后核对。由于不进行重拟合，审计只能界定当前证据边界，不能分离真实抽样敏感性与未收敛造成的差异。

### 2026-10-13：开展冻结测试数据的 episode 间异质性审计

修改模块：在 `正式版网络代码/analysis/episode_heterogeneity/` 新增只读分析程序和独立输出；读取 `formal_run_001/outputs/runs/frozen_tests/h16_b200/conflict_only/` 的120个冻结 `trials.csv` 及三套既定抽样 manifest。不修改网络、环境、冻结数据、M3、拟合结果或论文主文，也不启动新的MCMC。

原因：单episode M3的链混合失败可能来自单条轨迹信息不足、episode outcome顺序造成的行为差异、网络间差异或M3结构性不可识别。仅比较三次拟合不能区分这些来源，需要先在完整的30网络×200 episode数据上量化异质性。

预期影响：分别使用投注概率与实际二元行为计算episode层面的总体及早/中/晚期投注、切换率、概率熵和反馈后概率变化；利用同组所有网络共享episode outcome序列这一平衡交叉设计，将变异描述性分解为网络效应、共享episode序列效应和network×episode剩余效应；同时检验三套既定抽样在完整episode分布中的百分位及平均轨迹偏离。该分析用于决定是否值得开展多episode共享参数或层级M3，而不把描述性异质性直接解释为MCMC失败原因。

验证计划：要求恰有4组×30网络、每文件200 episode×120 trials，概率位于[0,1]、行为/outcome为二元，并验证同组相同episode与trial的outcome在30个网络间完全一致。输出episode特征、网络内异质性、交叉方差分解、trial级离散度、三次抽样代表性、Markdown报告及PDF/PNG图；所有输入只读并记录SHA-256。

剩余风险：方差分解是对有界行为摘要的描述性ANOVA分解，不等同于M3潜在参数的方差；二元action还包含策略抽样噪声，因此必须与`choice_probability`分开解释。即使观察到很强episode效应，也不能据此断言异质性导致MCMC不收敛，最终仍需模型内参数恢复和分级episode数量拟合验证。

### 2026-10-15: Package a 100-episode repeated-measures M3 pilot for mac2B

Modules: add an isolated Windows server package under `正式版网络代码/server_packages/belief_rnn_m3_multi_episode_windows/`; do not change autonomous-agent training, the task environment, frozen network weights, the existing single-episode fits, or manuscript text. The package freezes 100 shared mac2B evaluation episodes for each of 30 networks and fits the existing M3 cognitive model with episodes as repeated observations of a network-level parameter vector.

Reason: the single-episode stability audit could not separate episode-sampling sensitivity from MCMC non-convergence. Following the fixed-policy, multi-episode behavioral-fitting principle used by Wang et al. (2018), this pilot tests whether jointly conditioning M3 on many evaluation episodes improves identification while preserving the current model, priors, and binary-action likelihood. This is an interpretive validation analysis, not a new autonomous-policy training target, model-selection analysis, or reproduction of the paper's sliding-window maximum-likelihood estimator.

Expected impact: the package uses 30 networks x 100 episodes x 120 trials, resets the latent state at each episode, keeps one parameter vector per network, and uses `choice_probability` only for post-fit validation. Formal sampling remains four chains, 2,000 warmup plus 2,000 sampling iterations, `adapt_delta=0.99`, `max_treedepth=14`, and Stan seed 13283435; four chains times eight within-chain threads use at most 32 logical cores. Trial-level generated quantities are removed from sampling to control output size.

Validation plan: freeze the episode manifest with sampling seed 20261015 and SHA-256 hashes; require exactly 360,000 unique rows and shared episode/outcome schedules; test one-episode likelihood and state-recursion equivalence against M3.1; validate PowerShell/R syntax and threaded compilation; run only a short plumbing smoke test locally, not the formal MCMC. The server report must separate convergence diagnostics from posterior predictive fit to binary actions and the policy's stored probabilities.

Remaining risk: more observations can improve chain mixing while making model misspecification more visible. A converged fit is not evidence that M3 is the network's true generative mechanism; poor posterior predictive calibration invalidates substantive learning-rate interpretation. If the formal fit remains non-clean, the package reports that result and does not automatically retune, refit, or expand to other groups/models.

### 2026-10-17: Reproduce Human RNN counterfactual p-bet analysis with the frozen reference program

Modules: add only `human_rnn/scripts/build_reference_exact_inputs.py` plus an isolated generated interface and result directory under `human_rnn/outputs/human_choice_r2_new_aggregated_v1/counterfactual/reference_exact_original_program/`. The four source files in `formal_run_001/analysis/counterfactoral_lr/` remain byte-for-byte unchanged. Autonomous-policy training, Human RNN weights, the frozen partition, and formal predictions are unchanged.

Reason: the Human RNN counterfactual results must be recalculated and plotted with exactly the same actor replay, denominator filtering, seed aggregation, confidence intervals, reporting, and plotting code used by the frozen autonomous RNN analysis. The adapter only materializes the five Human RNN checkpoints and 24 formal subjects as the reference program's native `best.pt`, `trials.csv`, and `hidden.npz` interfaces.

Expected impact: the unchanged reference analysis uses all six formal subjects per group through its existing `--all-episodes` option, trials 1--119, five frozen Human RNN seeds, denominator threshold 0.01, and the original no-smoothing figures. Confidence intervals remain seed-level intervals and the resulting alpha values remain policy-probability effective update rates rather than latent-belief learning rates.

Validation: the original replay gate passed all 20 seed-by-group cells and 14,280 transitions with exactly zero hidden-state error and zero counterfactual-branch error; its deliberate corruption self-check failed as required. Actor-vs-disk, replay-p, and gain-identity errors were at most 1.11e-16. All 11 Human RNN tests passed. Reference-analysis source hashes matched before and after execution. The original plotting helper emits PNG and PDF only, so no non-reference SVG conversion was added.

Remaining risk: group/time confidence intervals quantify variation across five training seeds after averaging six subjects within each seed, not population uncertainty across human subjects. Ratio estimates remain unstable near saturated p-bet despite the 0.01 support filter; negative values are preserved exactly as required by the reference method.

### 2026-10-15: Vectorize the multi-episode M3 likelihood and enforce threaded recompilation

Modules: revise only the isolated `belief_rnn_m3_multi_episode_windows` server package. Replace the scalar episode-by-trial likelihood with an algebraically equivalent implementation that precomputes parameter-independent evidence trajectories and vectorizes the 100 episode states within each trial. Revise the CmdStanR build path so the package-local executable is created through `cmdstan_model(..., cpp_options=list(stan_threads=TRUE))`, verifies the reported C++ option, and refuses to sample if threaded compilation cannot be confirmed.

Reason: the first 100-episode run had four live chains but no progress update after more than two hours, and CmdStanR warned that `threads_per_chain` had no effect because the loaded executable was not recognized as compiled with Stan threads. The original scalar likelihood also repeated 360,000 small Stan operations at every gradient evaluation, making exact NUTS prohibitively slow.

Expected impact: model parameters, priors, likelihood target, episode reset rule, data, and scientific estimand remain unchanged. Each network still has one parameter vector shared by 100 episodes, but the gradient calculation now uses 120 episode-vector updates per network and does not recompute the outcome-only evidence accumulator inside autodiff. Four chains by eight threads can therefore use up to 32 logical cores effectively. Progress refresh is shortened for runtime estimation.

Validation plan: run Stan syntax checks; extend the one-episode equivalence test with scalar-versus-vectorized multi-episode likelihood and state comparisons; check R and PowerShell syntax; verify that the build command forces a fresh threaded executable when requested and that sampling aborts if the model metadata does not report `stan_threads=TRUE`; rebuild static hashes and the migration ZIP. Do not launch formal MCMC locally.

Remaining risk: vectorization reduces interpreter/autodiff overhead but does not remove the 360,000-observation likelihood or difficult posterior geometry. A short benchmark must be used to estimate final runtime before restarting 2,000+2,000 iterations. Episode heterogeneity can still produce a computationally difficult or predictively inadequate common-parameter posterior.

### 2026-10-15: Add grouped human-data ingestion for the secondary Human RNN

Modules: extend only `human_rnn` data ingestion, audit diagnostics, tests, documentation, and a separate `configs/new_aggregated.yaml`. The autonomous-agent policies, environments, frozen weights, and training objectives are unchanged. Original human `.mat` files remain read-only.

Reason: the newly organized human data are four aggregate MATLAB files with `result[subject, trial, (choice, outcome)]`, rather than one `haveres2` file per participant. The aggregate files omit participant identifiers, stored rewards, reaction times, and total scores. The secondary Human RNN needs an explicit, auditable conversion path before any development-only training test.

Expected impact: aggregate rows receive stable group-scoped row identifiers. Rewards and pre-trial token history are reconstructed exactly from choice and outcome under the task rule. Binary values and the configured per-block outcome balance are validated before partitioning; invalid rows are excluded with QC evidence. The new output root is independent of prior partitions. Audit output records repeated outcome schedules and development/formal schedule overlap; shared schedules are distributional overlap, not participant leakage.

Validation plan: add synthetic aggregate-loader tests for reward reconstruction, causal first-trial inputs, allowlist filtering, and protocol-inconsistent row exclusion. Run the full Human RNN unit suite, audit the new aggregate configuration, and execute the development-only two-epoch smoke test. Do not run the formal command or generate formal predictions.

Remaining risk: aggregate files contain no original participant IDs, so row IDs cannot independently detect reordering without a content change. Development loading reads the shared MATLAB container in preprocessing before selecting allowed row IDs, although formal rows are never converted to model sequences, batches, gradients, validation targets, or checkpoints. One mac2B row has 8 wins per 20 trials instead of the configured 10 and is excluded rather than relabeled.

### 2026-10-16: Start the first confirmatory development-only Human RNN training run

Modules: extend `human_rnn/human_choice/pipeline.py` with append-only structured progress logs, per-fit epoch histories, and outer-fold partial tables. The model, loss, causal inputs, frozen participant partition, nested-CV design, hyperparameter grid, seeds, and CPU deterministic execution are unchanged.

Reason: the full 5x3 nested analysis performs about 230 small fits, but the previous implementation emitted no progress and wrote inner-CV and OOF tables only after all outer folds completed. A long interrupted run would therefore leave checkpoints without a sufficient chronological record or partial metric summary.

Expected impact: the development run writes `training_events.jsonl`, `inner_fit_histories.jsonl`, a running/final `run_manifest.json`, and partial inner-CV, selection, and OOF CSV files after every completed outer fold. Each event uses an Asia/Shanghai timestamp and run ID. No formal participant sequence is constructed for training, and the formal command remains separate and locked behind the development gate.

Validation plan: rerun the full Human RNN unit suite and development-only smoke test, then launch `human_choice.cli train` with `configs/new_aggregated.yaml`. Monitor event counts and the running manifest without accessing formal predictions. On completion, independently summarize fold selections, OOF model/baseline metrics, participant-level bootstrap results, calibration, gate status, checkpoint hashes, and all generated files.

Remaining risk: the run is deterministic but currently not resumable within an unfinished outer fold; after interruption, the append-only logs preserve completed fits but restarting the command repeats computation. The aggregate MATLAB container is loaded during preprocessing, while only the 96 allowlisted development rows are converted to model sequences and supplied to training.

Completion result: run `20261016T081926+0800` completed successfully from 08:19:26 to 13:08:14 Asia/Shanghai (4.81 hours). All 180 inner fits, 25 outer-seed fits, five outer folds, 20 leave-one-group-out fits, and five frozen-development fits completed. The strict OOF table contains 96 development participants and 11,520 rows, with zero formal participant IDs; no formal output directory was created. The development gate passed all NLL, Brier, calibration-intercept, and calibration-slope checks. Ensemble NLL was 0.507665 versus 0.601663 for the strongest history baseline; the participant-level paired difference was -0.093999 with 95% bootstrap CI [-0.107668, -0.080016]. Ensemble Brier was 0.168611 versus 0.206232, with paired difference -0.037621 and CI [-0.043280, -0.031996]. Leave-one-group-out checks also passed. The frozen five-seed ensemble uses learning rate 0.003, weight decay 0.0001, and 222 epochs; all checkpoint hashes match the frozen manifest. Of 180 inner fits, two selected epoch 400 as best and 44 ran the full 400 epochs before termination, which is retained as a training-sufficiency caveat. The result supports teacher-forced prediction for new participants under the observed schedule distribution, not autonomous sequence generation or new-outcome-schedule generalization.

### 2026-10-19: Add ten frozen mac2B/M3 episode-sampling sensitivity fits

Modules: extend only the isolated Windows package `正式版网络代码/server_packages/belief_rnn_sampling_stability_windows/` with a separate `mac2b_m3_extra10` configuration, manifests, runner, diagnostics, reporting, and result-packaging entry points. Preserve the original three manifests, their 36-fit workflow, the locked audit, existing result paths, the M3 Stan program, autonomous-policy training, task environment, and manuscript text.

Reason: the original episode draw and three repeated draws showed inconsistent M3 convergence for mac2B. Ten additional draws are needed to estimate how often the predefined fit passes its convergence gate without selecting a favorable episode sample. This is a sampling-sensitivity analysis of the existing model, not a new model, model-selection exercise, or permission to discard failed fits.

Expected impact: freeze draws 20261010 through 20261019 using the original NumPy RNG and group-consumption order, retaining only the 30-network mac2B manifest for each draw. Fit only M3 with four chains, 2,000 warmup plus 2,000 sampling iterations, `adapt_delta=0.99`, `max_treedepth=14`, and Stan seed 13283435. Schedule at most four fits concurrently and three within-chain threads, for a maximum requested load of 48 logical cores. Store outputs only below `results/mac2b_m3_extra10/` and do not merge the prior three fits into the new primary summary.

Validation plan: prove that the new manifest generator reproduces the existing mac2B subsets for draws 20261002--20261004; require ten manifests, 30 distinct episodes and outcome sequences per draw, 120 trials per network, and binary action/outcome data. Force a fresh package-local `stan_threads=TRUE` M3 compilation, fail on any ineffective-thread warning, verify the ten-job/48-core dry run, support integrity-checked resume, and report every draw regardless of convergence. Retain the original clean gate (zero divergences and treedepth hits, maximum R-hat <= 1.05, minimum bulk ESS >= 400) and label stricter R-hat, tail ESS, and E-BFMI checks as explanatory.

Remaining risk: additional draws quantify but cannot remove model--data interaction, weak identification, or posterior-geometry problems. Parameter and trajectory differences involving non-clean fits must remain flagged as unsuitable for substantive interpretation. Ten draws provide a descriptive sensitivity estimate, not proof of invariance over all possible episode assignments.

### 2026-10-19: Run frozen Human RNNs as closed-loop autonomous generators

Completion result: the run generated 288,000 autonomous trial rows and 285,600 one-step counterfactual rows across all 40 cells. Every cell passed causal rollout checks, exact natural/actual-branch replay, and the damaged-input reverse control; the common outcome schedule differed from both prior schedules by at least 3,470 of 7,200 compared trials per group. The two actors consumed identical random-stream lengths. The independent formula audit found maximum raw-probability identity error below 4e-16, maximum ratio identity error below 3e-13, and zero validity-mask errors. All 5 human seeds in every group had negative mean alpha+ and alpha-, and all 5 optimal seeds in every group had positive mean alpha+ and alpha-. The sign pattern survived epsilon thresholds 0.005–0.05, although epsilon 0.05 excludes many optimal trials in saturated groups. Mean human-minus-optimal bet rate was -0.258 (mac1A), +0.395 (mac1B), +0.022 (mac2A), and -0.034 (mac2B). The full-range four-curve alpha figure, a display-only trial-20–119 zoom, and a pbet-versus-realized-bet figure were visually checked. Added `human_rnn/scripts/analyze_paired_autonomous_validation.py` and `human_rnn/scripts/plot_paired_autonomous_alpha_zoom.py` with separate analysis and zoom manifests.

### 2026-10-22: Exploratory mac2B/M3 posterior-median crossover analysis

Modules: add an independent server-side analysis entry for the existing `mac2B × M3` extra-ten episode-sampling results. It reads only `convergence_by_draw.csv` and `trajectory_by_draw.csv` and writes a new `trajectory_similarity_rhat105/` output directory. No Stan fit, frozen episode manifest, existing summary, or model result is modified.

Reason: among the ten additional fits, six have maximum R-hat no greater than 1.05 but only one passes the full predefined clean gate. The focused question is whether the posterior-median positive- and negative-feedback learning-rate curves geometrically cross in the same way across these six R-hat-qualified fits.

Expected impact: report crossover presence, count, first interpolated crossover trial, direction, and early/late ordering for each included draw. Plot the two learning-rate curves with their marginal 5%–95% intervals and plot their difference around zero. Pairwise correlations and RMSE are supplementary shape diagnostics only. The one fully clean fit is visually distinguished from the five ESS-low fits.

Validation plan: require unique draw/trial rows, identical trial indices across included draws, finite trajectory values, and at least two R-hat-qualified fits. Test sign changes, exact-zero contact handling, first-crossing interpolation, output schemas, and PNG/PDF creation on synthetic trajectories before server use.

Remaining risk: this is a post hoc exploratory analysis using an R-hat-only inclusion rule. Five of the expected six included fits have inadequate bulk ESS, so geometric crossover agreement cannot establish posterior stability or a reliable mechanism. Marginal trajectory intervals cannot determine the posterior probability that the within-draw learning-rate difference changes sign.

### 2026-11-09: Independent robustness audit of direct-actor counterfactual p-bet rates
