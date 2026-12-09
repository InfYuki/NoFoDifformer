# Finite-budget spectral-response approximation

本实验补全`sec:synthetic`。没有修改原模型或历史实验；比较范围是四个预先指定的标量目标、当前GELU MLP结构和优化预算，不直接检验节点分类准确率。

## 已预先固定的协议

- 目标：`sin(3μ)+0.5cos(5μ)`、`sin(2.3μ)+0.5cos(5.7μ)`、`sin(3μ²)`、`exp[-50(μ-1.1)²]`。
- 频率预算4/8/16/32，阶次K=1和K=2，谱层数L_K=1，Omega=50，delta_min=0.25。
- 固定谐波、冻结实现初始化、学习实现初始化、参数量精确匹配的两隐藏层GELU MLP。
- 十个配对seed（1..10）；三种base LR（0.003/0.01/0.03）；每个候选5000次Adam更新，不早停，weight_decay=0，cosine LR倍率从1降到0.01。
- 训练256点含端点，验证255个相邻训练点中点，测试4096个独立中点；三个位置网格不重合。每步训练的损失是各独立运行点均方误差之和，批处理没有参数或梯度共享。
- 每个候选从step 1、每25步和末步中以验证MSE选状态。每个目标/方法/N_f/K从十次重启的平均验证MSE选择一个LR，然后保留对应的全部十个运行评估测试网格。没有用测试分数选学习率、epoch、seed或主表预算。
- 主表预算在运行前固定为N_f=8，同时报告K=1和K=2；其他预算全部保留于补充表和曲线。
- 使用float64；native Linear默认初始化。三种谱方法共享相同的readout和alpha初值，冻结/学习频率初始数组相同；频率theta沿用实现的U[0,0.5)初始化。

## 参数匹配

学习组参数量为`P = N_f + 1 + K*(2*N_f + 3)`，其中N_f个theta和一个beta为频率参数；每阶包括常数输入系数、全部sin/cos系数、Linear bias和alpha。固定/冻结组有`K*(2*N_f+3)`个可训练参数；冻结组仍保存N_f+1个不参与优化的频率参数。

MLP复用`ablations.models.MatchedSpectralMLP`，根据宽度及三层bias开关精确匹配P，没有占位参数。这个匹配不是对所有可能MLP架构的穷举比较；全部实际宽度和bias开关见`parameter_counts.csv`。在MLP的N_f曲线中，N_f表示对应谱参数预算，不是MLP包含频率。

## 文件及用法

从原项目根目录执行；服务器训练Python为`/root/miniconda3/envs/diff/bin/python`。训练依赖项目原PyTorch环境；后处理依赖NumPy、Pandas、SciPy、Matplotlib以及`frequency_diagnostics/plotting.py`。

| 文件 | 作用 | 使用方法与状态 |
|---|---|---|
|`models.py`|原生编码器及MLP的独立批处理，精确参数计数|被runner调用；已与原生实现核对|
|`run.py`|训练、验证选择、真实checkpoint、曲线和测试预测|`python -m synthetic_approximation.run --nf 4 8 16 32 --steps 5000 --output <新的目录>`；已运行|
|`linear_reference.py`|固定/冻结字典的训练集最小二乘参考，rcond=1e-12|`python -m synthetic_approximation.linear_reference --input <实验目录>`；已完成，仅为补充求解器诊断|
|`finalize.py`|等待全预算完成，核验checkpoint，导出NumPy镜像并归档|`python -m synthetic_approximation.finalize --input <实验目录>`；已运行|
|`analyze.py`|核验选择过程、参数量和保存预测，计算完整结果及四组图|`python -m synthetic_approximation.analyze --input <records目录> --output <新的报告目录>`；已通过|
|`write_report.py`|从完整CSV生成已填小节、补充表、中英文解释|`python -m synthetic_approximation.write_report --analysis <报告目录>`；已应用|
|`integrate.py`|备份并安装完成的小节及四张PDF到修订稿|`python -m synthetic_approximation.integrate --analysis <报告目录> --manuscript-dir manuscript_revision/revised`；安装时保留原稿|

## 结果与核验

结果目录为`results_20261012/report`，真实记录为`results_20261012/records`，原始归档为`complete_records.tar.gz`。完成32个预算/阶次/方法条件、3840个学习率候选和1280个验证选中的测试运行；全部纳入结果，未丢弃不佳seed。

NumPy重算预测与原生float64预测的最大绝对差为5.00e-14。所有.pt和NumPy镜像哈希已核验；验证选点、LR选择、精确参数量和测试指标核验均通过。四组图导出PNG/PDF/SVG及论文尺寸版本，共24个文件。未执行单元测试，执行了授权范围内的训练和科学数值核验。LaTeX源文件已填写，未进行TeX编译。

最小二乘参考使用一个共享常数列，保持与原始常数输入、readout bias及alpha相同的函数跨度；只在训练网格求解，不参与主比较的匹配Adam预算。它用于识别有限步优化误差，不能当作经过认证的全局最优测试误差。

在项目根目录重新汇总：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m synthetic_approximation.analyze --input synthetic_approximation/results_20261012/records --output synthetic_approximation/results_20261012/report_regenerated
python -m synthetic_approximation.write_report --analysis synthetic_approximation/results_20261012/report_regenerated
```

训练/分析输出目录必须新建，防止覆盖。无需启动常驻服务。回退代码可移走本目录；论文回退请恢复`report/manuscript_before`中的文件并移走新增加的`synthetic_approximation_supplement.tex`及四个`fig/synthetic_*_paper.pdf`。原模型、频率诊断小节和历史消融不需回退。

科研试验助手skill沿用原有规则，本次没有明确的长期偏好反馈，因此没有修改skill文件。
