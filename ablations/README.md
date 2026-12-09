# Controlled spectral ablations

本目录对应用户给定的七行消融表，沿用 `models/model_DTGFKAN.py` 的实际实现。
**当前状态：只添加代码和脚本，没有运行实验、测试、语法检查或环境安装；无实测准确率。**
科研实验助手 skill 已用于划分、比较公平性、记录和统计协议；未修改 skill 的长期默认规则。

## 运行前的配置与依赖

从项目根目录运行 Python 模块。使用现有训练环境中的 Python、PyTorch、NumPy；汇总另外需要 SciPy。
本入口不依赖 Optuna、torchmetrics 或 `utils.py` 导入时要求的 OGB/DGL。
输入为已经预处理的 `data/{cora,citeseer,pubmed,photo,actor,texas}.pt`，内容为 `(e,u,x,y)`；脚本不会重新下载或预处理数据。

`configs/*.json` 是**待确认的起始配置示例，不是六个数据集各自的验证最优配置**。
它们均沿用已有 `configs/cora_nlayer2_k2_nf32.json` 的配置，方便得到可直接编辑的完整字段。
正式主表应在开跑前把每个数据集的配置换成预先固定、仅依据验证集选出的公共设置。
不得把历史按测试分数选出的配置称为无偏验证选择。
也可以直接向 `--config` 传入自己已有的完整配置 JSON（支持直接字典或 `{"config": {...}}`）。

## 七个变体的精确定义

| CLI 名称 | 表格行 | 谱分支改变 |
|---|---|---|
| `fixed_harmonic` | Fixed harmonic bank | 所有层固定 `omega_n=n`；频率是 buffer；保留可训练 readout 和 alpha |
| `frozen_initial` | Frozen implemented initial bank | 保留原始 `rand(N_f)*0.5` 的 theta 和零 beta，经原实现 softplus/cumsum/tanh 得到频率；仅冻结 theta/beta |
| `learned_initial` | Learned bank, implemented initialization | 原始可训练频率机制；作为四组频率对照的参考 |
| `learned_harmonic` | Learned bank, harmonic initialization | 逆 softplus 与逆 tanh，使初始实际频率为整数谐波，再训练 theta/beta |
| `spectral_mlp` | Spectral MLP, parameter matched | `mu -> Linear -> GELU -> Linear -> GELU -> Linear -> h(mu)`；整个 MLP 的参数量精确等于参考 eig_encoder 加 alpha；用 Identity 替换 alpha |
| `single_additive` | Single additive spectral layer | `L_K=1`，`N_f=L_ref*N_ref`；保留 K；学习频率 |
| `matched_multiple` | Multiple layers, matched L_K K N_f | 默认 `L_K=2`，`N_f=L_ref*N_ref/2`；保留 K；可用 `--matched-layers 3` 改为三层 |

四个频率对照保留相同的 readout/alpha 初值。每个 split、每个 candidate 均先构建参考模型，复制公共模块的初始权重，再修改目标谱分支。
模型构造完成后重新设定训练 seed，避免谱分支的不同随机数消耗改变训练 dropout 流。
主表固定 `nlayer, hidden_dim, nheads`、特征编码器、线性差分注意力、门控、FFN、三个 dropout、优化器及训练预算。
`dim` 沿用原谱编码器的偶数校验；实际字典宽度由 `N_f` 决定。

注意：原模型的多个谱层重新读取同一个 `mu`，输出相加，不是递归复合 KAN。
七行不是七个必然不同的网络：若参考 `L_K=1`，`single_additive` 与 `learned_initial` 相同；若参考设置已经等于 matched 设置，`matched_multiple` 也与参考相同。
深度两行保持 `L_K K N_f` **精确相同**，不是精确参数匹配；不整除时直接报错，不做偷偷取整。

谐波两行要求 `Omega>N_f` 且 `0<=delta_min<1`。学习谐波初始化在 float64 下反算，然后检查 float32 实际误差不超过 `1e-5`。
MLP 使用两层隐藏层，通过整数宽度和 bias 开关求解参数预算；每个参数都参与前向计算，没有占位参数。
谱 MLP 仍然经过 `U diag(h(mu)) U^T`，不替换节点分类器或公共模块。
实际注意力是仓库的 `Q(K^T V)` 线性版本；本任务没有将其改写为论文中的双 softmax 注意力。运行记录明确标明实际类名。

## 主表：固定公共配置，十组配对划分

所有命令会训练模型；本次编写过程中没有执行这些命令。

单个数据集、全部七行：

```powershell
python -m ablations.run --dataset cora --config ablations/configs/cora.json --output-dir ablations/results/controlled/cora
```

六数据集串行执行、记录控制台日志并自动导出表格：

```powershell
powershell -ExecutionPolicy Bypass -File ablations/run_all.ps1 --output-root ablations/results/controlled_batch
```

Linux / Bash：

```bash
PYTHON_BIN=/path/to/env/bin/python bash ablations/run_all.sh --output-root ablations/results/controlled_batch
```

默认 `--cuda 0 --epoch 2000 --patience 200`；CPU 用 `--cuda -1`。
每次选择新的输出目录，保护已有 checkpoint 和日志。默认 seed 为 1–10，training seed 为 `1000000+split_seed`。
`run.py` 可用 `--variants learned_initial frozen_initial` 仅运行指定变体；汇总不全时不会产生部分均值冒充正式表格。
`run_all.py` 可用 `--datasets cora texas` 限定数据集；自动报告其余列为 `\pending`。

首次生成划分时精确沿用 `utils.get_split` 普通数据集算法：每类取 `round(0.6N/C)`，余下随机选 `round(0.2N)` 验证节点，剩余测试。
这是历史类均衡训练抽样，实际比例未必恰好是 60/20/20。所有变体读取同一份已保存索引；校验无重复、无交集、完整覆盖且三个集合非空；记录实际每类数量。
若要读取之前搜索保存的精确划分：

```powershell
python -m ablations.run --dataset cora --config ablations/configs/cora.json --split-dir runs/nofo_optuna/cora --output-dir ablations/results/controlled/cora_saved
```

批量入口的等价选项是 `--split-root runs/nofo_optuna`（其下有六个数据集目录）。
新生成的划分位于 `<output>/splits/split_XX/split.npz`，后续可把 `<output>/splits` 传给 `--split-dir`。

## 附录：每个变体独立验证选参

先冻结同一候选列表；默认 24 个随机候选，与现有搜索范围一致，所有变体预算相同。
列表在所有 split 复用，每个 variant、每个 split 独立选择获胜配置。
生成器支持 `--seed` 和 `--matched-layers`；使用三层匹配时，生成与运行的层数必须一致。

```powershell
python -m ablations.make_candidates --output ablations/candidates24.json --trials 24 --seed 2026
python -m ablations.run_all --protocol retuned --candidates ablations/candidates24.json --output-root ablations/results/retuned_batch
```

`--config-dir` 的六份文件在 retuned 模式作为预先固定的参考配置记录，实际每个 trial 使用 `--candidates` 中的完整配置。
也可自行写完整配置列表传入；所有变体使用完全同一候选列表。
每个 trial 的 checkpoint 按最小 validation cross-entropy 选择；候选间按获选 checkpoint 的验证准确率最大、验证损失最小、候选编号最早选择。
只对每个 split 的获选模型计算一次 test；未获选候选不保存 test 分数。
发生失败会保存异常并停止，不删除失败 trial、不临时追加候选，不把 retuned 混入主表。
训练损失与已有固定配置入口一致：cross entropy，Adam weight decay；不额外启用原类中未被训练入口调用的 `weight_penalty`。

## 汇总与参数报告

```powershell
python -m ablations.summarize --input ablations/results/controlled_batch --output ablations/reports/controlled
python -m ablations.summarize --input ablations/results/retuned_batch --output ablations/reports/retuned --protocol retuned
```

默认要求六列、七行、每格 seeds 1–10 完整；拒绝失败实验、重复结果、源码版本混用、配对划分/数据/训练种子不一致、不同训练预算或环境，以及主表不同公共初值或配置。
`--allow-incomplete` 仅用于阶段报告，未满十组的单元格保持 `\pending`，不对部分结果求正式均值。
汇总输出包括：

| 文件 | 内容 |
|---|---|
| `accuracy_table.csv` / `accuracy_table.tex` | 七行六列的 accuracy (%)，mean ± sample SD（ddof=1）；LaTeX 需 booktabs，阶段报告的 pending 宏由手稿定义 |
| `summary.json` | 每格准确率均值、样本标准差、双侧 Student-t 95% 区间 |
| `parameters_per_split.csv` | 附录实际谱 trainable/total、整网 trainable/total 参数量、参考预算、L/K/N_f、公共初值 hash |
| `selected_configs.json` | 每个 split 实际获选配置，及 MLP 隐藏宽度和 bias 开关 |
| `paired_statistics.json` | Learned−Fixed、Learned−Frozen、Learned harmonic−Fixed 的逐 split 百分点差值、95% t 区间、双侧配对 t 检验及每家族六数据集 Holm 校正 |

学习谱分支计数（含 alpha）：`P_spec=L_K[N_f+1+K(2N_f+2)]+K`。
固定谐波的频率 buffer 不计入参数；Frozen 保留已冻结 Parameter，因此分别报告 stored total 和 trainable。
不要将 `L_K K N_f` 一致解释成参数量或计算量一致；结果比较仍以实际计数为准。

每次运行还保存不可变源码快照、源码/数据/配置 hash、环境/设备/命令、split、每 epoch train/validation 日志、每 trial 配置/初值计数/最佳验证 checkpoint、初始化与最佳谱频率/读出/响应、唯一获选 test 预测和准确率。
`spectral_*.npz` 保存各层真实参数以及完整 `h(mu)` 的 512 点 `[0,2]` 响应；不把同一终点频率重复标为多个 epoch。
若因环境中断导致 manifest 保持 running，汇总会拒绝它；本版本不提供原目录续跑，修复后使用新输出目录。

## 文件说明与使用表

以下文件均已添加，未运行、未验证；没有修改生产训练入口，也无需启动服务。

| 文件 | 说明 | 使用方法 |
|---|---|---|
| `__init__.py` | Python 包入口 | 用 `python -m ablations.<module>` 调用 |
| `models.py` | 七组消融、谐波逆初始化、精确参数匹配 MLP、参数和初值记录 | 由 run.py 导入；变体见上表 |
| `protocol.py` | 配置验证、配对划分、seed、hash、谱快照 | 由实验入口导入 |
| `configs/{dataset}.json`（六份） | 可编辑起始配置示例，未做验证选参 | 主表开跑前固定每数据集公共设置 |
| `run.py` | 单数据集训练/独立调参 | `python -m ablations.run --dataset cora --config ablations/configs/cora.json --output-dir <新目录>` |
| `make_candidates.py` | 冻结同预算调参候选 | `python -m ablations.make_candidates --output ablations/candidates24.json` |
| `run_all.py` | 六数据集串行训练、日志和汇总 | `python -m ablations.run_all --output-root <新目录>` |
| `run_all.ps1` | Windows 包装脚本 | `powershell -ExecutionPolicy Bypass -File ablations/run_all.ps1 --cuda 0` |
| `run_all.sh` | Linux/Bash 包装脚本 | `PYTHON_BIN=/path/to/python bash ablations/run_all.sh --cuda 0` |
| `summarize.py` | 主表/附录、配对统计、结果完整性核验 | `python -m ablations.summarize --input <运行目录> --output <新报告目录>` |
| `.gitignore` | 忽略运行产物和候选文件 | Git 自动读取；当前工作区尚无 Git 仓库 |
| `README.md` | 完整协议、限制、文件与命令说明 | 本文件 |

回退方式：本次仅新增 `ablations` 文件，停止自行启动的实验后可移走本目录恢复原项目；需要保留时先备份结果和配置。未提供或执行测试脚本，符合本次“不需要进行测试”的要求。
