# Frequency trajectories and complete spectral responses

本目录补全论文 `sec:frequency_diagnostics`，不修改模型、已有消融记录或其他待补实验。

## 已完成状态（2026-10-12）

180/180次训练完成，保存并核验1,461个真实状态。完整float64响应与原生PyTorch编码器的最大绝对差为1.07e-14；所有状态未观察到float32频率碰撞。四组图均经过目视检查，导出PNG/PDF/SVG及论文尺寸版，共24个文件。未执行单元测试；执行了所需实验及科学数据核验。未进行TeX编译，本地没有可用TeX编译器。

- 汇总：`results_20261012/report/report.md`。
- 已填小节：`results_20261012/report/subsection_frequency_diagnostics.tex`；已安装到`manuscript_revision/revised/experiments_revised.tex`。
- 数据：`results_20261012/records`；对应归档`complete_records.tar.gz`的SHA-256已核验。
- 全模型checkpoint：服务器`/root/autodl-fs/Diff_former/runs/frequency_diagnostics_20261012`；轻量归档不包含`.pt`，服务器已逐个核验其SHA-256。
- 原稿备份：`results_20261012/report/manuscript_before`；安装记录为`manuscript_integration.json`。仅所请求的小节消除了pending，其余待补实验保持原状。

在原项目根目录重新生成报告（需要保留原消融记录目录）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m frequency_diagnostics.analyze --input frequency_diagnostics/results_20261012/records --original ablations/reports/controlled_20261010_104528_277010/experiment_results --output frequency_diagnostics/results_20261012/report_regenerated
python -m frequency_diagnostics.write_report --analysis frequency_diagnostics/results_20261012/report_regenerated
```

本轮学习频率有明显位移，但配对准确率差异经六数据集Holm校正后均不显著；不据此宣称频率学习带来普遍准确率收益。科研试验助手skill用于实验记录和解释约束，未新增长期skill经验。

## 预先固定的实验

- 六数据集、十个原消融配对 split、三个 bank：固定单位谐波、冻结实现初始化、可学习实现初始化；共 180 次训练。
- 复用 `ablations/results/controlled/20261010_104528_277010` 的配置、split、training seed、公共模块初值和优化预算。配置为 L_K=1、K=2、N_f=32、Omega=50、delta_min=0.25；各数据集均沿用原公共配置示例，没有额外调参。
- 最多 2000 epoch，patience=200；按最小验证交叉熵选择 checkpoint，之后计算一次测试准确率，用于本轮配对消融。频率/响应诊断不使用测试成绩选参。
- 保存初始状态、epoch 1/25/50/100/200/500/1000 的真实状态及验证获选状态。早停前未达到的 epoch 明确标为未到达，不复制最终状态。服务器保存全模型 `.pt` 和包含全部谱参数的 `.npz`。
- 新服务器 RTX 3090；旧实验是 RTX 3080 Ti。训练沿用旧环境 TF32 默认设置。设备改变后的实测结果单独记录，不覆盖历史消融。

## 数值定义

实际频率来自训练 dtype（float32）的保存数组。位移和单位整数网格距离均为逐频率平均绝对距离。最小 gap 使用压缩后的实际频率，gap CV 使用全部相邻间隔的总体标准差除以均值。仿射残差是对 n=1..N_f 的最小二乘 `omega_n=a+b*n` 拟合后的 RMS 残差，单位与频率相同。

对有界映射计算 `sech²(s/Omega)<1e-3` 的比例；固定谐波 buffer 绕过该映射，因此该项为 N/A。碰撞按原 float32 数组检查相邻相等及重复值。

字典矩阵在统一 float64 512 点 `[0,2]` 网格上采样，逐层拼接所有 K 阶的 `[1,sin(mu^k*omega)/sqrt(N_f),cos(mu^k*omega)/sqrt(N_f)]`，包括各阶重复常数列。本配置形状为 512×130。数值秩阈值为 `tau=1e-10*sigma_max`；非零奇异值仅指大于该阈值的值。另报告相对阈值 1e-8 和 1e-12 的秩，说明数值秩依赖容差。这些有限采样量不检验无限均匀密度条件或证明框架界。

完整响应包含所有谱 bank、所有阶次、readout 权重和 bias，以及 alpha。使用保存的 float32 物理频率和权重，在 float64 网格上重新评估，并与原生 PyTorch float64 编码器核对；原 GPU TF32 响应仍保留。该处理不改变训练或 checkpoint 选择。

能量为 `|h|²` 的复合梯形积分，三段为 `[0,2/3]`、`[2/3,4/3]`、`[4/3,2]`。分段边界不在 512 网格上时，对已采样能量密度线性插值，使三段积分之和等于全区间积分；不增加响应采样点。总变差为相邻响应绝对差之和；峰值位置是网格上最大 `|h|` 的最早位置。

各最终表格对十个验证获选 checkpoint 报告 mean ± sample SD（ddof=1）。不将同一个完整响应在多个层重复当作独立样本。

## 文件与使用方法

| 文件 | 作用 | 使用方法 |
|---|---|---|
| `run.py` | 三组配对训练与真正的 epoch 快照 | `python -m frequency_diagnostics.run --datasets cora --source-root <原消融六数据集根目录> --output-root <新目录>` |
| `reevaluate.py` | 保存原生 PyTorch float64 完整响应参考 | 六数据集训练结束后 `python -m frequency_diagnostics.reevaluate --input <新实验目录>` |
| `finalize_records.py` | 等待六数据集完成，核验全模型 checkpoint，打包轻量元数据 | `python -m frequency_diagnostics.finalize_records --input <新实验目录>` |
| `metrics.py` | 所有频率、字典和响应指标的明确定义 | 被分析入口调用；不依赖 PyTorch |
| `plotting.py` | 统一图形样式及PNG/PDF/SVG、论文尺寸导出 | 被分析入口调用；只依赖Matplotlib |
| `analyze.py` | 核验配对和真实 epoch、计算全部指标、生成论文图与 CSV | `python -m frequency_diagnostics.analyze --input <下载的新记录> --original <下载的原消融记录> --output <新报告目录>` |
| `write_report.py` | 从已核验CSV生成无pending的小节、补充表和中英文解释 | `python -m frequency_diagnostics.write_report --analysis <新报告目录>` |
| `integrate_manuscript.py` | 备份后将已完成小节、补充表和四张PDF安装到修订稿 | `python -m frequency_diagnostics.integrate_manuscript --analysis <新报告目录> --manuscript-dir manuscript_revision/revised` |

从项目根目录运行；训练使用原有 PyTorch/NumPy 环境，后处理需要 NumPy、Pandas、SciPy、Matplotlib。数值后处理建议设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`，避免小矩阵 SVD 过度使用线程。

所有输出选择新的目录；已有实验不覆盖。回退代码时可以移走本目录及新增论文片段；原训练源码与旧结果无需回退。
