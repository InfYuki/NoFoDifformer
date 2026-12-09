# 超参数搜索与验证分数敏感性

`analyze_search.py` 读取 `scripts.tune_nofo` 生成的十个 split 的 24-trial 搜索记录，核验冻结候选及验证选参规则，生成 PNG/PDF/SVG 和可复核 CSV。

```powershell
python hyperparameters/analyze_search.py --input hyperparameters/results_20261010/complete_records/search_records --output <新目录>/analysis
```

默认要求六数据集完整，无失败 trial。阶段报告可加 `--allow-incomplete`，但不能作为完整搜索结果。

分析对象是随机搜索中各参数与验证分数的探索性关联，包含 split 中心化边际趋势、留一 split 的随机森林分组置换关联、二参数分组和搜索进度。
测试分数不参与敏感性分析，也不读取旧的 `nofo_top3_test` 选参结果。所有图可直接导出，但论文应注明分析来自随机搜索，不将其描述成固定其他参数后的单变量因果敏感性。

本任务发现服务器原先仅有 Cora、Citeseer、Pubmed 的完整搜索；Photo、Actor、Texas 已按原源码与原预算补跑完成。
补跑三进程共享一张 GPU，随机状态各自独立；性能评价协议一致，但耗时不用于硬件效率比较。

另有三个代表数据集的验证集单参数扫描，使用三个配对划分、固定基准配置及相同公共模块初值：

```bash
python -m hyperparameters.controlled_sensitivity --output runs/controlled_sensitivity
python -m hyperparameters.plot_controlled --input <下载的扫描目录> --output <新报告目录>
```

`controlled_sensitivity.py` 根据完整 Optuna 验证获选记录选择固定基准；扫描 K、N_f、L_K、Omega、delta_min，未完成 Texas 搜索时等待，不使用测试分数。
`plot_controlled.py` 核验每次只改变一个参数、公共初值配对和最佳验证 checkpoint，再输出 PDF/SVG/PNG、原始 CSV 与报告。
基准取值复用同一次训练，所以 153 条曲线描述记录对应 108 次不同训练；没有重复评估测试集。
训练期间可能调整 GPU 作业调度，train_seconds 只记录 wall time，不用于效率比较。

## 文件与使用方法

| 文件 | 作用 | 使用方法 / 状态 |
|---|---|---|
| `analyze_search.py` | 核验六数据集随机搜索记录，输出边际趋势、预测关联、搜索进度和交互分组图 | 运行上面的分析命令；需要 numpy、pandas、matplotlib、scipy、scikit-learn |
| `controlled_sensitivity.py` | 在 Cora/Pubmed/Texas 做固定其他参数的验证集扫描 | 在项目根目录以 `python -m` 运行；需要原项目训练环境、数据和完整搜索记录；输出目录必须不存在 |
| `plot_controlled.py` | 核验受控扫描，计算配对差值及区间，生成论文图 | 在项目根目录以 `python -m` 运行；输出目录必须不存在 |
| `audit_data.py` | 将当前数据与源码哈希和搜索 manifest 比较 | 服务器运行 `python -m hyperparameters.audit_data --output runs/input_audit.json` |
| `collect_records.py` | 收集全部完成记录和服务器源码，排除大 checkpoint | 服务器运行 `python -m hyperparameters.collect_records --analysis-root runs/hparam_analysis_20261010 --wait`；无 `--wait` 时不等待未完成实验 |
| `summarize_results.py` | 合并已经核验的搜索和受控分析，生成完整报告与中英文描述 | `python -m hyperparameters.summarize_results --root hyperparameters/results_20261010` |
| `results_20261010/` | 本次下载的原始记录、CSV、报告与图表 | 最终报告中的链接指向已核验的完整结果；阶段预览文件不作为正式结果 |

原有补跑入口仍为 `scripts/run_dataset_optuna.sh`，未改动模型或 Optuna 训练源码：

```bash
PYTHON_BIN=/root/miniconda3/envs/diff/bin/python CUDA_ID=0 TRIALS=24 bash scripts/run_dataset_optuna.sh photo
```

`photo` 可换成 `actor` 或 `texas`。已有完成记录不要重复覆盖；本次实验均已完成，无需再次启动。
图名后缀 `_paper` 是约 7.2 英寸宽的论文排版版本，PDF 嵌入字体，SVG 保留可编辑文字。

最终交付见 `results_20261010/完整分析报告.md`：六数据集 1440 个完整 trial，以及三代表数据集的 108 次受控训练。
`analysis/` 有 11 组图，`controlled_analysis/` 有 4 组图；每组包含展示版和论文版的 PNG/PDF/SVG。
