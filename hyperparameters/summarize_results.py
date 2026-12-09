"""Assemble the audited search and controlled-scan reports for this task."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import pandas as pd

DATASETS = ('cora', 'citeseer', 'pubmed', 'photo', 'actor', 'texas')
PARAMETERS = ('k', 'num_freq', 'num_layers', 'Omega', 'delta_min')
NAMES = {'k': 'K', 'num_freq': 'N_f', 'num_layers': 'L_K',
         'Omega': 'Omega', 'delta_min': 'delta_min'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    summary = json.loads((root / 'analysis/summary.json').read_text(encoding='utf-8'))
    audit = json.loads((root / 'controlled_analysis/audit.json').read_text(encoding='utf-8'))
    input_audit = json.loads((root / 'input_audit.json').read_text(encoding='utf-8'))
    assert all(r['status'] == 'complete' and r['trials'] == 240 and r['selected_splits'] == 10
               for r in summary['inventory'])
    assert len(summary['inventory']) == 6 and input_audit['status'] == 'passed'
    assert audit['status'] == 'passed' and audit['actual_training_runs'] == 108
    assert set(audit['manifests']) == {'cora', 'pubmed', 'texas'} and audit['test_evaluations'] == 0
    estimates = pd.read_csv(root / 'controlled_analysis/controlled_estimates.csv')
    raw = pd.read_csv(root / 'controlled_analysis/controlled_raw_results.csv')
    spans = estimates.groupby(['dataset', 'parameter']).mean_delta_pp.agg(lambda x: x.max() - x.min()).unstack()
    spans[list(PARAMETERS)].to_csv(root / 'controlled_sensitivity_spans.csv', encoding='utf-8-sig')
    lines = ['# 超参数搜索补全与敏感性分析', '',
             '已找回 Cora、Citeseer、Pubmed 的历史完整记录，补完原先缺失的 Photo、Actor、Texas。',
             '六个数据集各 10 个划分、每划分 24 个候选，共 1440 个成功 trial、60 个验证获选配置；无失败 trial。',
             '另完成 Cora、Pubmed、Texas 的三个配对划分单参数扫描，共 108 次不同训练，复用基准后对应 153 条描述记录。', '',
             '## 实验协议与可复核性', '',
             '- 延续原 `scripts/tune_nofo.py` 和搜索空间；实际为 Optuna 管理的预生成冻结随机候选，不是自适应 TPE 搜索。',
             '- 每个划分单独选参：最大验证准确率，平分时最小验证损失，再平分时较小 trial 编号；训练 checkpoint 按最小验证损失选择。',
             '- 所有搜索均为最多 2000 epoch、patience=200、split seeds=1..10、search seed=2026。',
             '- 六个缓存数据文件以及模型、训练器、utils 的 SHA-256 均与各自原始 manifest 一致；核验结果见 `input_audit.json`。',
             '- 补跑环境：Python 3.9.23、Torch 1.8.1+cu111、Optuna 5.0.0、RTX 3080 Ti。历史记录没有 GPU 型号，不能补造。',
             '- 并发作业共享 GPU，期间做过自动恢复的短时调度探查；wall time 不作为效率比较指标。',
             '- 敏感性全部来自验证分数；不读取 `nofo_top3_test`，受控扫描不执行测试集评价。', '',
             '## 搜索结果', '',
             '下表为十个划分分别验证选参后的测试均值和样本标准差。它不同于一个固定配置重复十次的结果，也不自动替代论文原有主实验表。', '',
             '| 数据集 | Trial / 获选划分 | 验证均值 (%) | 测试均值 ± SD (%) |',
             '|---|---:|---:|---:|']
    by_dataset = {row['dataset']: row for row in summary['selected_results']}
    for dataset in DATASETS:
        row = by_dataset[dataset]
        lines.append(f"| {dataset.title()} | 240 / 10 | {row['mean_validation_percent']:.2f} | {row['mean_test_percent']:.2f} ± {row['sample_sd_test_percent']:.2f} |")
    lines += ['', '## 受控敏感性：适合正文的主要结果', '',
              '固定基准由十个验证获选完整配置的众数确定；并列时按该配置的平均获选验证分数，再按配置字符串确定。每个数据集固定一个基准。',
              '每次仅改变一个谱参数，使用 split seeds 1、2、3，同一 split 复制相同公共模块初值并重新设置相同训练随机种子。',
              '谱参数按原实现重新初始化；改变频率数、通道数或层数也改变谱容量，因而结果同时包含容量与优化变化。', '',
              '表中为各参数取值的平均验证准确率最大值减最小值，单位为百分点 (pp)。', '',
              '| 数据集 | K | N_f | L_K | Omega | delta_min |', '|---|---:|---:|---:|---:|---:|']
    for dataset in ('cora', 'pubmed', 'texas'):
        lines.append('| ' + dataset.title() + ' | ' + ' | '.join(f'{spans.loc[dataset, p]:.2f}' for p in PARAMETERS) + ' |')
    lines += ['',
              '- Cora：五个谱参数的均值跨度为 0.49–1.05 pp；本次基准附近对取值变化的表现较平稳，K=3、N_f=8 分别取得对应单参数扫描的最高均值。',
              '- Pubmed：均值跨度为 0.25–0.93 pp，频率数和谱层数的跨度约 0.40 pp；增加谱容量未带来单调提升。',
              '- Texas：均值跨度为 2.70–3.60 pp，相比前两者呈现更大的观察敏感性；N_f=4、L_K=2、Omega=100、delta_min=0.25 在本次各单参数扫描中均值最高，K=2/3/5 均值相同。',
              '- Texas 每个验证划分只有 37 个节点：单 split 一个节点约 2.70 pp，三个 split 均值的一个节点变化约 0.90 pp。多数配对区间较宽，因此这些均值排序不能证明显著优势或普遍最优。',
              '- 主概览图只画三划分配对均值；各数据集图保存 95% 配对 t 区间。没有做多重比较校正。', '',
              '![受控谱参数敏感性](controlled_analysis/figures/controlled_spectral_sensitivity_paper.png)', '',
              '## 随机搜索关联：适合补充材料', '',
              '使用全部 1440 个 trial 的验证准确率，先按 split 中心化，再对参数取值求 split 平均，避免把划分难度直接当作参数效应。',
              '其他参数同时变化，因此边际趋势和二参数分组均为探索性关联，不能替代固定其他参数的扫描。',
              '分组置换图使用留一 split 交叉验证随机森林；数值是置换后验证分数预测 MAE 的增量，保留负值，不是因果贡献百分比。', '',
              '| 数据集 | 随机搜索中跨度最大的三个谱参数 (pp) | 代理 MAE / 零预测 MAE (pp) |',
              '|---|---|---:|']
    weak = []
    for row in summary['findings']:
        ranked = sorted(((p, row['marginal_spread_pp'][p]) for p in PARAMETERS), key=lambda x: -x[1])
        names = '、'.join(f'{NAMES[p]} {value:.2f}' for p, value in ranked[:3])
        a, b = row['surrogate_model_mae_pp'], row['zero_baseline_mae_pp']
        lines.append(f"| {row['dataset'].title()} | {names} | {a:.2f} / {b:.2f} |")
        if a >= b:
            weak.append(row['dataset'].title())
    lines += ['', '代理拟合未优于零预测基线的数据集：' + ('、'.join(weak) if weak else '无') + '。这些数据集的置换排序解释有限。',
              '在本次代理分析中，Cora 和 Actor 的特征 dropout、Citeseer 的 Transformer 循环次数及 weight decay、Photo 的 attention/FFN dropout 显示较大的预测关联。谱参数的置换数值整体较小；这仅描述所考察搜索空间中的增量预测信息，不能据此推断谱模块没有贡献。',
              '`dim` 在本次所有候选中均显式设置 `num_freq`，因而不改变架构，只经过偶数检查；其关联不能解释成谱宽度效应。', '',
              '## 参数与实现对应', '',
              '| 符号 | 代码字段 | 实现含义 | 扫描取值 |', '|---|---|---|---|',
              '| K | k | 使用 lambda^1 到 lambda^K 的谱读出通道数 | 1, 2, 3, 5 |',
              '| N_f | num_freq | 每个 bank 的可学习频率数 | 4, 8, 16, 32 |',
              '| L_K | num_layers | 独立谱 bank 相加的层数；不是将前一层输出输入下一层的串联深度 | 1, 2, 3 |',
              '| Omega | Omega | tanh 频率压缩的尺度及绝对值上界 | 50, 100 |',
              '| delta_min | delta_min | 压缩前正频率增量的下界；压缩后不保证相邻实际频率仍相差该值 | 0.05, 0.25, 0.5 |', '',
              '## 论文描述建议（中英文）', '',
              '中文：为评估谱参数的敏感性，我们在 Cora、Pubmed 和 Texas 上进行单参数扫描，在三个配对划分内固定其他超参数及公共模块初值。Cora 和 Pubmed 的平均验证准确率在所考察取值间的跨度分别为 0.49–1.05 和 0.25–0.93 个百分点，表明模型在这些基准配置附近对谱参数变化表现出较平稳的响应。Texas 上的对应跨度为 2.70–3.60 个百分点，说明合适的谱配置更依赖数据集。增加频率数或谱层数并未带来单调提升，提示该模型能够以较紧凑的谱配置获得有竞争力的验证表现。由于仅使用三个划分，这些趋势应结合配对区间解释，不视为统计显著或普遍最优的证据。', '',
              'English: To assess sensitivity to spectral hyperparameters, we conduct one-factor scans on Cora, Pubmed, and Texas while fixing the remaining hyperparameters and pairing common-module initialization across three splits. The ranges of mean validation accuracy across the examined values are 0.49–1.05 percentage points on Cora and 0.25–0.93 on Pubmed, indicating relatively stable responses near the selected reference configurations. The corresponding ranges on Texas are 2.70–3.60 percentage points, suggesting greater dataset dependence in the choice of spectral settings. Increasing the frequency count or the number of additive spectral banks does not yield monotonic improvements, indicating that compact spectral configurations can achieve competitive validation performance. These trends should be interpreted together with the paired uncertainty intervals, given the limited number of splits, and do not establish statistical significance or universal optimality.', '',
              '英文图注：Controlled sensitivity to spectral hyperparameters on Cora, Pubmed, and Texas. Each curve shows the mean validation-accuracy difference from a fixed dataset-specific reference across three paired splits. One parameter varies at a time; the remaining hyperparameters and common-module initial weights are fixed within each split. Per-dataset plots with 95% paired t intervals are provided separately. Test scores are not used in the sensitivity analysis.', '',
              '## 文件说明与复现', '',
              '| 路径 | 内容 / 用法 |', '|---|---|',
              '| `analysis/figures/*_paper.*` | 六数据集边际关联、分组置换、搜索进度、二参数分组；PNG/PDF/SVG |',
              '| `controlled_analysis/figures/*_paper.*` | 受控均值概览及三个数据集的配对区间曲线；PNG/PDF/SVG |',
              '| `analysis/*.csv` | 全部验证 trial、逐 split 获选配置、所有关联及折次指标 |',
              '| `controlled_analysis/*.csv` | 153 条扫描描述及每个参数取值的配对估计、实际谱参数量 |',
              '| `complete_records/` | 服务器完整元数据、日志、谱参数快照及源代码；大 checkpoint 仍保留在服务器 |',
              '| `input_audit.json` / `controlled_analysis/audit.json` | 数据源码哈希与受控扫描核验 |',
              '| `../README.md` | 所有新增脚本的用途和命令 |', '',
              '从项目根目录重新生成（输出目录必须是新的）：', '', '```bash',
              'python hyperparameters/analyze_search.py --input hyperparameters/results_20261010/complete_records/search_records --output <新目录>/analysis',
              'python -m hyperparameters.plot_controlled --input hyperparameters/results_20261010/complete_records/controlled_scan --output <新目录>/controlled_analysis',
              '```', '',
              '服务器原始搜索：`/root/autodl-fs/Diff_former/runs/nofo_optuna/{dataset}`。',
              '本次受控扫描：`/root/autodl-fs/Diff_former/runs/hparam_analysis_20261010/controlled_scan`。',
              '研究实验助手技能沿用既有记录与报告规范，本次未调整其长期默认做法。']
    (root / '完整分析报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'pandas', 'matplotlib', 'scipy', 'scikit-learn')}
    (root / 'local_analysis_environment.json').write_text(json.dumps(versions, indent=2) + '\n')
    print('Complete report assembled', flush=True)


if __name__ == '__main__':
    main()
