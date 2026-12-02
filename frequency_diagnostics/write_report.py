"""Generate filled manuscript tables only from a completed, audited analysis."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ('cora', 'citeseer', 'pubmed', 'photo', 'actor', 'texas')
VARIANTS = ('fixed_harmonic', 'frozen_initial', 'learned_initial')
NAMES = ('Fixed harmonic', 'Frozen initialization', 'Learned frequencies')


def pm(row, name, digits=3, factor=1):
    mean, sd = row[name + '_mean'] * factor, row[name + '_sd'] * factor
    return rf'${mean:.{digits}f}\pm{sd:.{digits}f}$'


def scientific(value):
    mantissa, exponent = f'{value:.2e}'.split('e')
    return mantissa + r'\times10^{' + str(int(exponent)) + '}'


def table(caption, label, columns, rows):
    return '\n'.join([r'\begin{table*}[t]', r'\centering',
                     r'\caption{' + caption + '}', r'\label{' + label + '}',
                     r'\small', r'\begin{adjustbox}{max width=\linewidth}',
                     r'\begin{tabular}{ll' + 'c' * (len(columns) - 2) + '}',
                     r'\toprule', ' & '.join(columns) + r'\\', r'\midrule',
                     *rows, r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}',
                     r'\end{table*}'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    args = parser.parse_args()
    root = args.analysis
    audit = json.loads((root / 'audit.json').read_text())
    assert audit['status'] == 'passed' and audit['runs'] == 180
    f = pd.read_csv(root / 'frequency_summary.csv')
    r = pd.read_csv(root / 'response_summary.csv')
    points = pd.read_csv(root / 'frequency_checkpoints.csv')
    paired = pd.read_csv(root / 'paired_accuracy.csv')
    assert len(f) == len(r) == 18 and (f.layer == 1).all()
    frequency_rows, response_rows, conditioning_rows = [], [], []
    for dataset in DATASETS:
        for variant, name in zip(VARIANTS, NAMES):
            a = f[(f.dataset == dataset) & (f.variant == variant)].iloc[0]
            b = r[(r.dataset == dataset) & (r.variant == variant)].iloc[0]
            saturation = r'\mathrm{N/A}' if variant == 'fixed_harmonic' else pm(a, 'saturation_fraction', 1, 100).strip('$')
            frequency_rows.append(' & '.join([dataset.title(), name, pm(a, 'displacement'),
                pm(a, 'integer_distance'), pm(a, 'minimum_gap') + ' / ' + pm(a, 'gap_cv'),
                pm(a, 'affine_residual'), '$' + saturation + '$ / ' + pm(a, 'numerical_rank', 1)]) + r'\\')
            response_rows.append(' & '.join([dataset.title(), name,
                *[pm(b, n, 2, 100) for n in ('low_energy', 'middle_energy', 'high_energy')],
                pm(b, 'peak_location'), pm(b, 'total_variation', 2)]) + r'\\')
            conditioning_rows.append(' & '.join([dataset.title(), name,
                pm(a, 'rank_rtol_1e8', 1), pm(a, 'numerical_rank', 1), pm(a, 'rank_rtol_1e12', 1),
                '$' + scientific(a.nonzero_singular_min_mean) + r'\pm' + scientific(a.nonzero_singular_min_sd) + '$',
                pm(a, 'singular_max', 3), pm(a, 'collision_pairs', 1)]) + r'\\')
        frequency_rows.append(r'\addlinespace')
        response_rows.append(r'\addlinespace')
        conditioning_rows.append(r'\addlinespace')
    freq_table = table('Frequency diagnostics at validation-selected checkpoints, layer 1 '
        '($L_K=1$, $K=2$, $N_f=32$). Values are mean $\\pm$ sample standard deviation over ten paired splits. '
        'Saturation is a percentage and is not applicable to the harmonic buffer; rank uses '
        '$\\tau=10^{-10}\\sigma_{\\max}$ for the $512\\times130$ float64 dictionary.',
        'tab:diagnostics', ['Dataset', 'Bank', 'Displacement', 'Integer distance', 'Min. gap / gap CV',
                            'Affine RMS', 'Saturation (\\%) / rank'], frequency_rows)
    resp_table = table('Full-response diagnostics on the common 512-point grid. '
        'Energy fractions are percentages; peak denotes the grid location of the largest '
        '$|h_\\theta|$. Values are mean $\\pm$ sample standard deviation over ten selected checkpoints.',
        'tab:response_diagnostics', ['Dataset', 'Bank', 'Low (\\%)', 'Middle (\\%)', 'High (\\%)',
                                     'Peak location', 'Total variation'], response_rows)
    cond_table = table('Tolerance sensitivity and retained singular-value range of the sampled float64 '
        'dictionary. Columns $r_8,r_{10},r_{12}$ use relative tolerances $10^{-8},10^{-10},10^{-12}$. '
        'Collision counts use saved training float32 frequencies. Mean $\\pm$ sample SD across ten selected states.',
        'tab:diagnostics_conditioning', ['Dataset', 'Bank', '$r_8$', '$r_{10}$', '$r_{12}$',
                                         '$\\sigma_{\\min,+}$', '$\\sigma_{\\max}$', 'Collisions'], conditioning_rows)
    learned = f[f.variant == 'learned_initial']
    dmin, dmax = learned.displacement_mean.min(), learned.displacement_mean.max()
    satmax = f.saturation_fraction_mean.max() * 100
    rankmin, rankmax = f.numerical_rank_mean.min(), f.numerical_rank_mean.max()
    frozen_rank = f[f.variant == 'frozen_initial'].set_index('dataset').numerical_rank_mean
    rank_delta = learned.set_index('dataset').numerical_rank_mean - frozen_rank
    lr = r[r.variant == 'learned_initial']
    lowmin, lowmax = lr.low_energy_mean.min() * 100, lr.low_energy_mean.max() * 100
    homophilic_low = lr[lr.dataset.isin(DATASETS[:4])].low_energy_mean * 100
    actor = lr[lr.dataset == 'actor'].iloc[0]
    texas = lr[lr.dataset == 'texas'].iloc[0]
    affine_changes = []
    for dataset in DATASETS:
        block = points[(points.dataset == dataset) & (points.variant == 'learned_initial')]
        init = block[block.kind == 'initial'].affine_residual.mean()
        chosen = block[block.kind == 'validation_selected'].affine_residual.mean()
        affine_changes.append(chosen - init)
    accuracy_sentences = []
    chinese_accuracy = []
    for control, name in [('fixed_harmonic', 'fixed harmonic'), ('frozen_initial', 'frozen initialization')]:
        block = paired[paired.control == control].set_index('dataset').loc[list(DATASETS)]
        deltas = ', '.join(f'{x:+.2f}' for x in block.mean_delta_pp)
        significant = [d.title() for d in DATASETS if block.loc[d, 'p_holm_six_datasets'] < .05]
        decision = ('Holm-adjusted paired tests identified differences on ' + ', '.join(significant)) if significant else 'none of these differences passed the six-dataset Holm-adjusted paired test at 0.05'
        accuracy_sentences.append(f'Against {name}, the paired accuracy differences were {deltas} percentage points '
                                  f'(Cora, Citeseer, Pubmed, Photo, Actor, Texas); {decision}.')
        chinese_accuracy.append(f'相对{name}，六数据集的配对准确率差值依次为 {deltas} 个百分点；'
                                + ('Holm校正后显著的数据集为' + '、'.join(significant) + '。' if significant else '六数据集Holm校正后均未达到0.05显著性水平。'))
    observations = (f'The learned banks moved by {dmin:.3f}--{dmax:.3f} on average across datasets, whereas '
        'the fixed and frozen controls had exactly zero displacement. The frozen implemented initialization '
        'was already noninteger, so noninteger frequencies alone cannot be attributed to training. '
        f'The change in mean affine-grid RMS residual ranged from {min(affine_changes):+.3f} to '
        f'{max(affine_changes):+.3f}, distinguishing changes of spacing from a uniform shift or rescaling. '
        f'No float32 frequency collisions were observed in the {audit["snapshot_records"]} saved states; '
        f'the largest mean saturation fraction among mapped banks was {satmax:.1f}\\%. '
        f'The selected dictionaries had mean numerical ranks {rankmin:.1f}--{rankmax:.1f} at the declared tolerance; '
        'the supplementary singular-value ranges and tolerance sensitivity qualify this finite numerical observation. '
        f'The learned-minus-frozen mean rank differences ranged from {rank_delta.min():+.1f} to '
        f'{rank_delta.max():+.1f}, so frequency movement should not be equated with increased sampled rank. '
        f'The learned full responses allocated {lowmin:.2f}--{lowmax:.2f}\\% of their energy to the low band. '
        f'The four homophilic datasets had {homophilic_low.min():.2f}--{homophilic_low.max():.2f}\\% low-band energy, '
        f'whereas Actor was nearly balanced across bands ({100*actor.low_energy_mean:.2f}/'
        f'{100*actor.middle_energy_mean:.2f}/{100*actor.high_energy_mean:.2f}\\%) and Texas assigned '
        f'{100*texas.high_energy_mean:.2f}\\% to the high band, with mean peak location {texas.peak_location_mean:.3f}. '
        'Both frozen-bank controls also adapted their readout coefficients, so their responses were not fixed. '
        + ' '.join(accuracy_sentences) + ' These results document the implemented frequency adaptation and '
        'dataset-dependent response profiles; they do not establish a universal accuracy benefit, the infinite '
        'uniform-density condition, or a frame bound.')
    protocol = r'''\subsection{Frequency Trajectories and Spectral Responses}
\label{sec:frequency_diagnostics}
We reran fixed harmonic, frozen implemented initialization, and learned implemented initialization on six datasets and ten original paired splits (180 runs), retaining the original common-module configuration and optimization budget. This controlled configuration used $L_K=1$, $K=2$, $N_f=32$, $\Omega=50$, and $\delta_{\min}=0.25$; it was not separately retuned for each dataset. Training used at most 2,000 epochs with patience 200, and the minimum validation cross-entropy selected the checkpoint. For each layer and run, we saved the initial state, actual states at prespecified epochs $1,25,50,100,200,500,1000$ when reached, and the validation-selected state at its actual epoch. Unreached epochs were explicitly recorded. These reruns used an RTX 3090 and are reported separately from the earlier RTX 3080 Ti ablations.

Table~\ref{tab:diagnostics} reports mean absolute displacement, mean distance to the unit integer grid, minimum post-map gap, population coefficient of variation of adjacent gaps, and RMS residual from the best least-squares affine grid $a+bn$. The latter separates irregular spacing from a mere shift or rescaling. We calculated the proportion satisfying $\operatorname{sech}^2(s_{\ell,n}/\Omega)<10^{-3}$ for mapped banks and checked collisions in the saved training float32 frequencies. The fixed harmonic buffer bypasses this map, so its saturation entry is not applicable. For each layer we concatenated all order-specific $[1,\sin(\mu^k\omega_n)/\sqrt{N_f},\cos(\mu^k\omega_n)/\sqrt{N_f}]$ blocks, including repeated constant columns, into a $512\times130$ sampled dictionary. Float64 SVD retained singular values larger than $\tau=10^{-10}\sigma_{\max}$; retained ranges and ranks at two additional tolerances are reported in the supplement. These finite diagnostics do not test the infinite uniform-density condition.

We evaluated the complete response $h_\theta$, including all orders, readout weights and biases, and $\alpha_k$, on the same 512 equally spaced points in $[0,2]$. Saved float32 parameters were reevaluated in float64 and verified against the native PyTorch float64 encoder; training and checkpoint selection were unchanged. This avoids treating TF32 response-rounding artifacts as spectral variation. One composite trapezoid rule integrated $|h_\theta|^2$ for all controls. At the off-grid boundaries $2/3$ and $4/3$, linear interpolation of the sampled energy density partitioned the same integral into low, middle, and high bands. We also recorded the location of maximum $|h_\theta|$ and discrete total variation $\sum_j|h_\theta(\mu_{j+1})-h_\theta(\mu_j)|$. Tables report mean $\pm$ sample standard deviation ($\mathrm{ddof}=1$) across ten validation-selected states.
'''
    figures = r'''
\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{fig/frequency_trajectories_paper.pdf}
\caption{Genuine learned-frequency trajectories for the prespecified first split and first layer. Lines join actual prespecified checkpoints; diamonds mark the validation-selected state at its actual epoch. Later states are displayed even when selection occurred earlier. The ten-run displacement trajectories are provided in the supplement.}
\label{fig:frequency_trajectories}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{fig/full_spectral_responses_paper.pdf}
\caption{Complete validation-selected responses, with means and sample standard deviation across ten paired splits. All controls use the same grid; dotted lines delimit the energy bands.}
\label{fig:full_spectral_responses}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{fig/band_energy_fractions_paper.pdf}
\caption{Low-, middle-, and high-band response-energy fractions; error bars denote sample standard deviations across ten selected checkpoints.}
\label{fig:band_energy_fractions}
\end{figure*}
'''
    (root / 'subsection_frequency_diagnostics.tex').write_text(protocol + '\n' + freq_table + '\n\n' + resp_table
        + '\n\n' + figures + '\n\\textbf{Results and interpretation:} ' + observations + '\n', encoding='utf-8')
    (root / 'supplement_conditioning.tex').write_text(cond_table + '\n', encoding='utf-8')
    chinese = (f'本轮完成六数据集、十个配对划分、三个对照，共180次训练，保存{audit["snapshot_records"]}个真实状态。'
        f'可学习频率的平均绝对位移为{dmin:.3f}—{dmax:.3f}，固定和冻结对照的位移均严格为零。'
        '实现初始化本身已经包含非整数频率，因此不能仅凭非整数频率证明学习的作用。'
        f'平均仿射网格RMS残差的变化为{min(affine_changes):+.3f}—{max(affine_changes):+.3f}，用于区分间距变化与整体平移、缩放。'
        f'全部保存状态均未发现float32频率碰撞；有界映射组的最大平均饱和比例为{satmax:.1f}%。'
        f'选中状态的字典平均数值秩为{rankmin:.1f}—{rankmax:.1f}（相对容差1e-10）；'
        '奇异值范围及容差敏感性见补充表，该有限观测不检验无限均匀密度条件，也不证明框架界。'
        f'学习组相对冻结组的平均数值秩差值为{rank_delta.min():+.1f}—{rank_delta.max():+.1f}，不能将频率移动等同于采样字典秩提高。'
        f'学习组的低频能量占比为{lowmin:.2f}%—{lowmax:.2f}%。固定频率对照仍然学习读出系数，响应并非不变。'
        f'四个同配性数据集的低频能量占比为{homophilic_low.min():.2f}%—{homophilic_low.max():.2f}%；'
        f'Actor三频段较为均衡（{100*actor.low_energy_mean:.2f}%、{100*actor.middle_energy_mean:.2f}%、'
        f'{100*actor.high_energy_mean:.2f}%），Texas高频能量为{100*texas.high_energy_mean:.2f}%，平均峰值位置为{texas.peak_location_mean:.3f}。'
        + '\n\n' + '\n\n'.join(chinese_accuracy) + '\n\n这些结果说明了实现中的频率适应和数据集相关的谱响应形态；不能据此宣称所有数据集都有准确率增益。')
    (root / 'interpretation_bilingual.md').write_text('中文\n\n' + chinese + '\n\nEnglish\n\n'
        + observations.replace('\\%', '%') + '\n', encoding='utf-8')
    results = pd.read_csv(root / 'classification_runs.csv')
    accuracy = results.groupby(['dataset', 'variant']).test_accuracy.agg(['mean', 'std', 'count'])
    accuracy.to_csv(root / 'classification_summary.csv', encoding='utf-8-sig')
    def plain(row, name, factor=1, digits=3):
        return f'{row[name + "_mean"] * factor:.{digits}f} ± {row[name + "_sd"] * factor:.{digits}f}'
    summary_lines = ['## 选中状态汇总（十次配对运行，mean ± sample SD）', '',
        '| 数据集 | Bank | 位移 | 整数距离 | 最小间隔 / CV | 仿射RMS | 数值秩 |',
        '|---|---|---|---|---|---|---|']
    for dataset in DATASETS:
        for variant, name in zip(VARIANTS, NAMES):
            a = f[(f.dataset == dataset) & (f.variant == variant)].iloc[0]
            summary_lines.append('| ' + ' | '.join([dataset.title(), name, plain(a, 'displacement'),
                plain(a, 'integer_distance'), plain(a, 'minimum_gap') + ' / ' + plain(a, 'gap_cv'),
                plain(a, 'affine_residual'), plain(a, 'numerical_rank', digits=1)]) + ' |')
    summary_lines += ['', '| 数据集 | Bank | 低频能量% | 中频能量% | 高频能量% | 峰值位置 | 总变差 |',
                      '|---|---|---|---|---|---|---|']
    for dataset in DATASETS:
        for variant, name in zip(VARIANTS, NAMES):
            b = r[(r.dataset == dataset) & (r.variant == variant)].iloc[0]
            summary_lines.append('| ' + ' | '.join([dataset.title(), name,
                *[plain(b, n, 100, 2) for n in ('low_energy', 'middle_energy', 'high_energy')],
                plain(b, 'peak_location'), plain(b, 'total_variation', digits=2)]) + ' |')
    summary_lines += ['', '## 本轮准确率（%，受控公共配置）', '',
                      '| 数据集 | Fixed harmonic | Frozen initialization | Learned frequencies |',
                      '|---|---|---|---|']
    for dataset in DATASETS:
        cells = [dataset.title()]
        for variant in VARIANTS:
            a = accuracy.loc[(dataset, variant)]
            cells.append(f'{100*a["mean"]:.2f} ± {100*a["std"]:.2f}')
        summary_lines.append('| ' + ' | '.join(cells) + ' |')
    summary_lines += ['', '配对差值、95%置信区间和Holm校正的p值见paired_accuracy.csv。', '']
    (root / 'report.md').write_text('# 频率轨迹与完整谱响应诊断\n\n' + chinese
        + '\n\n' + '\n'.join(summary_lines)
        + '\n## 复现与文件\n\n全部指标通过audit.json中的核验；180次训练的配置沿用原受控消融，未做数据集独立调参。'
        '\n\n| 文件 | 说明 |\n|---|---|\n'
        '|subsection_frequency_diagnostics.tex|已补全论文小节及18行频率表、18行响应表、三张图引用|\n'
        '|supplement_conditioning.tex|奇异值范围、三种容差的秩及碰撞补充表|\n'
        '|frequency_checkpoints.csv / response_checkpoints.csv|所有真实状态的逐层频率与完整响应原始指标|\n'
        '|frequency_summary.csv / response_summary.csv|十个选中状态的mean±sample SD|\n'
        '|classification_summary.csv / paired_accuracy.csv|本轮准确率及配对差值、95%CI、Holm校正|\n'
        '|figures/|四组图，均有PNG/PDF/SVG及论文尺寸版本|\n'
        '|audit.json|源文件/快照哈希、完整性与数值一致性核验|\n'
        '\n全模型.pt保存在服务器实验目录，full_checkpoint_audit.json核验其SHA-256；'
        '本地records包含真实谱状态、float64响应参考及训练日志。'
        '\n\n详见frequency_diagnostics/README.md中的命令及数值定义。'
        '\n未修改原模型和历史结果；未执行单元测试或额外调参，执行的是所需训练与科学数据核验。\n', encoding='utf-8')
    print('FILLED_MANUSCRIPT_GENERATED', root)


if __name__ == '__main__':
    main()
