"""Fill the synthetic subsection and supplemental tables from audited results."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

TARGETS=('harmonic','off_grid','chirp','localized')
VARIANTS=('fixed_harmonic','frozen_initial','learned_initial','spectral_mlp')
NAMES=('Fixed harmonic','Frozen initialization','Learned frequencies','Parameter-matched MLP')


def cell(row,metric='test_rmse',bold=False):
    mean,sd=row[metric+'_mean'],row[metric+'_sd']
    exponent=math.floor(math.log10(mean)) if mean>0 else 0
    text=rf'({mean/10**exponent:.2f}\pm{sd/10**exponent:.2f})\times10^{{{exponent}}}'
    return '$'+(r'\mathbf{'+text+'}' if bold else text)+'$'


def paper_number(value):
    if 0 < abs(value) < .001:
        mantissa,exponent=f'{value:.2e}'.split('e')
        return '$'+mantissa+r'\times10^{'+str(int(exponent))+'}$'
    return '$'+f'{value:.3g}'+'$'


def tex_table(caption,label,headers,rows):
    return '\n'.join([r'\begin{table*}[t]',r'\centering',r'\caption{'+caption+'}',
        r'\label{'+label+'}',r'\small',r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{'+('l'*len(headers))+'}',r'\toprule',' & '.join(headers)+r'\\',
        r'\midrule',*rows,r'\bottomrule',r'\end{tabular}',r'\end{adjustbox}',r'\end{table*}'])


def get(frame,nf,k,mode,target):
    return frame[(frame.nf==nf)&(frame.k==k)&(frame.variant==mode)&(frame.target==target)].iloc[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,required=True)
    args=parser.parse_args();root=args.analysis
    audit=json.loads((root/'audit.json').read_text())
    assert audit['status']=='passed' and audit['selected_runs']==1280
    frame=pd.read_csv(root/'budget_summary.csv')
    reference=pd.read_csv(root/'linear_reference_summary.csv')
    counts=pd.read_csv(root/'parameter_counts.csv')
    compact=[]
    for k in (1,2):
        for mode,name in zip(VARIANTS,NAMES):
            cells=[]
            for target in TARGETS:
                row=get(frame,8,k,mode,target)
                best=min(get(frame,8,k,m,target).test_rmse_mean for m in VARIANTS)
                cells.append(cell(row,bold=row.test_rmse_mean==best))
            compact.append(' & '.join([str(k),name,*cells])+r'\\')
        compact.append(r'\addlinespace')
    table=tex_table('Held-out approximation RMSE at the prespecified compact budget $N_f=8$, for both '
        '$K=1$ and $K=2$. Mean $\\pm$ sample standard deviation over all ten validation-selected restarts; '
        'bold indicates the lowest observed mean in each order/target column. Full budget curves, maximum errors, '
        'and exact trainable/total parameter counts are in the supplement.',
        'tab:synthetic',['$K$','Readout','Harmonic','Off-grid','Chirp','Localized'],compact)
    gains=[get(frame,8,k,'spectral_mlp',t).test_rmse_mean/get(frame,8,k,'learned_initial',t).test_rmse_mean
           for k in (1,2) for t in TARGETS]
    off4=get(frame,4,1,'learned_initial','off_grid').test_rmse_mean
    off4fixed=get(frame,4,1,'fixed_harmonic','off_grid').test_rmse_mean
    off4frozen=get(frame,4,1,'frozen_initial','off_grid').test_rmse_mean
    local8=get(frame,8,1,'learned_initial','localized').test_rmse_mean
    local8fixed=get(frame,8,1,'fixed_harmonic','localized').test_rmse_mean
    local8frozen=get(frame,8,1,'frozen_initial','localized').test_rmse_mean
    chirp4one=get(frame,4,1,'fixed_harmonic','chirp').test_rmse_mean
    chirp4two=get(frame,4,2,'fixed_harmonic','chirp').test_rmse_mean
    fixedlarge=get(frame,32,2,'fixed_harmonic','localized').test_rmse_mean
    fixed32one=get(frame,32,1,'fixed_harmonic','localized').test_rmse_mean
    learned32one=get(frame,32,1,'learned_initial','localized').test_rmse_mean
    ls_off=get(reference,8,1,'fixed_harmonic','off_grid').test_rmse_mean
    ls_chirp=get(reference,8,2,'fixed_harmonic','chirp').test_rmse_mean
    protocol=r'''\subsection{Finite-Budget Spectral-Response Approximation}
\label{sec:synthetic}
We separated scalar-filter fitting from node classification using four prespecified targets on $[0,2]$: the harmonic response $\sin(3\mu)+0.5\cos(5\mu)$, the off-grid response $\sin(2.3\mu)+0.5\cos(5.7\mu)$, the chirp $\sin(3\mu^2)$, and the localized response $\exp[-50(\mu-1.1)^2]$. We compared fixed harmonic, frozen implemented initialization, learned implemented frequencies, and a parameter-matched two-hidden-layer GELU MLP at every $N_f\in\{4,8,16,32\}$ with $K=1$ and $K=2$. Fixed harmonic banks used unit frequencies $1,\ldots,N_f$; at $N_f=4$, frequency 5 in the harmonic target is outside that truncated bank. The spectral models retained all order readouts, their biases, and $\alpha_k$, with one additive spectral layer, $\Omega=50$, and $\delta_{\min}=0.25$. Frequency increments used the implemented $U[0,0.5)$ initialization; native PyTorch Linear defaults initialized this standalone fitting benchmark. The three spectral controls shared readout and $\alpha$ initializations for each seed. All models used float64.

We used 256 equally spaced training locations including both endpoints, 255 interstitial midpoints for validation, and a disjoint 4,096-point midpoint test grid. For every target/budget/order/method, ten paired seeds $1,\ldots,10$ were trained at each base learning rate in $\{0.003,0.01,0.03\}$. Every candidate received 5,000 Adam updates, zero weight decay, and the same cosine learning-rate multiplier decreasing from 1 to 0.01. Checkpoints were selected by minimum validation MSE among step 1, every 25 steps, and the final step. One base learning rate per target/budget/order/method was then chosen by mean validation MSE across all ten restarts. Only after freezing this choice were the ten selected states evaluated on the test grid. Thus the sweep contained 3,840 optimization candidates and 1,280 selected test evaluations; no restart was discarded or selected by test error. Batched independent runs were checked against the native encoder and MLP, and saved predictions reproduced RMSE and maximum absolute error.

The learned-frequency trainable budget was $P=N_f+1+K(2N_f+3)$, including frequency increments, one frequency bias, per-order weights and biases, and $\alpha_k$. The MLP used exactly $P$ active parameters through its hidden widths and bias choices. Fixed and frozen banks had $K(2N_f+3)$ trainable parameters; the frozen bank additionally stored $N_f+1$ nontrainable frequency parameters. Exact totals and MLP architectures are disclosed in the supplement. Table~\ref{tab:synthetic} shows the prespecified $N_f=8$ summary, with all ten restarts included and sample standard deviations ($\mathrm{ddof}=1$). Figures~\ref{fig:synthetic_frequency_budget} and~\ref{fig:synthetic_response_fits} show the full frequency-budget curves and a prespecified restart illustration. In the MLP curve, $N_f$ indexes its matched spectral parameter budget rather than an MLP frequency count.
'''
    interpretation=(f'At $N_f=8$, the learned-frequency model had lower mean test RMSE than the exactly parameter-matched '
        f'MLP for all eight target/order combinations; the ratios of MLP mean RMSE to learned mean RMSE ranged from '
        f'{min(gains):.1f} to {max(gains):.1f}. Frequency learning was particularly useful at small budgets: '
        f'for the off-grid target with $N_f=4,K=1$, its RMSE was {paper_number(off4)}, compared with '
        f'{paper_number(off4fixed)} and {paper_number(off4frozen)} for the fixed and frozen controls. For the localized target '
        f'at $N_f=8,K=1$, the corresponding means were {paper_number(local8)}, {paper_number(local8fixed)}, and {paper_number(local8frozen)}. '
        'These small-budget gains include flexible allocation beyond the truncated unit-frequency bank, '
        'and do not isolate irregular spacing from changes in frequency span. '
        f'The chirp also highlighted the order mechanism: increasing $K$ from 1 to 2 at $N_f=4$ reduced '
        f'the fixed-harmonic mean RMSE from {paper_number(chirp4one)} to {paper_number(chirp4two)}. This improvement does not require '
        'moving frequencies: $\\sin(3\\mu^2)$ is already a $K=2$ harmonic dictionary element. Increasing $K$ '
        'also increases parameter count, so this comparison is not a parameter-neutral order ablation. '
        f'Benefits were not uniform across budgets or targets: at $N_f=32,K=2$, even the fixed harmonic bank '
        f'fit the localized response with mean RMSE {paper_number(fixedlarge)}; at $N_f=32,K=1$, '
        f'its localized RMSE {paper_number(fixed32one)} was lower than the learned model\'s {paper_number(learned32one)}. '
        'Supplemental train-only least-squares fits '
        f'of the fixed bank at $N_f=8$ achieved off-grid RMSE {paper_number(ls_off)} for $K=1$ and chirp RMSE '
        f'{paper_number(ls_chirp)} for $K=2$, showing that finite-step optimization contributes materially to the primary '
        'errors. These observed advantages concern finite-budget fitting of these four targets with the tested GELU MLP '
        'and stated optimization protocol; '
        'they do not establish globally optimal approximation rates, a harmonic inability to fit non-periodic '
        'responses, or improvements in node-classification accuracy.')
    figures=r'''
\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{fig/synthetic_rmse_vs_frequency_budget_paper.pdf}
\caption{Held-out RMSE against frequency budget for all four targets and both orders. Lines show means over ten selected restarts; faint points show individual runs. MLP budgets are matched to the corresponding learned-frequency parameter counts.}
\label{fig:synthetic_frequency_budget}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{fig/synthetic_selected_response_fits_paper.pdf}
\caption{Predicted responses at the prespecified $N_f=8$, restart 1. Each curve uses its validation-selected learning rate and checkpoint; the dashed line is the target. These are individual selected states, not means of predictions.}
\label{fig:synthetic_response_fits}
\end{figure*}
'''
    (root/'subsection_synthetic.tex').write_text(protocol+'\n'+table+'\n'+figures+
        '\n\\textbf{Results and interpretation:} '+interpretation+'\n',encoding='utf-8')
    supplemental=[r'\section{Finite-Budget Approximation Details}',r'\label{apd:synthetic_details}',
        'All tables report mean $\\pm$ sample standard deviation across ten selected restarts. '
        'The primary four methods share restart counts and Adam update budgets; no test score enters model selection.']
    for metric,name in [('test_rmse','RMSE'),('test_max_error','maximum absolute error')]:
        for k in (1,2):
            rows=[]
            for nf in (4,8,16,32):
                for mode,title in zip(VARIANTS,NAMES):
                    rows.append(' & '.join([str(nf),title,*[cell(get(frame,nf,k,mode,t),metric) for t in TARGETS]])+r'\\')
                rows.append(r'\addlinespace')
            supplemental.append(tex_table(f'Full-budget held-out {name}, $K={k}$, including every tested frequency budget.',
                f'tab:synthetic_{metric}_k{k}',['$N_f$','Readout','Harmonic','Off-grid','Chirp','Localized'],rows))
    parameter_rows=[]
    for nf in (4,8,16,32):
        for k in (1,2):
            for mode,title in zip(VARIANTS,NAMES):
                row=counts[(counts.nf==nf)&(counts.k==k)&(counts.variant==mode)].iloc[0]
                architecture=None if pd.isna(row.mlp_architecture) else json.loads(row.mlp_architecture)
                desc='---' if architecture is None else '$'+r'\to'.join(str(x) for x in architecture['widths'])+'$; '+''.join('1' if b else '0' for b in architecture['bias'])
                parameter_rows.append(' & '.join([str(nf),str(k),title,str(row.trainable),str(row.total),desc])+r'\\')
    supplemental.append(tex_table('Exact parameter counts. MLP architecture lists layer widths and three bias flags '
        '(1 present, 0 absent). Every MLP parameter participates in computation; fixed harmonic frequencies are buffers.',
        'tab:synthetic_parameters',['$N_f$','$K$','Readout','Trainable','Total','MLP widths; biases'],parameter_rows))
    supplemental.append(r'\subsection{Fixed-Bank Linear Span Reference}'+'\n'
        'We additionally fitted the fixed and frozen dictionaries by float64 training-only least squares, '
        'with relative SVD cutoff $10^{-12}$. A single constant column removes exact repeated-constant redundancy '
        'without changing the response span. This is a separate solver diagnostic, not part of the matched Adam '
        'comparison. It is neither a certified global test-error optimum nor an infinite-frame test; coefficient '
        'norms and retained ranks are available in the raw reference CSV.')
    for k in (1,2):
        rows=[]
        for nf in (4,8,16,32):
            for mode,title in zip(VARIANTS[:2],NAMES[:2]):
                rows.append(' & '.join([str(nf),title,*[cell(get(reference,nf,k,mode,t)) for t in TARGETS]])+r'\\')
        supplemental.append(tex_table(f'Fixed-bank least-squares reference test RMSE, $K={k}$; '
            'a different solver from the primary Adam experiments.',f'tab:synthetic_linear_reference_k{k}',
            ['$N_f$','Readout','Harmonic','Off-grid','Chirp','Localized'],rows))
    for name,label,caption in (
        ('rmse_vs_parameter_count','fig:synthetic_parameter_budget','Held-out RMSE versus exact trainable parameter count. Fixed and frozen banks have fewer trainable parameters; each MLP exactly matches the corresponding learned-frequency model.'),
        ('max_error_vs_frequency_budget','fig:synthetic_maximum_error','Held-out maximum absolute error versus frequency budget. Means and individual selected restarts are displayed.')):
        supplemental.append(r'\begin{figure*}[t]'+'\n'+r'\centering'+'\n'
            r'\includegraphics[width=\linewidth]{fig/synthetic_'+name+'_paper.pdf}'+'\n'
            r'\caption{'+caption+'}\n'+r'\label{'+label+'}\n'+r'\end{figure*}')
    (root/'synthetic_approximation_supplement.tex').write_text('\n\n'.join(supplemental)+'\n',encoding='utf-8')
    chinese=(f'在预先指定的N_f=8预算下，可学习频率模型在四个目标、两个阶次的全部八个组合中，'
        f'平均测试RMSE均低于参数量精确匹配的MLP；MLP平均误差是学习组的{min(gains):.1f}—{max(gains):.1f}倍。'
        f'小预算下，N_f=4、K=1的离网格目标RMSE为{off4:.3g}，固定与冻结对照分别为{off4fixed:.3g}和{off4frozen:.3g}；'
        f'N_f=8、K=1的局部响应RMSE为{local8:.3g}，两个对照分别为{local8fixed:.3g}和{local8frozen:.3g}。'
        '小预算改善也包含超出截断单位频率范围的灵活配置，不能单独归因于不规则间距。'
        f'Chirp也体现了特征值幂次机制：N_f=4时，固定谐波组从K=1到K=2的RMSE由{chirp4one:.3g}降至{chirp4two:.3g}，'
        '因为sin(3μ²)已经包含在K=2的谐波字典中；该改善无需频率移动。K增加也增加参数量，不能解释为参数量不变的阶次消融。'
        f'优势并非覆盖所有预算和目标：N_f=32、K=2的固定谐波组也能以{fixedlarge:.3g}的RMSE拟合局部响应。'
        f'N_f=32、K=1时，其局部响应RMSE为{fixed32one:.3g}，低于学习组的{learned32one:.3g}。'
        f'固定频率库在N_f=8的最小二乘参考中，K=1离网格RMSE为{ls_off:.3g}，K=2 chirp RMSE为{ls_chirp:.3g}，'
        '说明主比较误差还包含有限步优化因素。结果支持这四个目标、所测试GELU MLP和指定优化协议下的有限预算拟合效率优势，'
        '不证明全局最优逼近率、不证明谐波无法逼近非周期响应，也不能直接推导节点分类准确率提升。')
    (root/'interpretation_bilingual.md').write_text('中文\n\n'+chinese+'\n\nEnglish\n\n'+interpretation+'\n',encoding='utf-8')
    lines=['# 有限预算谱响应逼近实验','',chinese,'','## 主文表：N_f=8，mean ± sample SD','',
        '| K | Readout | Harmonic RMSE | Off-grid RMSE | Chirp RMSE | Localized RMSE |',
        '|---|---|---|---|---|---|']
    for k in (1,2):
        for mode,title in zip(VARIANTS,NAMES):
            cells=[f'{get(frame,8,k,mode,t).test_rmse_mean:.4g} ± {get(frame,8,k,mode,t).test_rmse_sd:.3g}' for t in TARGETS]
            lines.append('| '+' | '.join([str(k),title,*cells])+' |')
    lines+=['','## 完整结果与复现','',
        '共32个预算/阶次/方法条件，3840个学习率候选运行，1280个验证选择后的测试运行，全部成功并纳入汇总。',
        '每个候选5000次更新；float64。主文表预先指定N_f=8，未根据测试结果挑选预算。',
        'N_f=4的固定谐波银行没有频率5，因此harmonic目标的该项本身包含截断预算限制。',
        '误差随预算不保证单调下降；MLP的精确匹配结构和有限步优化都可能影响这些曲线。',
        '所有比较均为当前优化预算下的拟合结果，没有将“最低均值”解释成统计显著性。','',
        '| 文件 | 含义 |','|---|---|',
        '|budget_summary.csv|全部128个目标/方法/阶次/预算组合的RMSE、最大误差及样本标准差|',
        '|selected_runs.csv|1280个选中运行，含学习率、epoch、验证误差、测试指标和参数量|',
        '|validation_candidates.csv|3840个候选的验证记录，未计算未选候选的测试指标|',
        '|parameter_counts.csv|精确可训练/总参数量及MLP宽度、bias flags|',
        '|linear_reference_runs.csv / linear_reference_summary.csv|640个固定银行线性最小二乘参考，仅为补充求解器诊断|',
        '|subsection_synthetic.tex|已填写主文小节、N_f=8表格及两张图引用|',
        '|synthetic_approximation_supplement.tex|全预算RMSE/最大误差表、参数量表、最小二乘参考及另两张图|',
        '|figures/|4组图，PNG/PDF/SVG及论文尺寸版本，共24个文件|',
        '|audit.json|选点、参数量、原生编码器、checkpoint及预测指标的一致性核验|','',
        '完整.pt、NumPy镜像、学习曲线和测试预测均保留在records及complete_records.tar.gz中。',
        '未修改原模型或历史结果；未执行单元测试，进行了本任务所需训练和数值核验。',
        '科研试验助手skill沿用已有长期规则，未作长期更新。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('SYNTHETIC_MANUSCRIPT_GENERATED',root)


if __name__=='__main__':
    main()
