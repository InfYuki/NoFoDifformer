"""Audit saved synthetic checkpoints, summarize every budget, and draw paper figures."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import erf

from frequency_diagnostics.plotting import save_figure, style_axis

TARGETS=('harmonic','off_grid','chirp','localized')
VARIANTS=('fixed_harmonic','frozen_initial','learned_initial','spectral_mlp')
NAMES=('Fixed harmonic','Frozen initialization','Learned frequencies','Matched MLP')
COLORS=('#666666','#D55E00','#0072B2','#009E73')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def values(x):
    return np.stack((np.sin(3*x)+.5*np.cos(5*x),np.sin(2.3*x)+.5*np.cos(5.7*x),
                     np.sin(3*x*x),np.exp(-50*(x-1.1)**2)))


def predict(state,index,nf,k,mode,x):
    if mode=='spectral_mlp':
        h=x[:,None]
        for i in range(3):
            h=h@state[f'w{i}'][index]
            if f'b{i}' in state:
                h=h+state[f'b{i}'][index]
            if i<2:
                h=.5*h*(1+erf(h/np.sqrt(2.)))
        return h.reshape(-1)
    omega=state['omega'][index] if mode=='fixed_harmonic' else 50*np.tanh(
        (np.cumsum(np.logaddexp(0,state['theta'][index])+.25)+state['beta'][index])/50)
    out=np.zeros(len(x))
    for order in range(k):
        phase=x[:,None]**(order+1)*omega
        feat=np.column_stack((np.ones(len(x)),np.sin(phase)/np.sqrt(nf),np.cos(phase)/np.sqrt(nf)))
        out+=state['alpha'][index,order]*(feat@state['weight'][index,order]+state['bias'][index,order])
    return out


def summarize(frame,keys,fields):
    rows=[]
    for key,block in frame.groupby(keys):
        row=dict(zip(keys,key));row['n']=len(block)
        assert len(block)==10
        for name in fields:
            row[name+'_mean']=float(block[name].mean())
            row[name+'_sd']=float(block[name].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    completion=json.loads((args.input/'completion.json').read_text())
    assert completion['status']=='complete' and completion['candidate_runs']==3840 and completion['selected_test_runs']==1280
    conversion=json.loads((args.input/'numpy_checkpoint_manifest.json').read_text())
    for item in conversion['files']:
        assert digest(args.input/item['file'])==item['sha256']
        assert digest(args.input/item['source_pt'])==item['source_pt_sha256']
    rows,candidates,counts,checks=[],[],[],[]
    predictions={}
    grid=(np.arange(4096,dtype=np.float64)+.5)*(2/4096)
    validation=(np.arange(255,dtype=np.float64)+.5)*(2/255)
    train=np.linspace(0,2,256)
    assert len(np.intersect1d(grid,train))==len(np.intersect1d(grid,validation))==0
    max_reconstruction=0.
    for nf in (4,8,16,32):
        manifest=json.loads((args.input/f'nf{nf:02d}/manifest.json').read_text())
        assert manifest['status']=='complete' and manifest['seeds']==list(range(1,11))
        assert manifest['steps']==5000 and manifest['compact_table_nf']==8 and manifest['dtype']=='float64'
        for k in (1,2):
            initial_states={}
            for mode in VARIANTS:
                root=args.input/f'nf{nf:02d}_k{k}'/mode
                audit=json.loads((root/'audit.json').read_text())
                assert audit['status']=='passed' and audit['native_encoder_max_error']<1e-9
                for file,sha in audit['files_sha256'].items():
                    assert digest(root/file)==sha,(root,file)
                selection=json.loads((root/'selection.json').read_text())
                chosen=np.asarray(selection['chosen_lr_index_by_target'])
                candidate_values=np.asarray(selection['validation_mse_by_lr_target_seed'])
                assert np.array_equal(chosen,np.argmin(candidate_values.mean(axis=2),axis=0))
                with np.load(root/'learning_curves.npz') as curves:
                    epochs=curves['epoch'];val=curves['validation_mse']
                    assert epochs[-1]==5000 and val.shape[1:]==(3,40)
                    assert np.allclose(val.min(axis=0).reshape(3,4,10),candidate_values,rtol=1e-14,atol=0)
                    best_epochs=epochs[val.argmin(axis=0)].reshape(3,4,10)
                    assert np.array_equal(best_epochs,np.asarray(selection['best_epochs_by_lr_target_seed']))
                for lr_index,lr in enumerate(selection['learning_rates']):
                    for t,target in enumerate(TARGETS):
                        for seed in range(1,11):
                            candidates.append({'nf':nf,'k':k,'variant':mode,'target':target,'seed':seed,
                                'lr':lr,'validation_mse':candidate_values[lr_index,t,seed-1],
                                'selected_epoch':int(best_epochs[lr_index,t,seed-1]),
                                'lr_selected':int(chosen[t])==lr_index})
                with np.load(root/'initial.npz') as saved:
                    initial_states[mode]={key:saved[key].copy() for key in saved.files}
                with np.load(root/'selected_states.npz') as saved:
                    state={key:saved[key].copy() for key in saved.files}
                if mode=='frozen_initial':
                    for key in ('theta','beta'):
                        assert np.array_equal(state[key],initial_states[mode][key])
                if mode=='fixed_harmonic':
                    assert np.array_equal(state['omega'],np.tile(np.arange(1,nf+1),(40,1)))
                with np.load(root/'test_predictions.npz') as saved:
                    assert np.array_equal(saved['grid'],grid)
                    truth,pred=saved['truth'].copy(),saved['prediction'].copy()
                assert np.allclose(truth,np.repeat(values(grid),10,axis=0),rtol=1e-13,atol=1e-14)
                result=json.loads((root/'results.json').read_text())
                assert len(result)==40
                for index,row in enumerate(result):
                    assert row['test_evaluations']==1
                    t=TARGETS.index(row['target']);seed=row['seed']
                    assert index==t*10+seed-1
                    rebuilt=predict(state,index,nf,k,mode,grid)
                    error=float(np.max(np.abs(rebuilt-pred[index])))
                    max_reconstruction=max(max_reconstruction,error)
                    assert np.allclose(rebuilt,pred[index],rtol=1e-10,atol=1e-10),(root,index,error)
                    metric=np.sqrt(np.mean((pred[index]-truth[index])**2))
                    assert np.isclose(metric,row['test_rmse'],rtol=1e-11,atol=1e-14)
                    assert np.isclose(np.max(np.abs(pred[index]-truth[index])),row['test_max_error'],rtol=1e-11,atol=1e-14)
                    expected_val=candidate_values[int(chosen[t]),t,seed-1]
                    assert np.isclose(row['validation_mse'],expected_val,rtol=1e-11,atol=1e-15)
                    rows.append(row)
                    predictions[(nf,k,mode,row['target'],seed)]=pred[index]
                count=selection['parameters']
                expected_trainable=(nf+1 if mode in ('learned_initial','spectral_mlp') else 0)+k*(2*nf+3)
                assert count['trainable']==expected_trainable
                counts.append({'nf':nf,'k':k,'variant':mode,'trainable':count['trainable'],'total':count['total'],
                               'mlp_architecture':json.dumps(count['architecture'])})
                checks.append({'nf':nf,'k':k,'variant':mode,'native_error':audit['native_encoder_max_error'],
                               'selection_sha256':digest(root/'selection.json')})
            for key in ('weight','bias','alpha'):
                assert np.array_equal(initial_states['fixed_harmonic'][key],initial_states['frozen_initial'][key])
                assert np.array_equal(initial_states['frozen_initial'][key],initial_states['learned_initial'][key])
            for key in ('theta','beta'):
                assert np.array_equal(initial_states['frozen_initial'][key],initial_states['learned_initial'][key])
    data=pd.DataFrame(rows)
    data.to_csv(args.output/'selected_runs.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(candidates).to_csv(args.output/'validation_candidates.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(counts).to_csv(args.output/'parameter_counts.csv',index=False,encoding='utf-8-sig')
    summary=summarize(data,['nf','k','variant','target'],['test_rmse','test_max_error','validation_mse','selected_epoch'])
    summary.to_csv(args.output/'budget_summary.csv',index=False,encoding='utf-8-sig')
    reference=json.loads((args.input/'linear_reference.json').read_text())
    assert reference['status']=='complete'
    ref=pd.DataFrame(reference['results'])
    ref.to_csv(args.output/'linear_reference_runs.csv',index=False,encoding='utf-8-sig')
    summarize(ref,['nf','k','variant','target'],['test_rmse','test_max_error','coefficient_l2','rank']).to_csv(
        args.output/'linear_reference_summary.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    figures=args.output/'figures';figures.mkdir()
    for name,metric,xfield,label in (
        ('rmse_vs_frequency_budget','test_rmse','nf','$N_f$'),
        ('rmse_vs_parameter_count','test_rmse','trainable_parameters','Trainable parameters'),
        ('max_error_vs_frequency_budget','test_max_error','nf','$N_f$')):
        fig,axes=plt.subplots(2,4,figsize=(13,6.5),layout='constrained')
        for i,k in enumerate((1,2)):
            for j,target in enumerate(TARGETS):
                ax=axes[i,j]
                for mode,title,color in zip(VARIANTS,NAMES,COLORS):
                    block=data[(data.k==k)&(data.target==target)&(data.variant==mode)]
                    means=block.groupby(xfield)[metric].mean()
                    ax.plot(means.index,means.values,'o-',color=color,label=title,markersize=3)
                    ax.scatter(block[xfield],block[metric],s=7,color=color,alpha=.15)
                ax.set_yscale('log');ax.set_xscale('log',base=2)
                if xfield=='nf':
                    ax.set_xticks([4,8,16,32],[4,8,16,32])
                ax.set_title(target.replace('_',' ').title()+f' ($K={k}$)')
                ax.set_xlabel(label)
                if j==0:ax.set_ylabel('Test RMSE' if metric=='test_rmse' else 'Test maximum error')
                style_axis(ax)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
        fig.suptitle('Means over ten restarts; faint dots show individual selected runs')
        save_figure(fig,figures,name)
    fig,axes=plt.subplots(2,4,figsize=(13,6.5),layout='constrained')
    for i,k in enumerate((1,2)):
        for j,target in enumerate(TARGETS):
            ax=axes[i,j]
            ax.plot(grid,values(grid)[j],color='black',linestyle='--',linewidth=1,label='Target')
            for mode,title,color in zip(VARIANTS,NAMES,COLORS):
                ax.plot(grid,predictions[(8,k,mode,target,1)],color=color,label=title,linewidth=.8)
            ax.set_title(target.replace('_',' ').title()+f' ($K={k}$)')
            ax.set_xlabel('Eigenvalue $\\mu$')
            if j==0:ax.set_ylabel('Response')
            style_axis(ax)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False)
    fig.suptitle('Prespecified illustration: $N_f=8$, restart 1, validation-selected states')
    save_figure(fig,figures,'selected_response_fits')
    audit={'status':'passed','candidate_runs':len(candidates),'selected_runs':len(rows),'conditions':len(checks),
        'max_numpy_native_prediction_error':max_reconstruction,'checks':checks,
        'verified':['all budgets and all ten restarts included','paired spectral coefficient initialization',
                    'frozen frequencies unchanged','validation-only LR and epoch selection',
                    'same optimizer-update budget for all candidates','exact MLP trainable parameter match',
                    'checkpoint SHA-256 and native encoder consistency','disjoint declared grids',
                    'test RMSE and maximum errors reproduced from saved predictions'],
        'source_sha256':{p.name:digest(p) for p in (Path(__file__),Path(__file__).parents[1]/'frequency_diagnostics/plotting.py')}}
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('SYNTHETIC_ANALYSIS_COMPLETE',len(rows),len(candidates),flush=True)


if __name__=='__main__':
    main()
