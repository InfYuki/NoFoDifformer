"""Supplemental fixed-bank least-squares span diagnostic, not an Adam baseline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def target(x):
    return np.column_stack((np.sin(3*x)+.5*np.cos(5*x), np.sin(2.3*x)+.5*np.cos(5.7*x),
                            np.sin(3*x*x), np.exp(-50*(x-1.1)**2)))


def dictionary(x, omega, k):
    # Single constant column removes the exact repeated-constant redundancy.
    columns=[np.ones((len(x),1))]
    for order in range(1,k+1):
        phase=x[:,None]**order*omega
        columns.extend((np.sin(phase)/len(omega)**.5,np.cos(phase)/len(omega)**.5))
    return np.concatenate(columns,axis=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args()
    x=np.linspace(0,2,256,dtype=np.float64)
    v=(np.arange(255,dtype=np.float64)+.5)*(2/255)
    test=(np.arange(4096,dtype=np.float64)+.5)*(2/4096)
    rows=[]
    for nf in (4,8,16,32):
        assert json.loads((args.input/f'nf{nf:02d}/manifest.json').read_text())['status']=='complete'
        for k in (1,2):
            for mode in ('fixed_harmonic','frozen_initial'):
                directory=args.input/f'nf{nf:02d}_k{k}'/mode
                state=torch.load(str(directory/'initial.pt'),map_location='cpu')
                coefficients=[]
                for index in range(10):
                    if mode=='fixed_harmonic':
                        omega=state['omega'][index].numpy()
                    else:
                        omega=(50*torch.tanh((torch.cumsum(torch.nn.functional.softplus(state['theta'][index])+.25,dim=0)
                                             +state['beta'][index])/50)).numpy()
                    design=dictionary(x,omega,k)
                    coef,residual,rank,singular=np.linalg.lstsq(design,target(x),rcond=1e-12)
                    coefficients.append(coef)
                    val_error=dictionary(v,omega,k)@coef-target(v)
                    test_error=dictionary(test,omega,k)@coef-target(test)
                    for t,name in enumerate(('harmonic','off_grid','chirp','localized')):
                        rows.append({'nf':nf,'k':k,'variant':mode,'seed':index+1,'target':name,
                            'validation_mse':float(np.mean(val_error[:,t]**2)),
                            'test_rmse':float(np.sqrt(np.mean(test_error[:,t]**2))),
                            'test_max_error':float(np.max(np.abs(test_error[:,t]))),
                            'coefficient_l2':float(np.linalg.norm(coef[:,t])),
                            'rank':int(rank),'columns':design.shape[1],'relative_svd_tolerance':1e-12})
                np.savez_compressed(str(directory/'least_squares_coefficients.npz'),coefficients=np.stack(coefficients))
    report={'status':'complete','purpose':'linear span diagnostic; different solver and not part of matched Adam budgets',
        'fit':'training grid only, float64 numpy.linalg.lstsq, rcond=1e-12; no hyperparameter search',
        'constant_columns':'one shared constant; same function span as original per-order constants and biases',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'results':rows}
    (args.input/'linear_reference.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('LINEAR_SPAN_DIAGNOSTIC_COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    main()
