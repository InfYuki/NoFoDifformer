"""Prespecified synthetic approximation sweep; test grid used only after selection."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from synthetic_approximation.models import BatchedModel, VARIANTS, native, parameters

TARGETS = ('harmonic', 'off_grid', 'chirp', 'localized')
LEARNING_RATES = (.003, .01, .03)
SEEDS = tuple(range(1, 11))


def targets(x):
    return torch.stack((torch.sin(3*x) + .5*torch.cos(5*x),
                        torch.sin(2.3*x) + .5*torch.cos(5.7*x),
                        torch.sin(3*x*x), torch.exp(-50*(x-1.1)**2)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def check_native(batch, state, x, nf, k, mode, index):
    m = native(nf, k, mode, 1).to(x.device)
    m.load_state_dict(batch.native_state(state, index))
    with torch.no_grad():
        reference = m(x)
        reference = (reference[0] if isinstance(reference, list) else reference).reshape(-1)
        observed = batch(x)[index]
        error = (reference - observed).abs().max().item()
        assert torch.allclose(reference, observed, rtol=1e-11, atol=1e-11), (mode, error)
    return error


def train_condition(root, nf, k, mode, steps, device):
    directory = root / f'nf{nf:02d}_k{k}' / mode
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    seeds = list(SEEDS) * len(TARGETS)
    x = torch.linspace(0, 2, 256, dtype=torch.float64, device=device)
    v = (torch.arange(255, dtype=torch.float64, device=device) + .5) * (2 / 255)
    y, vy = targets(x).repeat_interleave(10, dim=0), targets(v).repeat_interleave(10, dim=0)
    batches = [BatchedModel(nf, k, mode, seeds, device) for _ in LEARNING_RATES]
    counts = parameters(nf, k, mode)
    for batch in batches:
        assert sum(p.numel() for p in batch.parameters() if p.requires_grad) // 40 == counts['trainable']
        assert sum(p.numel() for p in batch.parameters()) // 40 == counts['total']
    native_errors = []
    for batch in batches:
        native_errors.append(check_native(batch, batch.state_dict(), x, nf, k, mode, 0))
    torch.save(batches[0].state_dict(), str(directory / 'initial.pt'))
    initial = {key: tensor.clone() for key, tensor in batches[0].state_dict().items()}
    assert all(all(torch.equal(initial[key], other.state_dict()[key]) for key in initial) for other in batches[1:])
    optimizer = torch.optim.Adam([{'params': [p for p in b.parameters() if p.requires_grad], 'lr': lr}
                                  for b, lr in zip(batches, LEARNING_RATES)], weight_decay=0.)
    best_values = [torch.full((40,), float('inf'), dtype=torch.float64, device=device) for _ in batches]
    best_steps = [torch.zeros(40, dtype=torch.long, device=device) for _ in batches]
    best_states = [{key: tensor.detach().clone() for key, tensor in b.state_dict().items()} for b in batches]
    curve_epochs, train_curves, val_curves = [], [], []
    for epoch in range(1, steps + 1):
        # Same cosine schedule and number of Adam updates for every independent run.
        factor = .01 + .99 * (1 + math.cos(math.pi * (epoch - 1) / max(steps - 1, 1))) / 2
        for group, lr in zip(optimizer.param_groups, LEARNING_RATES):
            group['lr'] = lr * factor
        optimizer.zero_grad(set_to_none=True)
        loss = sum(((batch(x, 'train') - y)**2).mean(dim=1).sum() for batch in batches)
        if not torch.isfinite(loss):
            raise FloatingPointError((nf, k, mode, epoch))
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == steps:
            tr, va = [], []
            with torch.no_grad():
                for index, batch in enumerate(batches):
                    value = ((batch(v, 'validation') - vy)**2).mean(dim=1)
                    changed = value < best_values[index]
                    best_values[index] = torch.minimum(value, best_values[index])
                    best_steps[index] = torch.where(changed, torch.full_like(best_steps[index], epoch), best_steps[index])
                    for key, tensor in batch.state_dict().items():
                        shape = (40,) + (1,) * (tensor.ndim - 1)
                        best_states[index][key] = torch.where(changed.reshape(shape), tensor, best_states[index][key])
                    tr.append(((batch(x, 'train') - y)**2).mean(dim=1).cpu().numpy())
                    va.append(value.cpu().numpy())
            curve_epochs.append(epoch)
            train_curves.append(tr)
            val_curves.append(va)
        if epoch % 1000 == 0:
            print('EPOCH',nf,k,mode,epoch,flush=True)
    candidate_values = np.stack([value.cpu().numpy().reshape(4, 10) for value in best_values])
    chosen_lr = np.argmin(candidate_values.mean(axis=2), axis=0)
    selection = {'nf': nf, 'k': k, 'variant': mode, 'learning_rates': list(LEARNING_RATES),
                 'chosen_lr_index_by_target': chosen_lr.tolist(),
                 'validation_mse_by_lr_target_seed': candidate_values.tolist(),
                 'best_epochs_by_lr_target_seed': [s.cpu().numpy().reshape(4, 10).tolist() for s in best_steps],
                 'rule': 'minimum mean validation MSE across all ten restarts, separately for each target',
                 'parameters': counts, 'steps_per_candidate': steps, 'elapsed_seconds': time.perf_counter()-started}
    # Freeze selection before creating or evaluating the held-out test grid.
    write(directory / 'selection.json', selection)
    torch.save([{key: tensor.cpu() for key,tensor in state.items()} for state in best_states],
               str(directory / 'candidate_selected_states.pt'))
    np.savez_compressed(str(directory / 'learning_curves.npz'), epoch=np.asarray(curve_epochs),
                        train_mse=np.asarray(train_curves), validation_mse=np.asarray(val_curves))
    selected = {key: torch.cat([best_states[int(chosen_lr[t])][key][t*10:(t+1)*10]
                               for t in range(4)], dim=0) for key in initial}
    batch = batches[0]
    batch.load_state_dict(selected)
    # Cache depends on the bank; rebuild after replacing states.
    batch.cache.clear()
    for index in range(40):
        native_errors.append(check_native(batch, selected, v, nf, k, mode, index))
    torch.save({key:tensor.cpu() for key,tensor in selected.items()}, str(directory / 'selected_states.pt'))
    test_x = (torch.arange(4096, dtype=torch.float64, device=device) + .5) * (2 / 4096)
    truth = targets(test_x).repeat_interleave(10,dim=0)
    with torch.no_grad():
        prediction = batch(test_x, 'test')
        errors = prediction - truth
        rmse = torch.sqrt((errors**2).mean(dim=1)).cpu().numpy()
        maximum = errors.abs().max(dim=1).values.cpu().numpy()
        selected_val = ((batch(v, 'validation') - vy)**2).mean(dim=1).cpu().numpy()
    rows = []
    for t,target in enumerate(TARGETS):
        lr_index = int(chosen_lr[t])
        for i,seed in enumerate(SEEDS):
            index = t*10+i
            assert np.isclose(selected_val[index], candidate_values[lr_index,t,i],rtol=1e-10,atol=1e-15)
            rows.append({'nf':nf,'k':k,'variant':mode,'target':target,'seed':seed,
                'selected_lr':LEARNING_RATES[lr_index], 'selected_epoch':int(best_steps[lr_index][index].item()),
                'validation_mse':float(selected_val[index]),'test_rmse':float(rmse[index]),
                'test_max_error':float(maximum[index]),'test_evaluations':1,
                'trainable_parameters':counts['trainable'],'total_parameters':counts['total']})
    np.savez_compressed(str(directory/'test_predictions.npz'), grid=test_x.cpu().numpy(),
                        truth=truth.cpu().numpy(), prediction=prediction.cpu().numpy())
    write(directory/'results.json',rows)
    write(directory/'audit.json',{'status':'passed','native_encoder_max_error':max(native_errors),
        'independent_runs_per_lr':40,'learning_rate_candidates':3,'test_selected_runs':40,
        'selection_sha256':digest(directory/'selection.json'), 'files_sha256':{
            p.name:digest(p) for p in directory.iterdir() if p.is_file() and p.name!='audit.json'}})
    print('CONDITION_COMPLETE',nf,k,mode,'seconds',round(time.perf_counter()-started,1),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--nf',type=int,nargs='+',default=[4,8,16,32])
    parser.add_argument('--steps',type=int,default=5000)
    args=parser.parse_args()
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    device=torch.device('cuda')
    for nf in args.nf:
        scope=root/f'nf{nf:02d}'
        scope.mkdir(exist_ok=False)
        manifest={'status':'running','nf':nf,'k_values':[1,2],'targets':list(TARGETS),
            'variants':list(VARIANTS),'seeds':list(SEEDS),'learning_rates':list(LEARNING_RATES),
            'steps':args.steps,'checkpoint_epochs':'1 and every 25 optimizer steps, including final step',
            'dtype':'float64','optimizer':'Adam, zero weight decay, cosine LR multiplier 1 to .01',
            'frequency_map':{'Omega':50.,'delta_min':.25,'layers':1,'theta_initial':'U[0,.5)'},
            'linear_initialization':'native PyTorch Linear defaults; spectral readouts and alpha paired across three bank controls',
            'loss':'sum over independent runs of mean squared error over 256 points; no gradient sharing',
            'train_grid':'linspace(0,2,256), endpoints included','validation_grid':'2*(arange(255)+.5)/255',
            'test_grid':'2*(arange(4096)+.5)/4096, created after validation-only selection',
            'compact_table_nf':8,'torch':torch.__version__,'python':platform.python_version(),
            'device':torch.cuda.get_device_name(0),'source_sha256':{
                str(p):digest(p) for p in [Path(__file__),Path(__file__).with_name('models.py'),
                                          Path('ablations/models.py'),Path('models/model_DTGFKAN.py')]}}
        write(scope/'manifest.json',manifest)
        for k in (1,2):
            for mode in VARIANTS:
                train_condition(root,nf,k,mode,args.steps,device)
        manifest['status']='complete'
        write(scope/'manifest.json',manifest)
        print('BUDGET_COMPLETE',nf,flush=True)


if __name__=='__main__':
    main()
