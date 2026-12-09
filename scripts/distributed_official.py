"""Train on a replicated official spectral graph with torchrun and DDP."""

import argparse
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from models.nofo_experimental import optimizer_groups
from nofo_device import resolve_device
from scripts.official_data import DEFAULT_CACHE_ROOT, OFFICIAL_SPLITS, load_official_data, official_split_id
from scripts.train import LATENT_ARCHITECTURES, build_training_model
from utils import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(OFFICIAL_SPLITS), required=True)
    parser.add_argument('--cache-root', default=DEFAULT_CACHE_ROOT)
    parser.add_argument('--split-id', type=int)
    parser.add_argument('--backend', choices=('hccl', 'gloo'), default='hccl',
                        help='HCCL on Ascend NPUs or Gloo on CPU.')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--epoch', type=int, default=2000)
    parser.add_argument('--patience', type=int, default=300)
    parser.add_argument('--architecture', choices=('original', 'band_residual') + LATENT_ARCHITECTURES,
                        default='original')
    parser.add_argument('--optimization', choices=('original', 'freq_no_decay', 'unit_alpha', 'second_off'),
                        default='original')
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--nheads', type=int, default=2)
    parser.add_argument('--dim', type=int, default=16)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--nlayer', type=int, default=3)
    parser.add_argument('--tran_dropout', type=float, default=0.4)
    parser.add_argument('--feat_dropout', type=float, default=0.3)
    parser.add_argument('--prop_dropout', type=float, default=0.0)
    parser.add_argument('--norm', choices=('none',), default='none')
    parser.add_argument('--num_layers', type=int, default=1)
    parser.add_argument('--num_freq', type=int, default=8)
    parser.add_argument('--Omega', type=float, default=50.0)
    parser.add_argument('--delta_min', type=float, default=0.25)
    parser.add_argument('--weight_penalty', type=float, default=1e-4)
    args = parser.parse_args()
    try:
        official_split_id(args.dataset, args.split_id)
    except ValueError as error:
        parser.error(str(error))
    if min(args.epoch, args.patience, args.runs, args.nlayer, args.num_layers, args.k, args.nheads) < 1:
        parser.error('Epochs, patience, runs, layers, k and head count must be positive')
    if args.seed < 0 or args.seed + args.runs > 2**32:
        parser.error('All initialization seeds must be in [0, 4294967295]')
    if args.optimization == 'second_off' and args.architecture != 'original':
        parser.error('second_off requires the original architecture')
    return args


def check_replicas(args, graph, split, device):
    # Local cache paths may differ. All workers must use identical tensors, splits and training options.
    options = {key: value for key, value in vars(args).items() if key != 'cache_root'}
    digest = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for tensor in (*graph, *split):
        array = np.ascontiguousarray(tensor)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast('B'))
    local = torch.tensor(list(digest.digest()), dtype=torch.int32, device=device)
    reference = local.clone()
    dist.broadcast(reference, src=0)
    mismatch = (reference != local).to(torch.int32).sum(dtype=torch.int32).reshape(1)
    dist.all_reduce(mismatch)
    if mismatch.item():
        raise ValueError('Workers loaded different graph tensors, partitions or training options')


def train_run(args, run_index, device):
    rank, world_size = dist.get_rank(), dist.get_world_size()
    seed = args.seed + run_index
    split_id = official_split_id(args.dataset, args.split_id, run_index)
    graph, split = load_official_data(args.dataset, args.cache_root, split_id)
    check_replicas(args, graph, split, device)
    train, valid, test = split
    if len(train) < world_size:
        raise ValueError('Each worker needs at least one training node')
    nclass = int(graph[3].max()) + 1
    e, u, x, y = (tensor.to(device) for tensor in graph)
    del graph
    local_train = torch.as_tensor(train[rank::world_size].copy(), dtype=torch.long, device=device)
    if rank == 0:
        valid = torch.as_tensor(valid, dtype=torch.long, device=device)
        test = torch.as_tensor(test, dtype=torch.long, device=device)

    # Identical RNG seeds and full-graph forward shapes pair dropout draws across replicas.
    seed_everything(seed, device)
    model = build_training_model(args, nclass, x.shape[1], device)
    net = DistributedDataParallel(model, device_ids=None if device.type == 'cpu' else [device.index],
                                  find_unused_parameters=(args.architecture in LATENT_ARCHITECTURES
                                                          or args.optimization == 'second_off'))
    groups = optimizer_groups(model, args.weight_decay, no_decay_freq=args.optimization == 'freq_no_decay')
    optimizer = torch.optim.Adam(groups, lr=args.lr, weight_decay=args.weight_decay)
    best_loss, best_acc = math.inf, -1.
    loss_epoch = acc_epoch = 0
    stop = torch.zeros(1, device=device, dtype=torch.int32)
    if rank == 0:
        print(f'{args.dataset} seed={seed} split={split_id} nodes={len(y)} spectral_rank={e.numel()} '
              f'train_nodes={len(train)} world_size={world_size}', flush=True)

    for epoch in range(1, args.epoch + 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        logits = net(e, u, x)
        local_sum = F.cross_entropy(logits[local_train], y[local_train], reduction='sum')
        # DDP divides the reduced gradients by world_size, including for uneven shards.
        (local_sum * (world_size / len(train))).backward()
        optimizer.step()
        del logits, local_sum

        if rank == 0:
            model.eval()
            with torch.no_grad():
                logits = model(e, u, x)
                val_logits = logits[valid]
                val_loss = F.cross_entropy(val_logits, y[valid]).item()
                val_acc = (val_logits.argmax(1) == y[valid]).float().mean().item()
                if not math.isfinite(val_loss):
                    stop.fill_(2)
                else:
                    if val_loss < best_loss or val_acc > best_acc:
                        predictions = logits.argmax(1)
                        if val_loss < best_loss:
                            best_loss, loss_epoch, loss_predictions = val_loss, epoch, predictions
                        if val_acc > best_acc:
                            best_acc, acc_epoch, acc_predictions = val_acc, epoch, predictions
                    if epoch - loss_epoch >= args.patience:
                        stop.fill_(1)
                del logits, val_logits
        dist.broadcast(stop, src=0)
        decision = stop.item()
        if decision == 2:
            raise ValueError(f'Non-finite validation loss at epoch {epoch}')
        if decision:
            break

    if rank == 0:
        test_y = y[test]
        result = dict(dataset=args.dataset, seed=seed, split_id=split_id, epochs=epoch,
                      world_size=world_size, min_val_loss=best_loss, min_val_loss_epoch=loss_epoch,
                      max_val_accuracy=best_acc, max_val_accuracy_epoch=acc_epoch,
                      test_at_min_val_loss=(loss_predictions[test] == test_y).float().mean().item(),
                      test_at_max_val_accuracy=(acc_predictions[test] == test_y).float().mean().item())
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        return result


def main():
    args = parse_args()
    device = resolve_device(f'npu:{int(os.environ["LOCAL_RANK"])}' if args.backend == 'hccl' else 'cpu')
    dist.init_process_group(backend=args.backend)
    try:
        results = [train_run(args, index, device) for index in range(args.runs)]
        if dist.get_rank() == 0 and args.runs > 1:
            scores = [row['test_at_max_val_accuracy'] for row in results]
            print(json.dumps(dict(runs=args.runs, mean_test_at_max_val_accuracy=np.mean(scores),
                                  sample_std_test_at_max_val_accuracy=np.std(scores, ddof=1))), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
