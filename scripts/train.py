import argparse
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from models.nofo_experimental import ExperimentalGrokFormer, optimizer_groups
from models.nofo_latent import CANDIDATES as LATENT_ARCHITECTURES, build_candidate as build_latent
from models.nofo_multiscale import build_candidate as build_multiscale
from nofo_device import accelerator_backend, add_device_arguments, device_from_args
from scripts.official_data import DEFAULT_CACHE_ROOT, load_official_data, official_split_id
from utils import get_split, init_params, seed_everything
from tqdm import tqdm
import scipy.stats  # 添加这一行导入

def get_graph_fourier_basis_from_edges(e, num_nodes):
    """
    e: [2, E] 张量，边的索引
    num_nodes: 节点数 N
    return: U (傅里叶基), Lambda (特征值)
    """
    # 构建邻接矩阵 A
    A = torch.zeros((num_nodes, num_nodes))
    for i, j in e.t():
        A[i, j] = 1
        A[j, i] = 1  # 无向图

    D = torch.diag(A.sum(dim=1))
    # 对称归一化拉普拉斯
    D_inv_sqrt = torch.linalg.inv(torch.sqrt(D))
    L = torch.eye(num_nodes) - D_inv_sqrt @ A @ D_inv_sqrt

    # 特征分解
    Lambda, U = torch.linalg.eigh(L)
    return U, Lambda



def build_training_model(args, nclass, nfeat, device):
    architecture = getattr(args, 'architecture', 'original')
    optimization = getattr(args, 'optimization', 'original')
    config = dict(
        nlayer=args.nlayer, hidden_dim=args.hidden_dim, dim=args.dim, nheads=args.nheads, k=args.k,
        num_layers=args.num_layers, num_freq=args.num_freq, Omega=args.Omega, delta_min=args.delta_min,
        residual=True, weight_penalty=args.weight_penalty, tran_dropout=args.tran_dropout,
        feat_dropout=args.feat_dropout, prop_dropout=args.prop_dropout, norm=args.norm,
    )
    if architecture == 'original':
        net = ExperimentalGrokFormer(nclass, nfeat, disable_second_term=optimization == 'second_off',
                                     **config).to(device)
        net.apply(init_params)
    else:
        if optimization == 'second_off':
            raise ValueError("second_off is only implemented for the original attention operator")
        builder = build_multiscale if architecture == 'band_residual' else build_latent
        net = builder(architecture, config, nclass, nfeat, device)
    if optimization == 'unit_alpha':
        with torch.no_grad():
            net.alpha.weight.div_(net.alpha.weight.norm().clamp_min(1e-12))
    return net


def main_worker(args, run_index=0):
    if args.epoch < 1:
        raise ValueError("epoch must be positive")
    device = device_from_args(args)
    seed_everything(int(args.seed), device)
    split_id = official_split_id(args.dataset, getattr(args, 'split_id', None), run_index)
    if split_id is not None:
        graph, split = load_official_data(args.dataset, getattr(args, 'cache_root', DEFAULT_CACHE_ROOT), split_id)
        e, u, x, y = graph
        print(f"{args.dataset}: seed={args.seed}, official_split={split_id}, "
              f"nodes={x.size(0)}, spectral_rank={e.numel()}")
    else:
        e, u, x, y = torch.load('data/{}.pt'.format(args.dataset), map_location='cpu')
        y = y.argmax(dim=1) if y.ndim > 1 and y.size(1) > 1 else y.reshape(-1)
    nclass = int(y.max().item()) + 1
    if split_id is None:
        split = get_split(args.dataset, y, nclass, args.seed)
    train, valid, test = (torch.as_tensor(i, dtype=torch.long, device=device) for i in split)
    e, u, x, y = e.to(device), u.to(device), x.to(device), y.to(device)

    nfeat = x.size(1)

    #net = GrokFormer_org(nclass, nfeat, args.nlayer, args.hidden_dim, args.dim, args.nheads, args.k,
    #                                    args.tran_dropout, args.feat_dropout, args.prop_dropout, args.norm).to(device)

    '''
    # 使用新的GrokFormer_MultiLayerKAN模型
    net = GrokFormer_MultiLayerKAN(
        nclass, nfeat,
        nlayer=args.nlayer,
        hidden_dim=args.hidden_dim,
        dim=args.dim,
        nheads=args.nheads,
        k=args.k,
        kan_layers=args.kan_layers,
        kan_grid_num=args.kan_grid_num,
        kan_k=args.kan_k,
        kan_noise_scale=args.kan_noise_scale,
        tran_dropout=args.tran_dropout,
        feat_dropout=args.feat_dropout,
        prop_dropout=args.prop_dropout,
        norm=args.norm
    ).to(device)
    '''
    optimization = getattr(args, 'optimization', 'original')
    net = build_training_model(args, nclass, nfeat, device)
    groups = optimizer_groups(net, args.weight_decay, no_decay_freq=optimization == 'freq_no_decay')
    optimizer = torch.optim.Adam(groups, lr=args.lr, weight_decay=args.weight_decay)

    min_loss = float('inf')
    max_val_acc = -1.0
    predictions_at_min_loss = None
    predictions_at_max_acc = None
    counter = 0
    
    backend = accelerator_backend(device)
    time_run=[]
    for idx in range(args.epoch):
        if backend is not None:
            backend.synchronize(device)
        t_st = time.perf_counter()
        net.train()
        optimizer.zero_grad()
        logits = net(e, u, x)
        loss = F.cross_entropy(logits[train], y[train])



        # 使用新的模型前向传播，传入标签进行监督学习
        #logits, total_loss, sup_loss, cl_loss = net(e, u, x, y=y[train], train_idx=train)

        # 注意：这里不需要再手动计算损失，因为模型已经返回了总损失
        #loss = total_loss

        loss.backward()
        optimizer.step()

        if backend is not None:
            backend.synchronize(device)
        time_epoch = time.perf_counter() - t_st
        time_run.append(time_epoch)

        net.eval()
        with torch.no_grad():
            logits = net(e, u, x)
            predictions = logits.argmax(dim=1)
            val_loss = F.cross_entropy(logits[valid], y[valid]).item()
            val_acc = (predictions[valid] == y[valid]).float().mean().item()
        if not math.isfinite(val_loss):
            raise ValueError(f"Non-finite validation loss at epoch {idx + 1}")

        # Strict comparisons retain the first epoch in a validation tie.
        if val_acc > max_val_acc:
            max_val_acc = val_acc
            predictions_at_max_acc = predictions
        if val_loss < min_loss:
            min_loss = val_loss
            predictions_at_min_loss = predictions
            counter = 0
        else:
            counter += 1

        if counter == args.patience:
            break

    test_labels = y[test]
    test_at_min_loss = (predictions_at_min_loss[test] == test_labels).float().mean().item()
    test_at_max_acc = (predictions_at_max_acc[test] == test_labels).float().mean().item()
    print(f"完成 {len(time_run)} 轮；最低验证损失、最高验证准确率对应的测试准确率分别为 {test_at_min_loss}, {test_at_max_acc}")
    return test_at_min_loss, test_at_max_acc, time_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=1,
                        help='First initialization seed, also used by datasets with randomized splits (default: 1).')
    add_device_arguments(parser)
    parser.add_argument('--runs', type=int, default=10,
                        help='Number of consecutive seeds to run (default: 10).')
    parser.add_argument('--dataset', default='pubmed')
    parser.add_argument('--cache-root', default=DEFAULT_CACHE_ROOT,
                        help='Parent directory of the prepared roman-empire and ogbn-arxiv caches.')
    parser.add_argument('--split-id', type=int,
                        help='Use the same official split in every run. By default Roman-empire cycles '
                             'through splits 0–9 from the first run and ogbn-arxiv always uses split 0.')
    parser.add_argument('--architecture', choices=('original', 'band_residual') + LATENT_ARCHITECTURES,
                        default='original', help='NoFo graph processing architecture.')
    parser.add_argument('--optimization', choices=('original', 'freq_no_decay', 'unit_alpha', 'second_off'),
                        default='original', help='NoFo optimization applied to this run.')
    # cora  citeseer  pubmed
    parser.add_argument('--epoch', type=int, default=2000)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--nheads', type=int, default=2)
    parser.add_argument('--dim', type=int, default=16)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--nlayer', type=int, default=3)
    parser.add_argument('--tran_dropout', type=float, default=0.4, help='dropout for neural networks.')
    parser.add_argument('--feat_dropout', type=float, default=0.3, help='dropout for neural networks.')
    parser.add_argument('--prop_dropout', type=float, default=0.0, help='dropout for neural networks.')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate.')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='weight decay.')
    parser.add_argument('--norm', default='none')
    parser.add_argument('--patience', type=int, default=300, help='early stopping patience')
    # 添加对比学习相关参数
    parser.add_argument('--temperature', type=float, default=0.5, help='temperature for contrastive learning')
    parser.add_argument('--cl_weight', type=float, default=0.1, help='weight for contrastive loss')

    # 在ArgumentParser部分添加新的参数（约在151-173行之间）

    # 在parser.add_argument('--patience', ...)之后添加以下代码
    #parser.add_argument('--kan_in_dim', type=int, default=1, help='KANLayer输入维度')
    #parser.add_argument('--kan_out_dim', type=int, default=1, help='KANLayer输出维度')
    #parser.add_argument('--kan_grid_num', type=int, default=5, help='KANLayer网格数量')
    #parser.add_argument('--kan_k', type=int, default=3, help='KANLayer样条阶数')
    #parser.add_argument('--fourier_basis_num', type=int, default=3, help='傅里叶基函数的数量')
    #parser.add_argument('--fourier_omega', type=float, default=3.14159, help='傅里叶基函数的频率范围')
    # 在ArgumentParser部分添加新的参数
    #parser.add_argument('--kan_layers', type=int, default=1, help='KAN层数')
    #parser.add_argument('--kan_grid_num', type=int, default=1, help='KAN网格数量')
    #parser.add_argument('--kan_k', type=int, default=3, help='KAN样条阶数')
    #parser.add_argument('--kan_noise_scale', type=float, default=0.1, help='KAN噪声缩放')

    # 在ArgumentParser部分添加新参数
    parser.add_argument('--num_layers', type=int, default=1,
                        help='非谐波傅里叶KAN的层数 (=1时等同于model_mk)')
    parser.add_argument('--num_freq', type=int, default=8,
                        help='每层使用的频率数量')
    parser.add_argument('--Omega', type=float, default=50.0,
                        help='最大频率约束')
    parser.add_argument('--delta_min', type=float, default=0.25,
                        help='频率最小间隔')
    #parser.add_argument('--no_residual', action='store_false', dest='residual',
    #                    help='不使用残差连接')
    parser.add_argument('--weight_penalty', type=float, default=1e-4,
                        help='')

    args = parser.parse_args()
    try:
        official_split_id(args.dataset, args.split_id)
    except ValueError as error:
        parser.error(str(error))
    if args.runs < 1:
        parser.error("--runs must be a positive integer")
    if args.seed < 0 or args.seed + args.runs - 1 > 2**32 - 1:
        parser.error("All seeds from --seed through --seed + --runs - 1 must be in [0, 4294967295]")
    if args.architecture != 'original' and args.optimization == 'second_off':
        parser.error("--optimization second_off requires --architecture original")

    '''
    python -m scripts.train --dataset cora --lr 0.01 --weight_decay 5e-4 --nlayer 1 --k 2 --hidden_dim 128 --dim 16 --nheads 2 --tran_dropout 0.7 --feat_dropout 0.5 --prop_dropout 0.6
    python -m scripts.train --dataset citeseer --lr 0.01 --weight_decay 5e-4 --nlayer 1 --k 3 --hidden_dim 128 --dim 16 --nheads 1 --tran_dropout 0.5 --feat_dropout 0.5 --prop_dropout 0.3
    python -m scripts.train --dataset pubmed --lr 0.01 --weight_decay 5e-4 --nlayer 2 --k 2 --hidden_dim 128 --dim 16 --nheads 1 --tran_dropout 0.4 --feat_dropout 0.3 --prop_dropout 0.0
    python -m scripts.train --dataset photo --lr 0.01 --weight_decay 5e-4 --nlayer 1 --k 2 --hidden_dim 128 --dim 16 --nheads 2 --tran_dropout 0.4 --feat_dropout 0.4 --prop_dropout 0.4
    python -m scripts.train --dataset physics --lr 0.01 --weight_decay 5e-3 --nlayer 1 --k 2 --hidden_dim 128 --dim 16 --nheads 1 --tran_dropout 0.3 --feat_dropout 0.3 --prop_dropout 0.7
    python -m scripts.train --dataset wikics --lr 0.005 --weight_decay 5e-4 --dim 16 --hidden_dim 128 --k 2 --nlayer 1 --nheads 1 --tran_dropout 0.6 --feat_dropout 0.4 --prop_dropout 0.1
    python -m scripts.train --dataset penn --runs 5 --lr 0.01 --weight_decay 5e-5 --nlayer 1 --k 10 --hidden_dim 128 --dim 16 --nheads 1 --tran_dropout 0.5 --feat_dropout 0.2 --prop_dropout 0.0
    python -m scripts.train --dataset chameleon --lr 0.01 --weight_decay 5e-5 --nlayer 2 --k 5 --hidden_dim 128 --dim 32 --nheads 3 --tran_dropout 0.6 --feat_dropout 0.4 --prop_dropout 0.3
    python -m scripts.train --dataset squirrel --lr 0.01 --weight_decay 5e-5 --nlayer 1 --k 6 --hidden_dim 128 --dim 32 --nheads 1 --tran_dropout 0.7 --feat_dropout 0.5 --prop_dropout 0.0
    python -m scripts.train --dataset actor --lr 0.01 --weight_decay 5e-5 --nlayer 2 --k 2 --hidden_dim 128 --dim 32 --nheads 2 --tran_dropout 0.0 --feat_dropout 0.3 --prop_dropout 0.5
    python -m scripts.train --dataset texas --lr 0.01 --weight_decay 5e-4 --nlayer 1 --k 1 --hidden_dim 128 --dim 16 --nheads 3 --tran_dropout 0.6 --feat_dropout 0.6 --prop_dropout 0.8
    #python -m scripts.train --dataset texas --lr 0.01 --weight_decay 5e-4 --nlayer 1 --k 1 --hidden_dim 128 --dim 16 --nheads 2 --tran_dropout 0.5 --feat_dropout 0.8 --prop_dropout 0.8
    
    #model_withDiffAttn          Cora best         0.892
    python -m scripts.train --dataset cora --lr 0.01 --weight_decay 5e-4 --nlayer 1 --k 1 --hidden_dim 128 --dim 32 --nheads 1 --tran_dropout 0.7 --feat_dropout 0.5 --prop_dropout 0.6
    
    #model_withDiffAttn          citeseer best         0.802
    python -m scripts.train --dataset citeseer --lr 0.01 --weight_decay 5e-4 --nlayer 1 --k 2 --hidden_dim 128 --dim 32 --nheads 1 --tran_dropout 0.7 --feat_dropout 0.5 --prop_dropout 0.6
    
    #model_mk
    python -m scripts.train --dataset pubmed --lr 0.01 --weight_decay 5e-4 --nlayer 3 --k 3 --hidden_dim 128 --dim 16 --nheads 2 --tran_dropout 0.4 --feat_dropout 0.3 --prop_dropout 0.0
    
    '''

    results=[]
    time_results=[]
    for run_index, seed in enumerate(tqdm(range(args.seed, args.seed + args.runs))):
        args.seed = seed
        _, test_at_max_acc, time_run = main_worker(args, run_index)
        results.append(test_at_max_acc)
        time_results.append(time_run)

    run_sum=0
    epochsss=0
    for i in time_results:
        run_sum+=sum(i)
        epochsss+=len(i)
    print("each run avg_time:",run_sum/(args.runs),"s")
    print("each epoch avg_time:",1000*run_sum/epochsss,"ms")  
    #print(np.mean(results))

    if args.runs == 1:
        print(f"测试准确率: {results[0]}")
    else:
        mean_acc = np.mean(results)
        std_acc = np.std(results, ddof=1)
        t_critical = scipy.stats.t.ppf(0.975, args.runs - 1)
        margin_of_error = t_critical * std_acc / np.sqrt(args.runs)
        print(f"平均准确率: {mean_acc}")
        print(f"95%置信区间: [{mean_acc - margin_of_error:.4f}, {mean_acc + margin_of_error:.4f}]")
        print(f"置信区间宽度: {2*margin_of_error:.4f}")
        print(f"标准差: {std_acc:.4f}")


if __name__ == '__main__':
    main()
