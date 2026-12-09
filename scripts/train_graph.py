# train_graph_classification.py
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.data import DataLoader
import scipy.stats
from tqdm import tqdm

from models.model_temp import GrokFormer_temp_GraphClassification
from utils import count_parameters, init_params, seed_everything


def collate_graphs(batch, device=None):
    """
    将多个图的数据组织成批次
    batch: list of dicts, 每个dict包含 'e', 'u', 'x', 'y', 'num_nodes'
    device: 可选的设备，如果提供，所有张量将创建在该设备上
    """
    # 找到最大节点数
    max_nodes = max([item['num_nodes'] for item in batch])
    batch_size = len(batch)

    # 初始化批次张量
    batch_e = []
    batch_u = []
    batch_x = []
    batch_y = []
    batch_mask = []  # 用于标记哪些节点是真实的

    for item in batch:
        num_nodes = item['num_nodes']
        e = item['e']
        u = item['u']
        x = item['x']
        y = item['y']

        # 确定设备：优先使用提供的设备，否则使用原始数据的设备
        target_device = device if device is not None else e.device

        # 先将原始数据移动到目标设备
        e = e.to(target_device)
        u = u.to(target_device)
        x = x.to(target_device)
        if isinstance(y, torch.Tensor):
            y = y.to(target_device)
        else:
            y = torch.tensor(y, device=target_device)

        # 如果节点数小于最大值，需要padding
        if num_nodes < max_nodes:
            # Padding特征值 - 确保 e 已经在目标设备上
            e_padded = torch.cat([e, torch.zeros(max_nodes - num_nodes, device=target_device)])

            # Padding特征向量
            u_padded = torch.zeros(max_nodes, max_nodes, device=target_device)
            u_padded[:num_nodes, :num_nodes] = u

            # Padding节点特征
            x_padded = torch.zeros(max_nodes, x.shape[1], device=target_device)
            x_padded[:num_nodes, :] = x

            # 创建mask
            mask = torch.zeros(max_nodes, dtype=torch.bool, device=target_device)
            mask[:num_nodes] = True
        else:
            e_padded = e
            u_padded = u
            x_padded = x
            mask = torch.ones(max_nodes, dtype=torch.bool, device=target_device)

        batch_e.append(e_padded)
        batch_u.append(u_padded)
        batch_x.append(x_padded)
        batch_y.append(y)
        batch_mask.append(mask)

    # 堆叠成批次
    batch_e = torch.stack(batch_e)  # [B, max_nodes]
    batch_u = torch.stack(batch_u)  # [B, max_nodes, max_nodes]
    batch_x = torch.stack(batch_x)  # [B, max_nodes, F]
    batch_y = torch.stack(batch_y).squeeze()  # [B]
    batch_mask = torch.stack(batch_mask)  # [B, max_nodes]

    return batch_e, batch_u, batch_x, batch_y, batch_mask
def get_graph_split(dataset, train_ratio=0.8, val_ratio=0.1, seed=0):
    """
    划分图分类数据集
    """
    np.random.seed(seed)
    indices = np.random.permutation(len(dataset))

    n_train = int(len(dataset) * train_ratio)
    n_val = int(len(dataset) * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return train_idx, val_idx, test_idx


# 在 train_graph.py 中优化

def main_worker(args):
    seed_everything(args.seed)
    device = f'cuda:{args.cuda}' if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        torch.cuda.set_device(args.cuda)
        # 启用cudnn benchmark加速
        torch.backends.cudnn.benchmark = True

    # 加载数据
    print(f"加载数据集: {args.dataset}")
    data_list = torch.load(f'data/{args.dataset}_graphs.pt')

    # 获取类别数
    nclass = len(set([item['y'].item() if isinstance(item['y'], torch.Tensor) else item['y'] for item in data_list]))
    nfeat = data_list[0]['x'].shape[1]

    print(f"类别数: {nclass}, 节点特征维度: {nfeat}")

    # 划分数据集
    train_idx, val_idx, test_idx = get_graph_split(data_list, seed=args.seed)
    train_data = [data_list[i] for i in train_idx]
    val_data = [data_list[i] for i in val_idx]
    test_data = [data_list[i] for i in test_idx]

    print(f"训练集: {len(train_data)}, 验证集: {len(val_data)}, 测试集: {len(test_data)}")

    # 创建基础模型
    model = GrokFormer_temp_GraphClassification(
        nclass=nclass,
        nfeat=nfeat,
        nlayer=args.nlayer,
        hidden_dim=args.hidden_dim,
        dim=args.dim,
        nheads=args.nheads,
        k=args.k,
        num_layers=args.num_layers,
        num_freq=args.num_freq,
        Omega=args.Omega,
        delta_min=args.delta_min,
        residual=True,
        weight_penalty=args.weight_penalty,
        tran_dropout=args.tran_dropout,
        feat_dropout=args.feat_dropout,
        prop_dropout=args.prop_dropout,
        norm=args.norm
    ).to(device)

    model.apply(init_params)

    # 使用更大的学习率，并添加学习率调度器
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=50, verbose=True
    )

    best_val_acc = 0
    best_test_acc = 0
    counter = 0
    time_run = []

    # 使用混合精度训练（如果支持）
    use_amp = torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    # 梯度累积步数（如果batch_size较小，可以累积梯度）
    accumulation_steps = max(1, 32 // args.batch_size)  # 等效batch_size约为32

    for epoch in range(args.epoch):
        t_st = time.time()
        model.train()

        train_loss = 0.0
        num_batches = 0

        # 打乱训练数据
        train_indices = torch.randperm(len(train_data), device=device) if torch.cuda.is_available() else torch.randperm(
            len(train_data))
        train_data_shuffled = [train_data[i] for i in train_indices.cpu().numpy()]

        optimizer.zero_grad()

        for batch_idx, batch_start in enumerate(range(0, len(train_data_shuffled), args.batch_size)):
            batch_data = train_data_shuffled[batch_start:batch_start + args.batch_size]
            e, u, x, y, mask = collate_graphs(batch_data, device=device)

            if use_amp:
                with torch.cuda.amp.autocast():
                    logits = model(e, u, x, mask)
                    loss = F.cross_entropy(logits, y) / accumulation_steps  # 归一化损失

                scaler.scale(loss).backward()

                # 梯度累积
                if (batch_idx + 1) % accumulation_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                logits = model(e, u, x, mask)
                loss = F.cross_entropy(logits, y) / accumulation_steps
                loss.backward()

                # 梯度累积
                if (batch_idx + 1) % accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()

            train_loss += loss.item() * accumulation_steps  # 恢复原始损失值
            num_batches += 1

        # 处理剩余的梯度
        if num_batches % accumulation_steps != 0:
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        train_loss = train_loss / num_batches if num_batches > 0 else 0.0

        time_epoch = time.time() - t_st
        time_run.append(time_epoch)

        # 验证
        model.eval()
        val_correct = torch.tensor(0, device=device, dtype=torch.long)
        val_total = torch.tensor(0, device=device, dtype=torch.long)
        test_correct = torch.tensor(0, device=device, dtype=torch.long)
        test_total = torch.tensor(0, device=device, dtype=torch.long)

        with torch.no_grad():
            # 验证集
            for batch_start in range(0, len(val_data), args.batch_size):
                batch_data = val_data[batch_start:batch_start + args.batch_size]
                e, u, x, y, mask = collate_graphs(batch_data, device=device)

                logits = model(e, u, x, mask)
                pred = logits.argmax(dim=1)
                val_correct += (pred == y).sum()
                val_total += torch.tensor(len(y), device=device, dtype=torch.long)

            # 测试集
            for batch_start in range(0, len(test_data), args.batch_size):
                batch_data = test_data[batch_start:batch_start + args.batch_size]
                e, u, x, y, mask = collate_graphs(batch_data, device=device)

                logits = model(e, u, x, mask)
                pred = logits.argmax(dim=1)
                test_correct += (pred == y).sum()
                test_total += torch.tensor(len(test_data[batch_start:batch_start + args.batch_size]), device=device,
                                           dtype=torch.long)

        val_acc = (val_correct.float() / val_total.float()).item()
        test_acc = (test_correct.float() / test_total.float()).item()

        # 学习率调度
        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = test_acc
            counter = 0
        else:
            counter += 1

        if epoch % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(
                f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Acc: {val_acc:.4f}, Test Acc: {test_acc:.4f}, Best Test Acc: {best_test_acc:.4f}, LR: {current_lr:.6f}")

        if counter >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    return best_val_acc, best_test_acc, time_run


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--dataset', default='PROTEINS')
    parser.add_argument('--epoch', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--nheads', type=int, default=2)
    parser.add_argument('--dim', type=int, default=16)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--nlayer', type=int, default=1)
    parser.add_argument('--tran_dropout', type=float, default=0.0)
    parser.add_argument('--feat_dropout', type=float, default=0.05)
    parser.add_argument('--prop_dropout', type=float, default=0.01)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--norm', default='none')
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--pool_method', type=str, default='mean', choices=['mean', 'max', 'sum'])

    # KAN相关参数
    parser.add_argument('--num_layers', type=int, default=1)
    parser.add_argument('--num_freq', type=int, default=16)
    parser.add_argument('--Omega', type=float, default=50.0)
    parser.add_argument('--delta_min', type=float, default=0.25)
    parser.add_argument('--weight_penalty', type=float, default=1e-4)

    args = parser.parse_args()

    results = []
    time_results = []
    SEEDS = np.arange(1, 11)

    for RP in tqdm(range(args.runs)):
        args.seed = SEEDS[RP]
        best_val_acc, best_test_acc, time_run = main_worker(args)
        results.append(best_test_acc)
        time_results.append(time_run)

    mean_acc = np.mean(results)
    std_acc = np.std(results, ddof=1)
    n = len(results)
    confidence_level = 0.95
    degrees_freedom = n - 1
    t_critical = scipy.stats.t.ppf((1 + confidence_level) / 2, degrees_freedom)
    margin_of_error = t_critical * (std_acc / np.sqrt(n))
    lower_bound = mean_acc - margin_of_error
    upper_bound = mean_acc + margin_of_error

    print(f"\n最终结果:")
    print(f"平均准确率: {mean_acc:.4f}")
    print(f"95%置信区间: [{lower_bound:.4f}, {upper_bound:.4f}]")
    print(f"标准差: {std_acc:.4f}")