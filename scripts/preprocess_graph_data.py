import torch
import numpy as np
from torch_geometric.datasets import TUDataset
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_dense_adj, to_dense_batch
import dgl
from numpy.linalg import eigh
from scipy.sparse import csr_matrix
import os


def eigen_decomposition(adj):
    """对邻接矩阵进行特征分解"""
    D = np.diag(adj.sum(axis=1).A1 if hasattr(adj, 'A1') else adj.sum(axis=1))
    D_inv_sqrt = np.linalg.inv(np.sqrt(D + np.eye(D.shape[0]) * 1e-5))
    L = np.eye(adj.shape[0]) - D_inv_sqrt @ adj @ D_inv_sqrt
    eigenvals, eigenvecs = eigh(L)
    return eigenvals, eigenvecs


def process_graph_classification_dataset(dataset_name, root='./graph_raw_data'):
    """
    处理图分类数据集
    Args:
        dataset_name: 数据集名称 (如 'PROTEINS', 'MUTAG', 'NCI1', 'DD', 'ENZYMES')
        root: 数据存储根目录
    """
    # 加载数据集
    dataset = TUDataset(root=root, name=dataset_name)

    print(f"数据集 {dataset_name}:")
    print(f"  图数量: {len(dataset)}")
    print(f"  类别数: {dataset.num_classes}")
    print(f"  节点特征维度: {dataset.num_node_features}")

    # 存储处理后的数据
    processed_data = []

    for i, data in enumerate(dataset):
        # 转换为numpy格式
        edge_index = data.edge_index.numpy()
        num_nodes = data.num_nodes
        x = data.x.numpy() if data.x is not None else np.ones((num_nodes, 1))
        y = data.y.item() if data.y.dim() == 0 else data.y[0].item()

        # 构建邻接矩阵
        adj = np.zeros((num_nodes, num_nodes))
        for j in range(edge_index.shape[1]):
            src, dst = edge_index[0, j], edge_index[1, j]
            adj[src, dst] = 1.0
            adj[dst, src] = 1.0  # 无向图

        # 特征分解
        try:
            e, u = eigen_decomposition(csr_matrix(adj))
        except:
            # 如果特征分解失败，使用单位矩阵
            e = np.zeros(num_nodes)
            u = np.eye(num_nodes)

        # 转换为torch tensor
        e = torch.FloatTensor(e)
        u = torch.FloatTensor(u)
        x = torch.FloatTensor(x)
        y = torch.LongTensor([y])

        processed_data.append((e, u, x, y))

        if (i + 1) % 100 == 0:
            print(f"  已处理 {i + 1}/{len(dataset)} 个图")

    # 保存处理后的数据
    os.makedirs('data', exist_ok=True)
    torch.save(processed_data, f'data/{dataset_name}_graphs.pt')
    print(f"数据已保存到 data/{dataset_name}_graphs.pt")

    return processed_data


if __name__ == '__main__':
    # 处理常见图分类数据集
    datasets = ['PROTEINS', 'MUTAG', 'NCI1', 'DD', 'ENZYMES']
    for dataset_name in datasets:
        try:
            process_graph_classification_dataset(dataset_name)
        except Exception as e:
            print(f"处理 {dataset_name} 时出错: {e}")