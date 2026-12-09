# preprocess_graph_data.py
import torch
import numpy as np
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_dense_adj, dense_to_sparse
import dgl
from scipy.sparse import csr_matrix
import scipy.sparse as sp
from numpy.linalg import eigh
from scripts.preprocess_node_data import eig_dgl_adj_sparse, normalize_graph, eigen_decompositon


def process_single_graph(data, use_dgl=True):
    """
    处理单个图，计算特征值和特征向量
    Args:
        data: PyG Data对象，包含edge_index, x, y等
        use_dgl: 是否使用DGL进行特征分解
    Returns:
        e: 特征值 [N]
        u: 特征向量 [N, N]
        x: 节点特征 [N, F]
        y: 图标签 [1]
    """
    num_nodes = data.x.shape[0]

    # 转换为无向图
    if not data.is_undirected():
        edge_index = data.edge_index
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        edge_index = torch.unique(edge_index, dim=1)
    else:
        edge_index = data.edge_index

    if use_dgl:
        # 使用DGL进行特征分解（适合大图）
        g = dgl.graph((edge_index[0], edge_index[1]), num_nodes=num_nodes)
        g = dgl.add_reverse_edges(g)
        g = dgl.to_simple(g)

        # 使用稀疏特征分解
        e, u = eig_dgl_adj_sparse(g, sm=min(500, num_nodes), lm=0)

        # 如果特征值数量不足，使用完整特征分解
        if e.shape[0] < num_nodes:
            adj = g.adjacency_matrix().to_dense().numpy()
            adj = normalize_graph(adj)
            e_full, u_full = eigh(adj)
            e = torch.FloatTensor(e_full)
            u = torch.FloatTensor(u_full)
    else:
        # 使用完整特征分解（适合小图）
        adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].numpy()
        adj = normalize_graph(adj)
        e, u = eigh(adj)
        e = torch.FloatTensor(e)
        u = torch.FloatTensor(u)

    x = data.x.float()
    y = data.y.long()

    return e, u, x, y


def generate_graph_data(dataset_name, root='./data'):
    """
    生成图分类数据集
    Args:
        dataset_name: 数据集名称，如 'PROTEINS', 'MUTAG' 等
        root: 数据存储根目录
    """
    print(f"正在加载数据集: {dataset_name}")
    dataset = TUDataset(root=root, name=dataset_name)

    print(f"数据集大小: {len(dataset)}")
    print(f"类别数: {dataset.num_classes}")
    print(f"节点特征维度: {dataset.num_node_features}")

    processed_data = []

    for i, data in enumerate(dataset):
        if i % 100 == 0:
            print(f"处理进度: {i}/{len(dataset)}")

        # 对于小图使用完整特征分解，大图使用稀疏分解
        use_dgl = data.x.shape[0] > 1000
        e, u, x, y = process_single_graph(data, use_dgl=use_dgl)

        processed_data.append({
            'e': e,
            'u': u,
            'x': x,
            'y': y,
            'num_nodes': x.shape[0]
        })

    # 保存处理后的数据
    save_path = f'data/{dataset_name}_graphs.pt'
    torch.save(processed_data, save_path)
    print(f"数据已保存到: {save_path}")

    # 保存数据集统计信息
    stats = {
        'num_graphs': len(dataset),
        'num_classes': dataset.num_classes,
        'num_node_features': dataset.num_node_features,
        'avg_num_nodes': np.mean([d['num_nodes'] for d in processed_data]),
        'max_num_nodes': max([d['num_nodes'] for d in processed_data]),
        'min_num_nodes': min([d['num_nodes'] for d in processed_data])
    }

    print("\n数据集统计信息:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    return processed_data, stats


if __name__ == '__main__':
    # 处理PROTEINS数据集
    generate_graph_data('PROTEINS')

    # 处理MUTAG数据集
    # generate_graph_data('MUTAG')

    # 其他常见图分类数据集
    # generate_graph_data('NCI1')
    # generate_graph_data('NCI109')
    # generate_graph_data('DD')
    # generate_graph_data('ENZYMES')