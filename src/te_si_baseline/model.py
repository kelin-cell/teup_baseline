"""最小图回归模型：用于检查 PyG batch 是否能顺利前向传播。"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import SAGEConv, global_mean_pool


class MinimalGraphRegressor(nn.Module):
    """一个最小 GraphSAGE 图级回归模型。"""

    def __init__(
        self,
        node_in_dim: int = 45,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
        output_dim: int = 1200,
    ) -> None:
        """创建 GraphSAGE 编码器和 MLP 回归头。"""
        super().__init__()

        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.node_in_dim = node_in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_dim = output_dim

        # 第一层把原始节点特征维度 node_in_dim 映射到 hidden_dim。
        layers = [SAGEConv(node_in_dim, hidden_dim)]

        # 后续层保持 hidden_dim 不变。
        for _ in range(num_layers - 1):
            layers.append(SAGEConv(hidden_dim, hidden_dim))

        self.convs = nn.ModuleList(layers)
        self.activation = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)

        # global_mean_pool 后，每张图得到一个 hidden_dim 向量。
        # MLP head 把这个图向量回归到 1200 维标签。
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, data) -> torch.Tensor:
        """输入 PyG Data/Batch，输出 shape 为 [batch_size, output_dim] 的预测。"""
        x = data.x
        edge_index = data.edge_index

        # edge_attr 当前暂不使用。
        # 后续如果要利用边特征，可以升级到 GINEConv 或支持 edge features 的 GAT 变体。

        # 如果是单图 Data，可能没有 batch 属性。
        # 这时所有节点都属于第 0 张图，所以创建一个全零 batch。
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        # 多层 GraphSAGE：卷积 -> ReLU -> Dropout。
        for conv in self.convs:
            x = conv(x, edge_index)
            x = self.activation(x)
            x = self.dropout_layer(x)

        # 把节点级表示聚合成图级表示。
        graph_embedding = global_mean_pool(x, batch)

        # 图级回归输出。
        pred = self.regression_head(graph_embedding)
        return pred


def count_parameters(model: nn.Module) -> int:
    """统计模型中需要训练的参数数量。"""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

