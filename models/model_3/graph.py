import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveGraphAttention(nn.Module):
    """
    Learns an adaptive graph adjacency matrix without needing geographical coordinates.
    The adjacency A is computed as Softmax(ReLU(E * E^T)).
    """
    def __init__(self, num_nodes, embed_dim=10):
        super().__init__()
        self.num_nodes = num_nodes
        # Node embeddings: (num_nodes, embed_dim)
        # Initialize randomly with small values
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.1)
        
    def forward(self):
        """
        Returns:
            A: Adaptive adjacency matrix of shape (num_nodes, num_nodes)
        """
        E = self.node_embeddings
        scores = F.relu(torch.mm(E, E.transpose(0, 1)))
        # Softmax over rows to ensure sum of weights equals 1
        A = F.softmax(scores, dim=1)
        return A

class STGCNLayer(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Layer.
    Aggregates spatial features from neighboring nodes based on adaptive adjacency.
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=True)
        
    def forward(self, x, A):
        """
        Args:
            x: Node features of shape (Batch, Num_Nodes, Seq_Len, Features)
            A: Adjacency matrix of shape (Num_Nodes, Num_Nodes)
            
        Returns:
            out: Updated features of shape (Batch, Num_Nodes, Seq_Len, Out_Features)
        """
        # x: (B, N, S, F)
        B, N, S, F_in = x.shape
        
        # We need to perform A * X for the spatial dimension (N).
        # Rearrange x to (B, S, N, F_in)
        x_trans = x.permute(0, 2, 1, 3) # (B, S, N, F_in)
        
        # Multiply by Adjacency matrix A over the N dimension
        # A is (N, N), x_trans is (B, S, N, F_in).
        # We can use torch.matmul.
        # torch.matmul(A, x_trans) won't work directly because A is 2D and x_trans is 4D.
        # Actually, A @ x_trans.transpose(...) or just einsum!
        # einsum('ij, bsjk -> bsik', A, x_trans)
        spatial_agg = torch.einsum('ij, bsjk -> bsik', A, x_trans) # (B, S, N, F_in)
        
        # Revert to original shape (B, N, S, F_in)
        spatial_agg = spatial_agg.permute(0, 2, 1, 3)
        
        # Apply linear transformation W
        out = self.W(spatial_agg)
        return F.relu(out)
