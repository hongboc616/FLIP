import torch
import numpy as np

def naive_lipschitz_upper_bound(weights):
    """
    Naive spectral-norm product upper bound.

    Args:
        weights: list of matrices, each shaped (out_dim, in_dim).
                 Elements can be numpy arrays or torch tensors.

    Returns:
        float: product_i ||W_i||_2
    """
    prod = 1.0

    for W in weights:
        W = W.detach() if isinstance(W, torch.Tensor) else torch.as_tensor(W)

        if not torch.is_floating_point(W):
            W = W.float()

        G = W.T @ W if W.shape[0] >= W.shape[1] else W @ W.T
        norm = torch.sqrt(torch.linalg.eigvalsh(G)[-1].clamp_min(0.0))

        prod *= norm.item()

    return float(prod)