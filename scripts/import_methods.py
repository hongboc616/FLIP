import os
import sys
from pathlib import Path
import torch
import numpy as np

# FLIP
sys.path.insert(0,'./methods/FLIP')
from flip import FLIP

# naive upper bound
sys.path.insert(0,'./methods')
from naive_upper_bound import naive_lipschitz_upper_bound

# SeqLip
sys.path.insert(0,'./methods/SeqLip')
from lipschitz_approximations import lipschitz_second_order_ub
from lipschitz_utils import compute_module_input_sizes

def SeqLip(weights):
    """
    weights: list of W, each W has shape (out_dim, in_dim)
    """

    layers = []

    for i, W in enumerate(weights):
        W = torch.as_tensor(W, dtype=torch.float32)
        out_dim, in_dim = W.shape

        layer = torch.nn.Linear(in_dim, out_dim, bias=False)
        layer.weight.data.copy_(W)
        layers.append(layer)

        if i < len(weights) - 1:
            layers.append(torch.nn.ReLU())

    model = torch.nn.Sequential(*layers)
    model.eval()

    input_size = (weights[0].shape[1],)
    compute_module_input_sizes(model, input_size)

    return lipschitz_second_order_ub(model, algo='bfgs')

# LipSDP
sys.path.insert(0,'./methods/LipSDP')
from lipsdp import LipSDP

# ECLipsE
sys.path.insert(0,'./methods/ECLipsE')
from eclipsE import ECLipsE
from eclipsE_fast import ECLipsE_Fast

# LipDiff
sys.path.insert(0,'./methods/LipDiff')
from FO_solver import FOSDP

def LipDiff(weights):
    solver = FOSDP(weights,[0], device="cuda:0" if torch.cuda.is_available() else "cpu")
    L = solver.solve_eig(lanc=True, init="schur")
    return float(L.detach().cpu())

# all methods
methods={
    "FLIP":FLIP,
    "naive-upper-bound":naive_lipschitz_upper_bound,
    "SeqLip":SeqLip,
    "LipSDP-layer":lambda weights,segment_len:LipSDP(weights,segment_len),
    "LipSDP-neuron":lambda weights,segment_len:LipSDP(weights,segment_len,True),
    "ECLipsE":ECLipsE,
    "ECLipsE-fast":ECLipsE_Fast,
    "LipDiff":LipDiff,
}