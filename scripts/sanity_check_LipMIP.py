import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import gurobipy as gp
import numpy as np
import torch

sys.path.insert(0,'./methods/lipMIP')
from relu_nets import ReLUNet
from hyperbox import Hyperbox
from lipMIP import LipMIP

sys.path.insert(0,'./methods/FLIP')
from flip import FLIP


def make_weights(width, depth, seed=1):
    torch.manual_seed(seed)
    shapes = [(width, width)]*(depth-1)+[(1, width)]

    weights = []
    for out_dim, in_dim in shapes:
        a = math.sqrt(3) / math.sqrt(in_dim)
        W = 2 * a * torch.rand(out_dim, in_dim) - a
        weights.append(W)

    return weights


def build_lipmip_network(weights, width, depth):
    net = ReLUNet(
        layer_sizes=[width]*depth+[1],
        bias=False,
        dtype=torch.float32,
    )

    with torch.no_grad():
        for fc, W in zip(net.fcs, weights):
            assert fc.weight.shape == W.shape
            fc.weight.copy_(W)

    return net


def solve_lipmip(net, domain, primal_norm):
    problem = LipMIP(
        network=net,
        domain=domain,
        c_vector=torch.tensor([1.0]),
        primal_norm=primal_norm,
        mip_gap=1e-4,
        verbose=True,
        num_threads=8,
    )

    t0 = time.perf_counter()
    result = problem.compute_max_lipschitz()
    elapsed = time.perf_counter() - t0
    model = result.model

    print("\n--------------------------------")
    print("primal_norm:", primal_norm)
    print("status:", model.Status)
    print("ObjVal:", model.ObjVal)
    print("ObjBound:", model.ObjBound)
    print("MIPGap:", model.MIPGap)
    print("runtime:", model.Runtime)
    print("--------------------------------\n")

    if model.Status != gp.GRB.OPTIMAL:
        raise RuntimeError(
            f"LipMIP did not terminate optimally: status={model.Status}"
        )

    return float(model.ObjVal), float(elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log-path", type=str, default="results/sanity_check_lipmip.jsonl")
    args = parser.parse_args()

    width = args.width
    depth = args.depth
    weights = make_weights(width, depth, args.seed)
    net = build_lipmip_network(weights, width, depth)

    domain = Hyperbox.build_linf_ball(
        np.zeros(width),
        radius=1.0,
    )

    L_1to1, time_l1 = solve_lipmip(net, domain, primal_norm="l1")
    L_infto1, time_linf = solve_lipmip(net, domain, primal_norm="linf")

    L2_lower = max(
        L_1to1,
        L_infto1 / math.sqrt(width),
    )
    L2_upper = min(
        math.sqrt(width) * L_1to1,
        L_infto1,
    )

    t0 = time.perf_counter()
    flip_out = FLIP(weights)
    time_flip = time.perf_counter() - t0

    if isinstance(flip_out, (tuple, list)):
        flip_out = flip_out[0]
    if isinstance(flip_out, torch.Tensor):
        L_flip = float(flip_out.detach().cpu().item())
    else:
        L_flip = float(flip_out)

    row = {
        "width": width,
        "depth": depth,
        "architecture": [width]*depth+[1],
        "seed": args.seed,
        "bias": False,
        "domain": f"[-1,1]^{width}",
        "L1_to_L1": L_1to1,
        "Linf_to_L1": L_infto1,
        "L2_lower": L2_lower,
        "L2_upper": L2_upper,
        "FLIP": L_flip,
        "FLIP_over_L2_lower": L_flip / L2_lower,
        "FLIP_over_L2_upper": L_flip / L2_upper,
        "time_L1_s": time_l1,
        "time_Linf_s": time_linf,
        "time_FLIP_s": time_flip,
    }

    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(row)


if __name__ == "__main__":
    main()