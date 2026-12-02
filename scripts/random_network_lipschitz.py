import torch
import numpy as np
import argparse, json, time, traceback
import multiprocessing as mp
import time
from import_methods import methods


def make_weights(width, layers, out_dim, seed=1, device="cpu"):
    torch.manual_seed(seed)

    a = 3 * (3**(1/2)) / (4 * (width**(1/2)))
    shapes = [(width, width) for _ in range(layers - 1)] + [(out_dim, width)]

    return [
        2 * a * torch.rand(*shape, device=device) - a
        for shape in shapes
    ]


def to_number(x):
    if isinstance(x, (tuple, list)):
        x = x[0]

    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        return x.item() if x.numel() == 1 else None

    try:
        if isinstance(x, np.ndarray):
            return x.item() if x.size == 1 else None
        if isinstance(x, np.generic):
            return x.item()
    except Exception:
        pass

    try:
        return float(x)
    except Exception:
        return None


def run_once(cfg):
    from import_methods import methods

    weights = make_weights(
        cfg["width"],
        cfg["layers"],
        cfg["out_dim"],
        cfg["seed"],
        cfg["device"],
    )
    fn = methods[cfg["method"]]

    t0 = time.perf_counter()
    try:
        if cfg["method"] in {"LipSDP-layer", "LipSDP-neuron"}:
            result = fn(weights, cfg["segment_len"])
        elif cfg["method"] == "FLIP" and cfg["gamma"] is not None:
            result = fn(weights, gemma=cfg["gamma"])
        else:
            result = fn(weights)

        elapsed = time.perf_counter() - t0
        result = to_number(result)

        if result is None:
            return elapsed, None, "unknown error"

        return elapsed, result, None

    except Exception:
        elapsed = time.perf_counter() - t0
        return elapsed, None, traceback.format_exc()


def process_entry(cfg, q):
    q.put(run_once(cfg))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--out-dim", type=int, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--log-path", type=str, default="./results/outcome.jsonl")
    parser.add_argument("--segment-len", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=48 * 3600)
    args = parser.parse_args()
    cfg = vars(args)

    row = {
        "width": cfg["width"],
        "layers": cfg["layers"],
        "out_dim": cfg["out_dim"],
        "method": cfg["method"],
        "segment_len": cfg["segment_len"] if cfg["method"] in {"LipSDP-layer", "LipSDP-neuron"} else None,
        "gamma": cfg["gamma"] if cfg["method"] == "FLIP" else None,
        "device": cfg["device"] if cfg["method"]!="LipDiff" else "cuda:0",
        "seed": cfg["seed"],
    }

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=process_entry, args=(cfg, q))

    wall_t0 = time.perf_counter()
    p.start()
    p.join(cfg["timeout"])

    if p.is_alive():
        p.terminate()
        p.join()

        row.update({
            "time": time.perf_counter() - wall_t0,
            "result": None,
            "extra": "timeout",
        })

    elif q.empty():
        row.update({
            "time": time.perf_counter() - wall_t0,
            "result": None,
            "extra": f"unknown error, exitcode={p.exitcode}",
        })

    else:
        elapsed, result, extra = q.get()

        row.update({
            "time": elapsed,
            "result": result,
            "extra": extra,
        })

    with open(cfg["log_path"], "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(row)


if __name__ == "__main__":
    main()



