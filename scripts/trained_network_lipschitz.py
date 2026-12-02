import torch
import numpy as np
import argparse, json, time, traceback
import multiprocessing as mp
from pathlib import Path
import time
from import_methods import methods


def load_linear_weights(width, layers, out_dim=10, seed=1, device="cpu"):
    model_path=Path(f"./trained_weights/MLP_{width}_{layers}_{seed}.pt")
    if not model_path.exists():
        raise FileNotFoundError(f"Model weight file not found: {model_path}")
    ckpt = torch.load(model_path, map_location=device)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    return [v.clone() for k, v in sd.items() if k.endswith(".weight") and v.ndim == 2]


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

    weights = load_linear_weights(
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
            # With up to 3,072 input dimensions, the SDP solver cannot handle the problem.
            # Compute the spectral norm of the input layer, then use LipSDP to process the subsequent layers.
            result = float(np.linalg.norm(weights[0], ord=2)) * fn(weights[1:], cfg["segment_len"])
        elif cfg["method"] == "FLIP":
            # Using float64 to solve for the top eigenvectors of singular matrices
            flip_weights = [w.double() for w in weights] if cfg["layers"] >= 30 else weights
            if cfg["gamma"] is None:
                result = fn(flip_weights)
            else:
                result = fn(flip_weights, gemma=cfg["gamma"])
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
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--log-path", type=str, default="./results/outcome.jsonl")
    parser.add_argument("--segment-len", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--out-dim", type=int, default=10)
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



